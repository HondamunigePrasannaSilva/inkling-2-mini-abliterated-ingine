// Re-encodes MXFP8 experts as NVFP4 at load, so that every layer's experts take the 4.5-bit format: the four MXFP8
// layers (20-23) shrink from 1.06 GB to 0.57 GB each, 1.9 GB in all, which is what lets the model fit a 16 GB card.
//
// Source (exact): value = e4m3(code) * 2^(e8m0 - 127), one scale per 32 values.
// Target (moe.h):  value = e2m1(code) * e4m3(scale per 16) * factor[expert], even element in the low nibble.
//
// factor = amax(expert) / (448 * 6), so the nominal block scale bamax / (6 * factor) lies in E4M3's range. The
// block scale is chosen among the five E4M3 values nearest the nominal one (two below, two above) by the squared
// error of the block's decoded values, which lowers the error of plain rounding by allowing a little clipping of
// the block maximum when that serves the other 15 values better. Codes round to the nearest E2M1 value (ties to
// the even code). One thread handles one 32-value source block (two target blocks).
#include "kernels/moe/moe.h"

#include "core/device.h"

#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace ingine::kernels::moe {
namespace {

constexpr float kE2M1Max = 6.f, kE4M3Max = 448.f;

__device__ __forceinline__ float e4m3_value(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return float(v);
}

// 32 source values of block `blk` (codes 32 B + one E8M0 scale).
__device__ __forceinline__ void load_block(const uint8_t* codes, const uint8_t* scales, int64_t blk, float (&v)[32]) {
    const float s = exp2f(float(scales[blk]) - 127.f);
    const uint4* c = reinterpret_cast<const uint4*>(codes + blk * 32);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint4 raw = c[q];
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 16; ++i) v[16 * q + i] = e4m3_value(uint8_t(w[i / 4] >> (8 * (i % 4)))) * s;
    }
}

// grid (blocks of 256 source blocks, experts); amax zeroed before. Non-negative floats order as their bits.
__global__ void amax_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                            int64_t blocks_per_expert, float* __restrict__ amax) {
    const int64_t within = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    const int e = blockIdx.y;
    float m = 0.f;
    if (within < blocks_per_expert) {
        float v[32];
        load_block(codes, scales, e * blocks_per_expert + within, v);
#pragma unroll
        for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(v[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(reinterpret_cast<unsigned int*>(amax + e), __float_as_uint(m));
}

__global__ void factor_kernel(const float* __restrict__ amax, float* __restrict__ factor, int n) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) factor[e] = amax[e] > 0.f ? amax[e] / (kE4M3Max * kE2M1Max) : 1.f;
}

// Magnitude code (0..7) of the E2M1 value nearest a >= 0, ties to the even code; saturates at 6.
__device__ __forceinline__ uint32_t e2m1_code(float a) {
    if (a <= 0.25f) return 0;
    if (a < 0.75f) return 1;
    if (a <= 1.25f) return 2;
    if (a < 1.75f) return 3;
    if (a <= 2.5f) return 4;
    if (a < 3.5f) return 5;
    if (a <= 5.f) return 6;
    return 7;
}

__constant__ float kMag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

// Squared error of one 16-value block encoded with scale byte `sb` (factor f).
__device__ __forceinline__ float block_error(const float* v, uint8_t sb, float f) {
    const float s = e4m3_value(sb), d = s * f, inv = 1.f / d;
    float err = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float q = kMag[e2m1_code(fabsf(v[i]) * inv)] * s * f;
        const float r = fabsf(v[i]) - q;
        err = fmaf(r, r, err);
    }
    return err;
}

// One 16-value block: best scale byte and 8 code bytes.
__device__ __forceinline__ uint8_t encode_block(const float* v, float f, uint32_t (&out)[2]) {
    float bamax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bamax = fmaxf(bamax, fabsf(v[i]));
    out[0] = out[1] = 0u;
    if (bamax == 0.f) return 0;  // all zero: scale 0 decodes every code to 0
    const float nominal = fminf(bamax / (kE2M1Max * f), kE4M3Max);
    const int c0 = int(__nv_cvt_float_to_fp8(nominal, __NV_SATFINITE, __NV_E4M3));
    int best = c0 < 1 ? 1 : c0;
    float best_err = block_error(v, uint8_t(best), f);
#pragma unroll
    for (int d = -2; d <= 2; ++d) {
        const int c = c0 + d;
        if (d == 0 || c < 1 || c > 0x7E) continue;  // positive finite E4M3 only (0x7E = 448)
        const float err = block_error(v, uint8_t(c), f);
        if (err < best_err) best_err = err, best = c;
    }
    const float inv = 1.f / (e4m3_value(uint8_t(best)) * f);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t code = e2m1_code(fabsf(v[i]) * inv);
        if (signbit(v[i]) && code != 0) code |= 8u;
        out[i / 8] |= code << (4 * (i % 8));
    }
    return uint8_t(best);
}

// grid (blocks of 256 source blocks, experts)
__global__ void encode_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                              const float* __restrict__ factor, int64_t blocks_per_expert, uint8_t* __restrict__ out_codes,
                              uint8_t* __restrict__ out_scales) {
    const int64_t within = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (within >= blocks_per_expert) return;
    const int e = blockIdx.y;
    const int64_t blk = e * blocks_per_expert + within;
    float v[32];
    load_block(codes, scales, blk, v);
    const float f = factor[e];
    uint32_t lo[2], hi[2];
    const uint8_t s0 = encode_block(v, f, lo), s1 = encode_block(v + 16, f, hi);
    *reinterpret_cast<uint4*>(out_codes + blk * 16) = make_uint4(lo[0], lo[1], hi[0], hi[1]);
    *reinterpret_cast<uint16_t*>(out_scales + blk * 2) = uint16_t(s0 | (uint16_t(s1) << 8));
}

}  // namespace

void mxfp8_to_nvfp4(const void* codes, const void* scales, int n, int rows, int cols, void* out_codes,
                    void* out_scales, float* out_factor, float* amax, cudaStream_t stream) {
    if (n <= 0 || rows <= 0 || cols <= 0 || cols % 32 != 0 || !codes || !scales || !out_codes || !out_scales ||
        !out_factor || !amax)
        throw std::invalid_argument("moe: mxfp8_to_nvfp4: bad arguments");
    const int64_t per_expert = int64_t(rows) * (cols / 32);
    const dim3 grid(unsigned((per_expert + 255) / 256), unsigned(n));
    const auto* c = static_cast<const uint8_t*>(codes);
    const auto* s = static_cast<const uint8_t*>(scales);
    CUDA_CHECK(cudaMemsetAsync(amax, 0, sizeof(float) * n, stream));
    amax_kernel<<<grid, 256, 0, stream>>>(c, s, per_expert, amax);
    CUDA_CHECK(cudaGetLastError());
    factor_kernel<<<(n + 127) / 128, 128, 0, stream>>>(amax, out_factor, n);
    CUDA_CHECK(cudaGetLastError());
    encode_kernel<<<grid, 256, 0, stream>>>(c, s, out_factor, per_expert, static_cast<uint8_t*>(out_codes),
                                            static_cast<uint8_t*>(out_scales));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::kernels::moe
