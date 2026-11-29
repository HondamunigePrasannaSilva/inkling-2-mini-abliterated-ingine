// mxfp8_to_nvfp4 (src/kernels/moe/requant.cu): MXFP8 experts re-encoded as NVFP4 for 16 GB cards. Checks, on
// synthetic MXFP8 weights at the model's shapes (W13 [2I, H] and W2 [H, I], a few experts):
//   * factor[e] = amax(expert e) / 2688 exactly (FP32 division of the host amax);
//   * every block scale is a positive finite E4M3 value (or 0 for an all-zero block) and every code is valid;
//   * decoding the result with dequant_experts (the kernels' NVFP4 semantics) is no worse, in squared error against
//     the exact MXFP8 values, than a host oracle of plain NVFP4 rounding (nominal scale rounded to nearest), and at
//     most 12 % relative RMS (4-bit values with 16-value blocks);
//   * an all-zero expert gives factor 1, zero scales and zero codes.
#include "kernels/oracle.h"

#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace ingine::test;
namespace moe = ingine::kernels::moe;

namespace {

constexpr int H = 2304, I = 1152, E = 4;
cudaStream_t g_stream = nullptr;

float e2m1_round(float a) {  // nearest E2M1 magnitude, ties to the even code (requant.cu)
  if (a <= 0.25f) return 0.f;
  if (a < 0.75f) return .5f;
  if (a <= 1.25f) return 1.f;
  if (a < 1.75f) return 1.5f;
  if (a <= 2.5f) return 2.f;
  if (a < 3.5f) return 3.f;
  if (a <= 5.f) return 4.f;
  return 6.f;
}

bool test_weight(Rng& rng, int rows, int cols, const char* name) {
  const size_t per = size_t(rows) * cols, n = size_t(E) * per;
  std::vector<uint8_t> codes(n), scales(n / 32);
  for (auto& c : codes) {
    c = uint8_t(rng.next());
    if ((c & 0x7f) == 0x7f) c ^= 1;  // no NaN
  }
  for (auto& s : scales) s = uint8_t(112 + rng.next() % 6);
  // the last expert is all zero
  std::fill(codes.begin() + std::ptrdiff_t((E - 1) * per), codes.end(), uint8_t(0));
  std::vector<float> value(n);
  for (size_t i = 0; i < n; ++i) value[i] = e4m3_to_float(codes[i]) * std::ldexp(1.0f, scales[i / 32] - 127);

  DeviceArray<uint8_t> d_codes(codes), d_scales(scales);
  DeviceArray<uint8_t> nv_codes(n / 2), nv_scales(n / 16);
  DeviceArray<float> factor(E), amax(E);
  moe::mxfp8_to_nvfp4(d_codes.get(), d_scales.get(), E, rows, cols, nv_codes.get(), nv_scales.get(), factor.get(),
                      amax.get(), g_stream);
  std::vector<int32_t> experts(E);
  std::iota(experts.begin(), experts.end(), 0);
  DeviceArray<int32_t> d_experts(experts);
  DeviceArray<__nv_bfloat16> out(n);
  moe::dequant_experts(nv_codes.get(), nv_scales.get(), factor.get(), d_experts.get(), E, rows, cols,
                       moe::Format::NVFP4, out.get(), g_stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(g_stream));
  const std::vector<float> f = factor.download();
  const std::vector<uint8_t> sc = nv_scales.download(), cd = nv_codes.download();
  const std::vector<float> dec = bf16_download(out);

  bool ok = true;
  for (int e = 0; e < E; ++e) {
    float m = 0.f;
    for (size_t i = 0; i < per; ++i) m = std::max(m, std::fabs(value[e * per + i]));
    const float want = m > 0.f ? m / 2688.f : 1.f;
    if (f[e] != want) {
      std::printf("FAIL %s: factor[%d] = %g, want %g\n", name, e, f[e], want);
      ok = false;
    }
  }
  for (size_t b = 0; b < sc.size(); ++b) {
    const bool zero_expert = b / (per / 16) == size_t(E - 1);
    if (sc[b] == 0x7f || sc[b] >= 0x80 || (zero_expert ? sc[b] != 0 : false)) {
      std::printf("FAIL %s: block scale %zu = 0x%02x\n", name, b, sc[b]);
      ok = false;
      break;
    }
  }
  for (size_t i = (E - 1) * per / 2; i < cd.size(); ++i)
    if (cd[i] != 0) {
      std::printf("FAIL %s: code byte %zu of the zero expert = 0x%02x\n", name, i, cd[i]);
      ok = false;
      break;
    }

  // host oracle of plain rounding; errors over the non-zero experts
  double err_gpu = 0, err_plain = 0, ref = 0;
  for (int e = 0; e < E - 1; ++e) {
    for (size_t b = 0; b < per / 16; ++b) {
      const float* v = &value[e * per + b * 16];
      float bamax = 0.f;
      for (int i = 0; i < 16; ++i) bamax = std::max(bamax, std::fabs(v[i]));
      const float s = bamax > 0.f ? e4m3_to_float(float_to_e4m3(std::min(bamax / (6.f * f[e]), 448.f))) : 0.f;
      for (int i = 0; i < 16; ++i) {
        const double x = v[i];
        const double q = s > 0.f ? std::copysign(e2m1_round(std::fabs(v[i]) / (s * f[e])) * s * f[e], x) : 0.0;
        const double g = dec[e * per + b * 16 + i];
        err_plain += (x - q) * (x - q);
        err_gpu += (x - g) * (x - g);
        ref += x * x;
      }
    }
  }
  const double rel = std::sqrt(err_gpu / ref), rel_plain = std::sqrt(err_plain / ref);
  // the oracle's error is that of exact products; the GPU's decode rounds to BF16 once, so allow its share
  const bool better = err_gpu <= err_plain * 1.01;
  std::printf("%s %s: relative RMS error %.4f (plain rounding %.4f)\n", better && rel < 0.12 ? "pass" : "FAIL", name, rel,
              rel_plain);
  return ok && better && rel < 0.12;
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
  Rng rng(2688);
  bool ok = test_weight(rng, 2 * I, H, "w13");
  ok &= test_weight(rng, H, I, "w2");
  INGINE_TEST_CUDA(cudaStreamDestroy(g_stream));
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
