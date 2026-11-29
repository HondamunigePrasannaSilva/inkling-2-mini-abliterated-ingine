// DeviceArena / DeviceBuffer / PinnedHostBuffer basics and Tensor views (a few MiB of GPU memory).

#include "common/test_util.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <new>
#include <numeric>
#include <vector>

namespace {

using ingine::DeviceArena;
using ingine::DeviceBuffer;
using ingine::DType;
using ingine::Tensor;

bool throws(const std::function<void()>& fn) {
    try {
        fn();
    } catch (...) { return true; }
    return false;
}

std::uintptr_t addr(const void* p) { return reinterpret_cast<std::uintptr_t>(p); }

void test_tensor() {
    int dummy = 0;
    Tensor t(&dummy, DType::BF16, {8, 4, 2});
    INGINE_CHECK(t.numel() == 64 && t.bytes() == 128);
    INGINE_CHECK(t.nb[0] == 2 && t.nb[1] == 16 && t.nb[2] == 64 && t.nb[3] == 128);
    INGINE_CHECK(t.is_contiguous());
    const Tensor r = t.reshape({32, 2});
    INGINE_CHECK(r.ne[0] == 32 && r.ne[1] == 2 && r.ne[2] == 1);
    const Tensor s = t.slice(1, 1, 2);
    INGINE_CHECK(addr(s.data) == addr(&dummy) + 16 && s.ne[1] == 2 && !s.is_contiguous());
    INGINE_CHECK(throws([&] { (void)t.reshape({7}); }));
    INGINE_CHECK(ingine::dtype_size(DType::FP8_E4M3FN) == 1);
    INGINE_CHECK(std::strcmp(ingine::dtype_name(DType::FP8_E4M3FN), "fp8_e4m3fn") == 0);
}

void test_arena() {
    DeviceArena arena(std::size_t(1) << 20);
    INGINE_CHECK(arena.capacity() == (std::size_t(1) << 20));
    INGINE_CHECK(arena.used() == 0);

    const ingine::DeviceSpan a = arena.alloc_bytes(100);
    INGINE_CHECK(a.data == arena.base() && a.bytes == 100);
    const ingine::DeviceSpan b = arena.alloc_bytes(10, 512);
    INGINE_CHECK(addr(b.data) % 512 == 0 && addr(b.data) >= addr(a.data) + 100);
    INGINE_CHECK(throws([&] { (void)arena.alloc_bytes(8, 3); }));
    INGINE_CHECK(throws([&] { (void)arena.alloc_bytes(0); }));

    const std::size_t before_scope = arena.used();
    {
        auto scope        = arena.scope();
        const Tensor x    = arena.alloc(DType::FP32, {256, 4});
        INGINE_CHECK(x.bytes() == 4096 && addr(x.data) % 256 == 0);
        INGINE_CHECK(arena.used() > before_scope);
    }
    INGINE_CHECK(arena.used() == before_scope);
    INGINE_CHECK(arena.peak_used() >= before_scope + 4096);

    bool bad_alloc = false;
    try {
        (void)arena.alloc_bytes(std::size_t(2) << 20);
    } catch (const std::bad_alloc&) { bad_alloc = true; }
    INGINE_CHECK(bad_alloc);
    INGINE_CHECK(arena.used() == before_scope);

    // Data written through arena allocations round-trips.
    const Tensor y = arena.alloc(DType::I32, {1000});
    std::vector<std::int32_t> host(1000);
    std::iota(host.begin(), host.end(), -500);
    INGINE_TEST_CUDA(cudaMemcpy(y.data, host.data(), y.bytes(), cudaMemcpyHostToDevice));
    std::vector<std::int32_t> back(1000);
    INGINE_TEST_CUDA(cudaMemcpy(back.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
    INGINE_CHECK(back == host);

    arena.reset();
    INGINE_CHECK(arena.used() == 0);
    arena.reset_peak();
    INGINE_CHECK(arena.peak_used() == 0);

    // Moves transfer ownership.
    DeviceArena moved(std::move(arena));
    INGINE_CHECK(moved.capacity() == (std::size_t(1) << 20));
    INGINE_CHECK(arena.base() == nullptr);
    INGINE_CHECK(throws([&] { (void)arena.alloc_bytes(16); }));
}

void test_buffers() {
    DeviceBuffer buf(4096);
    buf.fill(0x5a);
    std::vector<std::uint8_t> host(4096);
    buf.copy_to_host(host.data(), host.size());
    for (std::uint8_t v : host) { INGINE_CHECK(v == 0x5a); }
    std::vector<std::uint8_t> src(100);
    std::iota(src.begin(), src.end(), std::uint8_t(1));
    buf.copy_from_host(src.data(), src.size(), 1000);
    buf.copy_to_host(host.data(), host.size());
    INGINE_CHECK(std::memcmp(host.data() + 1000, src.data(), src.size()) == 0);
    INGINE_CHECK(host[999] == 0x5a && host[1100] == 0x5a);
    INGINE_CHECK(throws([&] { buf.copy_from_host(src.data(), src.size(), 4000); }));

    // A borrowed arena over the buffer does not free it.
    {
        DeviceArena borrowed(ingine::DeviceSpan{buf.p, buf.bytes});
        INGINE_CHECK(borrowed.alloc_bytes(64).data == buf.p);
    }
    buf.fill(0);

    ingine::PinnedHostBuffer pinned(1 << 16);
    INGINE_CHECK(pinned.data() != nullptr && pinned.size() == (1u << 16));
    cudaPointerAttributes attrs{};
    INGINE_TEST_CUDA(cudaPointerGetAttributes(&attrs, pinned.data()));
    INGINE_CHECK(attrs.type == cudaMemoryTypeHost);
}

// DeviceHeap packs buffers back to back (aligned), maps memory in whole pages only as it grows across them, keeps
// every byte written through the growth, and survives a move.
void test_heap() {
    ingine::DeviceHeap heap;
    void* a = heap.alloc(1000);
    void* b = heap.alloc(10, 1024);
    INGINE_CHECK(addr(b) % 1024 == 0 && addr(b) - addr(a) == 1024);
    const std::size_t page = heap.mapped();
    INGINE_CHECK(page >= (2u << 20) && heap.used() == 1034);
    std::vector<std::uint8_t> src(3 * page + 12345);
    std::iota(src.begin(), src.end(), std::uint8_t(7));
    void* c = heap.alloc(src.size());  // spans pages mapped by this call
    INGINE_CHECK(heap.mapped() >= heap.used() && heap.mapped() - heap.used() < page);
    INGINE_TEST_CUDA(cudaMemcpy(c, src.data(), src.size(), cudaMemcpyHostToDevice));
    for (int i = 0; i < 40; ++i) heap.alloc(page / 3);  // more growth after the write
    ingine::DeviceHeap moved = std::move(heap);
    std::vector<std::uint8_t> back(src.size());
    INGINE_TEST_CUDA(cudaMemcpy(back.data(), c, back.size(), cudaMemcpyDeviceToHost));
    INGINE_CHECK(back == src);
    INGINE_CHECK(heap.used() == 0 && moved.used() > 0);
    INGINE_CHECK(throws([&] { moved.alloc(0); }));
}

// [Agent] SplitBuffer: pages placed as the predicate says (here: the first 3 MiB of every 5 MiB slice on the GPU), the
// whole range written and read back across the GPU/host boundaries, sizes reported, moves leave the source empty.
bool first_3_of_5(std::size_t first, std::size_t last, const void*) {
    constexpr std::size_t slice = std::size_t(5) << 20, device = std::size_t(3) << 20;
    for (std::size_t s = first / slice; s * slice <= last; ++s)
        if (std::max(first, s * slice) < s * slice + device) return true;
    return false;
}

void test_split() {
    const std::size_t bytes = std::size_t(15) << 20;  // three slices: GPU pages [0,8) and [10,14) MiB (a page holding any GPU byte)
    ingine::SplitBuffer b(bytes, &first_3_of_5, nullptr);
    INGINE_CHECK(b.data() != nullptr);
    INGINE_CHECK(b.device_bytes() + b.host_bytes() == (std::size_t(16) << 20));  // 15 MiB rounded to 2 MiB pages
    INGINE_CHECK(b.device_bytes() == (std::size_t(12) << 20) && b.host_bytes() == (std::size_t(4) << 20));
    std::vector<std::uint8_t> src(bytes);
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = std::uint8_t(i * 131 + (i >> 20));
    INGINE_TEST_CUDA(cudaMemcpy(b.data(), src.data(), bytes, cudaMemcpyHostToDevice));
    DeviceBuffer d(bytes);
    INGINE_TEST_CUDA(cudaMemcpy(d.p, b.data(), bytes, cudaMemcpyDeviceToDevice));  // a copy engine reads both kinds
    std::vector<std::uint8_t> back(bytes);
    INGINE_TEST_CUDA(cudaMemcpy(back.data(), d.p, bytes, cudaMemcpyDeviceToHost));
    INGINE_CHECK(back == src);
    INGINE_TEST_CUDA(cudaMemset(b.data(), 0, bytes));
    ingine::SplitBuffer moved = std::move(b);
    INGINE_CHECK(b.data() == nullptr && b.device_bytes() == 0 && moved.data() != nullptr);
    INGINE_TEST_CUDA(cudaMemcpy(back.data(), moved.data(), bytes, cudaMemcpyDeviceToHost));
    INGINE_CHECK(std::all_of(back.begin(), back.end(), [](std::uint8_t v) { return v == 0; }));
    INGINE_CHECK(throws([] { ingine::SplitBuffer(0, &first_3_of_5, nullptr); }));
}

} // namespace

int main() {
    test_tensor();
    if (ingine::test::skip_without_gpu()) { return ingine::test::kSkip; }
    ingine::DeviceContext ctx(0);
    test_arena();
    test_buffers();
    test_heap();
    test_split();
    std::printf("PASS core_arena\n");
    return 0;
}
