// src/models/mistral5/kernels/ram_experts_parity.cpp - the grouped expert kernel over blobs in the host's memory: on an integrated
// GPU the experts that are in the machine's RAM are read there by the card's kernels (TierExperts::place). Checks that the
// rows have the bits of the same blobs in the card's memory, and that a kernel queued before the host overwrote a blob
// reads the new bytes once the host has said so (a place refilled between two layers of one launched window).
// --bench also prints the kernel's time over each kind of memory, at the window shapes of a decode.
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace bk = basalt::kernels;
namespace m5 = basalt::models::mistral5;

namespace {

constexpr int kNE = 512, kK = 10, kLT = 768, kF = 4096, kMaxRows = 16, kPairs = kMaxRows * kK;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
T* device(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}

void fill(uint8_t* p, size_t bytes, uint64_t seed) {
    uint64_t s = seed * 0x9e3779b97f4a7c15ull + 1;
    const auto next = [&] {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return s;
    };
    for (size_t o = 0; o < bytes; o += 17) {   // MXFP4: a block's scale and 32 values
        p[o] = (uint8_t) (120 + (next() & 3));
        const uint64_t a = next(), b = next();
        std::memcpy(p + o + 1, &a, 8);
        std::memcpy(p + o + 9, &b, 8);
    }
}

int run(bool bench) {
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, kLT, kF);
    bk::native_expert_gateless(L, 16.f);
    const size_t blob = L.bytes, total = blob * (size_t) kPairs;
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    uint64_t mapped = 0;
    uint8_t* vmm = basalt::core::vmm::alloc_host(total, mapped, false);
    uint8_t* pinned = nullptr;
    ck(cudaHostAlloc((void**) &pinned, total, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    uint8_t* pinned_dev = nullptr;
    ck(cudaHostGetDevicePointer((void**) &pinned_dev, pinned, 0), "device pointer");
    uint8_t* card = device<uint8_t>(total);
    fill(pinned, total, 1);
    ck(cudaMemcpy(card, pinned, total, cudaMemcpyHostToDevice), "copy");
    if (vmm) std::memcpy(vmm, pinned, total);
    else std::printf("no host VMM on this device: only cudaHostAlloc is checked\n");

    float* lat = device<float>((size_t) kMaxRows * kLT);
    std::vector<float> lat_h((size_t) kMaxRows * kLT);
    for (size_t i = 0; i < lat_h.size(); ++i) lat_h[i] = (float) ((i * 2654435761u >> 7) % 2001) * 0.006f - 6.f;
    ck(cudaMemcpy(lat, lat_h.data(), lat_h.size() * 4, cudaMemcpyHostToDevice), "copy");
    uint8_t* exq = device<uint8_t>((size_t) kMaxRows * kLT / 32 * 36);
    bk::native_quantize_q8_1(lat, exq, kLT, kMaxRows, st);

    unsigned long long* tab = device<unsigned long long>(kNE);
    unsigned long long* ptr = device<unsigned long long>(kPairs);
    int32_t *start = device<int32_t>(kPairs + 2), *ng = device<int32_t>(1), *dst = device<int32_t>(kPairs), *tok = device<int32_t>(kPairs),
            *ids = device<int32_t>(kPairs);
    void* scr = device<uint8_t>(bk::native_expert_scratch_bytes(L, kPairs));
    float* out = device<float>((size_t) kPairs * kLT);
    std::vector<int32_t> ids_h((size_t) kPairs);
    for (int p = 0; p < kPairs; ++p) ids_h[(size_t) p] = (p * 7) % kPairs;   // a distinct expert each
    ck(cudaMemcpy(ids, ids_h.data(), ids_h.size() * 4, cudaMemcpyHostToDevice), "copy");

    const auto table = [&](const uint8_t* base) {
        std::vector<unsigned long long> t(kNE, 0);
        for (int e = 0; e < kPairs; ++e) t[(size_t) e] = (unsigned long long) (uintptr_t) (base + (size_t) e * blob);
        ck(cudaMemcpy(tab, t.data(), t.size() * 8, cudaMemcpyHostToDevice), "table");
    };
    const auto launch = [&](int rows) {
        bk::moe_plan(ids, rows, kK, kNE, tab, ptr, start, ng, dst, tok, st);
        bk::native_expert_grouped(L, ptr, start, ng, dst, tok, rows * kK, rows * kK, exq, scr, out, st);
    };
    const auto rows_of = [&](int rows) {
        std::vector<float> h((size_t) rows * kK * kLT);
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaMemcpy(h.data(), out, h.size() * 4, cudaMemcpyDeviceToHost), "read");
        return h;
    };

    int bad = 0;
    struct Mem {
        const char* name;
        const uint8_t* at;
    };
    const Mem mems[] = {{"card", card}, {"host VMM", vmm}, {"cudaHostAlloc", pinned_dev}};
    std::vector<float> want;
    for (const Mem& m : mems) {
        if (!m.at) continue;
        table(m.at);
        ck(cudaMemset(out, 0, (size_t) kPairs * kLT * 4), "memset");
        launch(kMaxRows);
        const std::vector<float> got = rows_of(kMaxRows);
        if (m.at == card) want = got;
        const bool same = std::memcmp(got.data(), want.data(), want.size() * 4) == 0;
        std::printf("%-14s %s\n", m.name, same ? "the card's bits" : "DIFFERS from the card's memory");
        bad += !same;
    }

    // A queued window: layer A's experts from the host's places, the ring, the host overwrites the places and answers,
    // layer B's experts from the same places. B must see the new bytes.
    if (uint8_t* place = vmm ? vmm : pinned) {
        const uint8_t* place_dev = vmm ? vmm : pinned_dev;
        std::vector<uint8_t> next(total);
        fill(next.data(), total, 2);
        ck(cudaMemcpy(card, next.data(), total, cudaMemcpyHostToDevice), "copy");
        table(card);
        launch(kMaxRows);
        const std::vector<float> want_b = rows_of(kMaxRows);

        m5::MoeBell *bell = nullptr, *bell_dev = nullptr;
        float *x_m = nullptr, *x_dev = nullptr, *rows_m = nullptr, *rows_dev = nullptr;
        int32_t *ids_m = nullptr, *ids_dev = nullptr;
        ck(cudaHostAlloc((void**) &bell, sizeof *bell, cudaHostAllocMapped), "bell");
        ck(cudaHostGetDevicePointer((void**) &bell_dev, bell, 0), "bell");
        ck(cudaHostAlloc((void**) &x_m, (size_t) kMaxRows * kLT * 4, cudaHostAllocMapped), "x");
        ck(cudaHostGetDevicePointer((void**) &x_dev, x_m, 0), "x");
        ck(cudaHostAlloc((void**) &ids_m, (size_t) kPairs * 4, cudaHostAllocMapped), "ids");
        ck(cudaHostGetDevicePointer((void**) &ids_dev, ids_m, 0), "ids");
        ck(cudaHostAlloc((void**) &rows_m, (size_t) kPairs * kLT * 4, cudaHostAllocMapped), "rows");
        ck(cudaHostGetDevicePointer((void**) &rows_dev, rows_m, 0), "rows");
        *bell = m5::MoeBell{};
        uint32_t* seq = device<uint32_t>(1);
        ck(cudaMemset(seq, 0, 4), "seq");
        unsigned long long* none = device<unsigned long long>(kNE);
        ck(cudaMemset(none, 0, (size_t) kNE * 8), "none");
        table(place_dev);
        float* sink = device<float>((size_t) kPairs * kLT);
        for (int round = 0; round < 4; ++round) {
            std::memcpy(place, pinned, vmm ? total : 0);
            if (!vmm) fill(place, total, 1);
            std::atomic<bool> up{false};
            std::thread host([&] {
                up.store(true);
                std::atomic_ref<uint32_t> ring(bell->ring), fin(bell->done), ticket(bell->ticket);
                while (!ring.load(std::memory_order_acquire)) std::this_thread::yield();
                ring.store(0);
                std::memcpy(place, next.data(), total);
                fin.store(ticket.load(), std::memory_order_release);
            });
            while (!up.load()) std::this_thread::yield();
            launch(kMaxRows);   // A
            m5::moe_ring(ids, kMaxRows, kK, none, lat, kLT, 0, x_dev, ids_dev, bell_dev, seq, st);
            m5::moe_merge(ids, kMaxRows, kK, none, rows_dev, sink, kLT, bell_dev, seq, st);
            launch(kMaxRows);   // B
            const std::vector<float> got = rows_of(kMaxRows);
            host.join();
            const bool same = std::memcmp(got.data(), want_b.data(), want_b.size() * 4) == 0;
            std::printf("overwritten between two layers, round %d: %s\n", round, same ? "the new bytes" : "STALE BYTES");
            bad += !same;
        }
        fill(pinned, total, 1);
        if (vmm) std::memcpy(vmm, pinned, total);
        ck(cudaMemcpy(card, pinned, total, cudaMemcpyHostToDevice), "copy");
    }

    if (bench)
        for (int rows : {1, 3, 6, 12, 16})
            for (const Mem& m : mems) {
                if (!m.at) continue;
                table(m.at);
                for (int i = 0; i < 4; ++i) launch(rows);
                ck(cudaStreamSynchronize(st), "sync");
                const int iters = 60;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) launch(rows);
                ck(cudaStreamSynchronize(st), "sync");
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
                std::printf("BENCH rows %2d experts %3d %-14s %8.1f us  %6.1f GB/s\n", rows, rows * kK, m.name, us,
                            (double) rows * kK * (double) blob / us / 1e3);
            }
    std::printf(bad ? "ram_experts_parity: %d FAILED\n" : "ram_experts_parity: ok\n", bad);
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ram_experts_parity: %s\n", e.what());
        return 1;
    }
}
