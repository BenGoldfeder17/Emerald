// src/models/mistral5/kernels/ram_experts_parity.cpp - the grouped expert kernel over blobs in the host's memory: on an integrated
// GPU the experts that are in the machine's RAM are read there by the card's kernels (TierExperts::place). Checks that the
// rows have the bits of the same blobs in the card's memory, and that a kernel queued before the host overwrote a blob
// reads the new bytes once the host has said so (a place refilled between two layers of one launched window). Then a
// window of three layers as a session launches it, its file experts through ExpertStage's places.
// --bench also prints the kernel's time over each kind of memory, at the window shapes of a decode.
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/expert_stage.hpp"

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

// The places of a start: a 4-slot laptop's windows have 160 pairs, an expert is 3.2 MiB.
constexpr uint64_t kGiB = 1ull << 30, kBlobSize = 3342336;
static_assert(m5::ExpertStage::places(6 * kGiB, kBlobSize, 160, 512) == 160);
static_assert(m5::ExpertStage::places(2 * kGiB, kBlobSize, 160, 512) == 80);
static_assert(m5::ExpertStage::places(kGiB / 2, kBlobSize, 160, 512) == 64);
static_assert(m5::ExpertStage::places(64 * kGiB, kBlobSize, 1280, 512) == 512);
static_assert(m5::ExpertStage::places(0, kBlobSize, 1280, 512) == 160);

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

        // Three layers in one queue. In the first two, 60 experts are on the card and 100 are not: the host copies what the
        // places hold (64), and the other 36 when the card asks again (moe_more). It computes nothing. The third has every expert
        // on the card and does not ring: the second's places must not count for it. A window has as many visits as its 160 pairs
        // could need: the last one finds nothing left to ask for.
        if (vmm) {
            const int kOn = 60, slots = m5::ExpertStage::kSlots;
            auto stage = m5::ExpertStage::make(kNE, blob, slots, 3);
            if (!stage) throw std::runtime_error("no expert stage");
            std::vector<uint8_t> file_a(total), file_b = next;
            fill(file_a.data(), total, 3);
            std::vector<float> want_s[3], got_s[3];
            const std::vector<uint8_t>* files[3] = {&file_a, &file_b, &file_a};
            for (int l = 0; l < 3; ++l) {   // the card's own bits of each layer
                ck(cudaMemcpy(card, files[l]->data(), total, cudaMemcpyHostToDevice), "copy");
                table(card);
                launch(kMaxRows);
                want_s[l] = rows_of(kMaxRows);
            }
            uint8_t* cards[3] = {card, device<uint8_t>(total), nullptr};
            cards[2] = cards[0];
            ck(cudaMemcpy(cards[0], file_a.data(), total, cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy(cards[1], file_b.data(), total, cudaMemcpyHostToDevice), "copy");
            unsigned long long *tabs = device<unsigned long long>((size_t) 3 * kNE), *staged = device<unsigned long long>(kNE);
            float* outs = device<float>((size_t) 3 * kPairs * kLT);
            for (int l = 0; l < 3; ++l) {
                std::vector<unsigned long long> t(kNE, 0);
                for (int e = 0; e < (l == 2 ? kPairs : kOn); ++e) t[(size_t) e] = (unsigned long long) (uintptr_t) (cards[l] + (size_t) e * blob);
                ck(cudaMemcpy(tabs + (size_t) l * kNE, t.data(), t.size() * 8, cudaMemcpyHostToDevice), "table");
            }
            ck(cudaMemset(outs, 0, (size_t) 3 * kPairs * kLT * 4), "memset");
            int wrong = 0;   // visits out of turn
            std::thread host([&] {
                std::atomic_ref<uint32_t> ring(bell->ring), fin(bell->done), ticket(bell->ticket);
                for (int visit = 0; visit < 4; ++visit) {
                    uint32_t w = 0;
                    while (!(w = ring.load(std::memory_order_acquire))) std::this_thread::yield();
                    ring.store(0);
                    const int l = (int) (w >> 8 & 0xff);
                    if (((w & 4u) != 0) != (visit % 2 == 1) || l != visit / 2) ++wrong;
                    if (!(w & 4u)) {
                        stage->begin();
                        for (int p = 0; p < kPairs; ++p) {
                            const int e = ids_m[p];
                            if (e >= kOn) (void) stage->add(e, files[l]->data() + (size_t) e * blob, blob);
                        }
                    }
                    bell->more = stage->fill() ? 1 : 0;
                    fin.store(ticket.load(), std::memory_order_release);
                }
            });
            {
                const bk::PdlScope pdl(true, true);
                for (int l = 0; l < 3; ++l) {
                    const unsigned long long* t = tabs + (size_t) l * kNE;
                    float* o = outs + (size_t) l * kPairs * kLT;
                    m5::moe_ring(ids, kMaxRows, kK, t, lat, kLT, l, x_dev, ids_dev, bell_dev, seq, st);
                    bk::moe_plan(ids, kMaxRows, kK, kNE, t, ptr, start, ng, dst, tok, st);
                    bk::native_expert_grouped(L, ptr, start, ng, dst, tok, kPairs, kPairs, exq, scr, o, st);
                    m5::moe_merge(ids, kMaxRows, kK, t, rows_dev, o, kLT, bell_dev, seq, st, nullptr, 0, {}, stage->table());
                    for (int i = 0; i < (kPairs + slots - 1) / slots; ++i) {
                        if (i == 0) m5::moe_staged(ids, kMaxRows, kK, kNE, t, stage->table(), staged, st);
                        else m5::moe_more(ids, kMaxRows, kK, kNE, l, t, stage->table(), bell_dev, seq, staged, st);
                        {
                            const bk::PdlScope plain(false);
                            bk::moe_plan(ids, kMaxRows, kK, kNE, staged, ptr, start, ng, dst, tok, st);
                        }
                        bk::native_expert_grouped(L, ptr, start, ng, dst, tok, slots, kPairs, exq, scr, o, st, 2);
                    }
                }
            }
            ck(cudaStreamSynchronize(st), "sync");
            host.join();
            for (int l = 0; l < 3; ++l) {
                got_s[l].resize(want_s[l].size());
                ck(cudaMemcpy(got_s[l].data(), outs + (size_t) l * kPairs * kLT, got_s[l].size() * 4, cudaMemcpyDeviceToHost), "read");
                const bool same = std::memcmp(got_s[l].data(), want_s[l].data(), want_s[l].size() * 4) == 0;
                std::printf("layer %d of a window with places for the file's experts: %s\n", l, same ? "the card's bits" : "DIFFERS");
                bad += !same;
            }
            if (wrong) std::printf("%d visits out of turn\n", wrong), ++bad;
            if (stage->copied() != 2 * (kPairs - kOn) || stage->refills() != 2)
                std::printf("%lld experts copied, not %d, in %lld further visits, not 2\n", (long long) stage->copied(), 2 * (kPairs - kOn),
                            (long long) stage->refills()), ++bad;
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
    if (bench) {   // what a layer pays for visits it could have needed and did not
        m5::MoeBell *bell = nullptr, *bell_dev = nullptr;
        ck(cudaHostAlloc((void**) &bell, sizeof *bell, cudaHostAllocMapped), "bell");
        ck(cudaHostGetDevicePointer((void**) &bell_dev, bell, 0), "bell");
        *bell = m5::MoeBell{};
        uint32_t* seq = device<uint32_t>(1);
        unsigned long long *zero = nullptr, *zero_dev = nullptr, *staged = device<unsigned long long>(kNE);
        ck(cudaHostAlloc((void**) &zero, (size_t) kNE * 8, cudaHostAllocMapped), "table");
        ck(cudaHostGetDevicePointer((void**) &zero_dev, zero, 0), "table");
        std::memset(zero, 0, (size_t) kNE * 8);
        table(card);
        for (int more : {0, 2, 7}) {
            const auto layer = [&] {
                const bk::PdlScope pdl(true, true);
                launch(kMaxRows);
                for (int i = 0; i <= more; ++i) {
                    if (i == 0) m5::moe_staged(ids, kMaxRows, kK, kNE, tab, zero_dev, staged, st);
                    else m5::moe_more(ids, kMaxRows, kK, kNE, 0, tab, zero_dev, bell_dev, seq, staged, st);
                    {
                        const bk::PdlScope plain(false);
                        bk::moe_plan(ids, kMaxRows, kK, kNE, staged, ptr, start, ng, dst, tok, st);
                    }
                    bk::native_expert_grouped(L, ptr, start, ng, dst, tok, m5::ExpertStage::kSlots, kPairs, exq, scr, out, st, 2);
                }
            };
            for (int i = 0; i < 4; ++i) layer();
            ck(cudaStreamSynchronize(st), "sync");
            const int iters = 200;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) layer();
            ck(cudaStreamSynchronize(st), "sync");
            std::printf("BENCH a layer of 16 rows, all on the card, %d further visits: %7.1f us\n", more,
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters);
        }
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
