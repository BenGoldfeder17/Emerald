// tests/models/nemotronh/attn_prompt_test.cpp - the prompt attention over fp16 cells (kernels/attn_prompt.cu) against the
// kernel for cells of any format (attn_mma.cu's attn_prompt_cells): the same bits, whatever the chunk's place, its width and
// how the cells lie, no row behind the chunk written and no cell behind it used. With --bench: one layer's time over a chunk
// of 2,048 rows at three depths, both kernels in turn. Exits 77 without a GPU.
#include "basalt/models/nemotronh/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::nemotronh;

namespace {

constexpr int H = 32, KV = 2, HD = 128, kCell = KV * HD * 2, kGuard = 16;   // kGuard: rows behind the chunk, to stay as they are
constexpr int64_t kStride = 12 * kCell;   // a position's cell of Cascade-3: six layers' keys and values
int g_fail = 0;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// Queries, keys and values drawn from a normal distribution; the cells read a table of draws in a scrambled order. `stride` 0:
// the keys side by side, then the values.
struct Layer {
    float *q = nullptr, *out = nullptr;
    uint8_t* kv = nullptr;
    AttnPrompt a;
    int64_t keys;
    int most;   // rows a chunk may have
    float q_std;
    Layer(int64_t keys_, int most_, float q_std_, int64_t stride) : keys(keys_), most(most_), q_std(q_std_) {
        std::mt19937 rng(77);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<__half> tab(1 << 20), cells((size_t) keys * 2 * KV * HD);
        for (__half& x : tab) x = __float2half_rn(nd(rng));
        for (int64_t p = 0; p < 2 * keys; ++p)
            std::memcpy(&cells[(size_t) (p * KV * HD)], &tab[(size_t) ((p * 63352 + p / 131) % ((1 << 20) - KV * HD))], kCell);
        std::vector<float> hq((size_t) most * H * HD);
        for (float& x : hq) x = nd(rng) * q_std;
        ck(cudaMalloc(&q, hq.size() * 4));
        ck(cudaMalloc(&out, (size_t) (most + kGuard) * H * HD * 4));
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMalloc(&kv, (size_t) (keys * (stride ? stride : 2 * kCell))));
        if (stride) ck(cudaMemcpy2D(kv, (size_t) stride, cells.data(), 2 * kCell, 2 * kCell, (size_t) keys, cudaMemcpyHostToDevice));
        else ck(cudaMemcpy(kv, cells.data(), (size_t) keys * 2 * kCell, cudaMemcpyHostToDevice));
        a.q = q, a.out = out, a.kv_type = KvType::F16, a.sh = AttnShape{H, KV, HD};
        a.kv = SegKv{kv, kv + (stride ? kCell : keys * kCell), keys, stride, stride};
    }
    ~Layer() { cudaFree(q), cudaFree(out), cudaFree(kv); }
    Layer(const Layer&) = delete;
    Layer& operator=(const Layer&) = delete;

    void launch(bool cells, int rows) const { cells ? attn_prompt_cells(a, rows, nullptr) : attn_prompt(a, rows, nullptr); }
    std::vector<uint32_t> run(bool cells, int rows) const {
        std::vector<uint32_t> r((size_t) (rows + kGuard) * H * HD);
        ck(cudaMemset(out, 0xff, r.size() * 4));
        launch(cells, rows);
        ck(cudaMemcpy(r.data(), out, r.size() * 4, cudaMemcpyDeviceToHost));
        return r;
    }

    // The cells from `from` on hold no numbers, as memory that was never written may. A masked key weighs 0: over an ordinary
    // number that adds 0 and nobody sees that the kernel took the cell, over these the sum is no number either.
    void unwritten(int64_t from) {
        const int64_t each = a.kv.cs ? a.kv.cs : kCell;
        const size_t n = (size_t) ((keys - from) * each);
        ck(cudaMemset(static_cast<uint8_t*>(a.kv.k) + from * each, 0x7f, n));   // the values too, where they lie beside the keys
        if (!a.kv.cs) ck(cudaMemset(static_cast<uint8_t*>(a.kv.v) + from * each, 0x7f, n));
        blank = true;
    }

    // The chunk of `rows` positions from `pos0`: every bit of both kernels' output
    void same_bits(int64_t pos0, int rows) {
        a.pos0 = pos0;
        const std::vector<uint32_t> want = run(true, rows), got = run(false, rows);
        size_t diff = 0, bad = 0, behind = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const bool in = i < (size_t) rows * H * HD;
            diff += in && want[i] != got[i];
            bad += in && (want[i] & 0x7f800000u) == 0x7f800000u;   // no number: a row neither kernel wrote
            behind += !in && got[i] != 0xffffffffu;
        }
        const bool ok = diff == 0 && bad == 0 && behind == 0;
        ++cases;
        if (ok) return;
        if (++fails <= 5)
            std::printf("FAIL rows %d from %lld, queries of %g, stride %lld: %zu values differ, %zu are no number, %zu written behind\n", rows,
                        (long long) pos0, q_std, (long long) a.kv.cs, diff, bad, behind);
        ++g_fail;
    }
    int cases = 0, fails = 0;
    bool blank = false;
    void report() const {
        std::printf("%s %d chunks among %lld keys, queries of %g, stride %lld%s: %d differ\n", fails ? "FAIL" : "ok  ", cases, (long long) keys, q_std,
                    (long long) a.kv.cs, blank ? ", no numbers behind the chunk" : "", fails);
    }

    double ms(bool cells, int rows) const {
        const int n = std::max(3, (int) (400000 / keys));
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0));
        ck(cudaEventCreate(&e1));
        launch(cells, rows);
        ck(cudaEventRecord(e0));
        for (int i = 0; i < n; ++i) launch(cells, rows);
        ck(cudaEventRecord(e1));
        ck(cudaEventSynchronize(e1));
        float t = 0;
        ck(cudaEventElapsedTime(&t, e0, e1));
        ck(cudaEventDestroy(e0));
        ck(cudaEventDestroy(e1));
        return t / n;
    }
};

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    // Starts at a tile's edge, beside it and inside it; widths around the kernels' tiles, blocks and waves of blocks. Queries
    // of 6 give scores of a wide range, so new largest ones far into the prefix.
    for (const float q_std : {1.f, 6.f}) {
        Layer d(7100, 2048, q_std, kStride);
        for (const int64_t pos0 : {0, 1, 15, 16, 17, 31, 32, 33, 1000, 2048, 5043})
            for (const int rows : {1, 2, 7, 8, 9, 11, 12, 13, 15, 16, 17, 31, 32, 33, 100, 255, 256, 257, 576, 777, 2047, 2048}) d.same_bits(pos0, rows);
        d.report();
        Layer side(3000, 2048, q_std, 0);
        for (const int64_t pos0 : {0, 21, 952})   // the last one ends with the last cell there is
            for (const int rows : {1, 17, 300, 2048}) side.same_bits(pos0, rows);
        side.report();
    }
    {
        Layer d(36864, 2048, 3.f, kStride);
        d.same_bits(34816, 2048);
        d.same_bits(34803, 1999);
        d.report();
    }
    // Each chunk ends before the one ahead of it, so the cells behind it can lose their numbers for good
    for (const int64_t stride : {kStride, (int64_t) 0}) {
        Layer d(7100, 2048, 1.f, stride);
        for (const int64_t pos0 : {5043, 2976, 921})
            for (const int rows : {2048, 777, 257, 100, 31, 16, 7, 1}) {
                d.unwritten(pos0 + rows);
                d.same_bits(pos0, rows);
            }
        d.report();
    }
    if (argc > 1 && std::string(argv[1]) == "--bench")
        for (const int64_t keys : {2048, 34816, 100352}) {
            Layer d(keys, 2048, 1.f, kStride);
            d.a.pos0 = keys - 2048;
            const double flop = 4.0 * 2048 * H * HD * ((double) keys - 1024);   // scores and values
            for (const bool cells : {true, false, false, true}) {
                const double ms = d.ms(cells, 2048);
                std::printf("bench %6lld keys, %-17s %7.2f ms, %5.1f TFLOP/s\n", (long long) keys, cells ? "attn_prompt_cells" : "attn_prompt", ms,
                            flop / ms * 1e-9);
            }
        }
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
