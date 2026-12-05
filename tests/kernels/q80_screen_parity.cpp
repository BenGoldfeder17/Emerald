// tests/kernels/q80_screen_parity.cpp - the screened argmax of a plain Q8_0 head (q80_screen.hpp) at the real width (3072),
// on a random head:
//   1. Planted logits (noise plus two rows' directions, the runner-up 0..4.5 units behind): the pick against the argmax of
//      native_mmvq's one-column logits (the head pass it replaces: native_mmvq + the greedy sampler) and against a CPU
//      reference (dequantize, accumulate in double); the pick's logit against native_mmvq's at that row, bitwise; the
//      same pick from a second call.
//   2. A tie: a row copied below the planted one; both the replaced path and the screen take the lower row.
//   3. Unplanted random activations (flat logits, every tile near the best): the overflow path; picks that differ from
//      the exact argmax are counted, the pick's logit is still native_mmvq's.
//   4. A head whose rows end inside a tile (4,113 rows): the rows past the end never win.
//   5. Cold microbench: the screen against native_mmvq + the greedy sampler, on a flat and on a planted activation.
//   q80_screen_parity [head rows] [trials]
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
constexpr int n_in = 3072, bpr = n_in / 32, blk = 34;
constexpr size_t rb = (size_t) bpr * blk;   // bytes per row

// row r of a Q8_0 head, dequantized
void dequant(const std::vector<uint8_t>& hw, int64_t r, std::vector<float>& out) {
    out.assign((size_t) n_in, 0.0f);
    for (int b = 0; b < bpr; ++b) {
        const uint8_t* bp = &hw[(size_t) r * rb + (size_t) b * blk];
        __half dh;
        std::memcpy(&dh, bp, 2);
        const float d = __half2float(dh);
        for (int l = 0; l < 32; ++l) out[(size_t) b * 32 + l] = d * (float) (int8_t) bp[2 + l];
    }
}
// the q8_1 activation as the kernels read it: per block {d as half, sum as half} then 32 codes
void dequant_x(const std::vector<uint8_t>& hx, std::vector<double>& out) {
    out.assign((size_t) n_in, 0.0);
    for (int b = 0; b < bpr; ++b) {
        const uint8_t* bp = &hx[(size_t) b * 36];
        __half dh;
        std::memcpy(&dh, bp, 2);
        const double d = __half2float(dh);
        for (int l = 0; l < 32; ++l) out[(size_t) b * 32 + l] = d * (double) (int8_t) bp[4 + l];
    }
}

struct Head {
    int rows = 0;
    std::vector<uint8_t> hw;
    void* w = nullptr;        // the head
    void* screen = nullptr;   // its copy
    void* scratch = nullptr;
};

Head make_head(int rows, std::mt19937& rng, cudaStream_t s) {
    std::normal_distribution<float> nd(0.f, 1.f);
    Head h;
    h.rows = rows;
    h.hw.resize((size_t) rows * rb);
    for (size_t i = 0; i < h.hw.size(); i += 4) {
        const uint32_t r = rng();
        std::memcpy(&h.hw[i], &r, std::min<size_t>(4, h.hw.size() - i));
    }
    for (size_t b = 0; b < (size_t) rows * bpr; ++b) {   // finite block scales, of a head's size
        const __half d = __float2half(std::fabs(nd(rng)) * 2e-4f + 1e-5f);
        std::memcpy(&h.hw[b * blk], &d, 2);
    }
    ck(cudaMalloc(&h.w, h.hw.size()), "w");
    ck(cudaMemcpy(h.w, h.hw.data(), h.hw.size(), cudaMemcpyHostToDevice), "w up");
    ck(cudaMalloc(&h.screen, k::q80_screen_bytes(n_in, rows)), "screen");
    ck(cudaMalloc(&h.scratch, k::q80_screen_scratch_bytes(rows)), "scratch");
    k::q80_screen_pack(h.w, n_in, rows, h.screen, s);
    ck(cudaStreamSynchronize(s), "pack");
    return h;
}

void free_head(Head& h) {
    cudaFree(h.w);
    cudaFree(h.screen);
    cudaFree(h.scratch);
}

struct Bufs {
    float* x = nullptr;
    void* xq = nullptr;
    float* y = nullptr;
    int32_t* id = nullptr;   // [0] the screen's pick, [1] its second call's, [2] the replaced path's
    float* lg = nullptr;     // the screen's pick logit
};

// The replaced path (native_mmvq's logits, the greedy sampler's pick) and the screen, on the activation in b.x.
void run_both(const Head& h, Bufs& b, cudaStream_t s) {
    k::native_quantize_q8_1(b.x, b.xq, n_in, 1, s);
    k::native_mmvq(8, h.w, b.xq, b.y, n_in, h.rows, 1, s);
    k::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.f;
    k::sample_tokens(b.y, 1, h.rows, nullptr, 0, sp, b.id + 2, s);
    k::q80_screen_top1(h.screen, h.w, b.xq, n_in, h.rows, h.scratch, b.id, s, b.lg);
    k::q80_screen_top1(h.screen, h.w, b.xq, n_in, h.rows, h.scratch, b.id + 1, s);
}

// Activation: noise of `noise` (in units of the head's logit spread) plus the directions of `planted` rows, the first
// 20 units up and the others `behind[i]` units below it.
void plant(const Head& h, const std::vector<int>& planted, const std::vector<double>& behind, float xs, float noise,
           std::mt19937& rng, std::vector<float>& hxf) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> dq;
    for (auto& v : hxf) v = noise * xs * nd(rng);
    for (size_t pl = 0; pl < planted.size(); ++pl) {
        dequant(h.hw, planted[pl], dq);
        double nn = 0;
        for (float v : dq) nn += (double) v * v;
        const double alpha = (20.0 - behind[pl]) / nn;
        for (int i = 0; i < n_in; ++i) hxf[(size_t) i] += (float) (alpha * dq[(size_t) i]);
    }
}
}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 120832;
    const int trials = argc > 2 ? std::atoi(argv[2]) : 300;
    if (!k::q80_screen_supported(n_in)) { std::printf("no screen at %d\n", n_in); return 1; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    Head h = make_head(rows, rng, s);
    Bufs b;
    ck(cudaMalloc(&b.x, (size_t) n_in * 4), "x");
    ck(cudaMalloc(&b.xq, k::native_q8_1_bytes(n_in, 1)), "xq");
    ck(cudaMalloc(&b.y, (size_t) rows * 4), "y");
    ck(cudaMalloc(&b.id, 16), "id");
    ck(cudaMalloc(&b.lg, 16), "lg");
    int fail = 0;
    std::vector<float> hxf((size_t) n_in), a((size_t) rows), dq;
    std::vector<uint8_t> hxq(k::native_q8_1_bytes(n_in, 1));
    std::vector<double> xd;

    // the head's spread on random input, to scale the planted rows
    for (auto& v : hxf) v = nd(rng);
    ck(cudaMemcpy(b.x, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
    run_both(h, b, s);
    ck(cudaMemcpy(a.data(), b.y, a.size() * 4, cudaMemcpyDeviceToHost), "a");
    double m1 = 0, m2 = 0;
    for (float v : a) { m1 += v; m2 += (double) v * v; }
    const double sd = std::sqrt(m2 / rows - (m1 / rows) * (m1 / rows));
    const float xs = (float) (3.0 / sd);

    // 1. planted logits
    {
        int miss = 0, miss_cpu = 0, ties = 0, bits = 0, again = 0;
        double max_abs = 0, max_rel = 0;
        for (int tr = 0; tr < trials; ++tr) {
            const int r0 = (int) (rng() % (unsigned) rows), r1 = (int) (rng() % (unsigned) rows);
            plant(h, {r0, r1}, {0.0, (double) (rng() % 5) + 0.5 * (rng() % 2)}, xs, 0.8f, rng, hxf);
            ck(cudaMemcpy(b.x, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
            run_both(h, b, s);
            ck(cudaStreamSynchronize(s), "sync");
            int32_t id[3];
            float lg;
            ck(cudaMemcpy(id, b.id, 12, cudaMemcpyDeviceToHost), "id");
            ck(cudaMemcpy(&lg, b.lg, 4, cudaMemcpyDeviceToHost), "lg");
            ck(cudaMemcpy(a.data(), b.y, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(hxq.data(), b.xq, hxq.size(), cudaMemcpyDeviceToHost), "xq");
            miss += id[0] != id[2];
            again += id[0] != id[1];
            bits += std::memcmp(&lg, &a[(size_t) id[0]], 4) != 0;
            // the CPU reference over the rows near the best, and its error on them
            dequant_x(hxq, xd);
            int cbest = -1;
            double cv = -1e300, second = -1e300;
            for (int i = 0; i < rows; ++i) {
                if (a[(size_t) i] < a[(size_t) id[2]] - 1.0f) continue;
                dequant(h.hw, i, dq);
                double ref = 0, mag = 0;
                for (int j = 0; j < n_in; ++j) { ref += (double) dq[(size_t) j] * xd[(size_t) j]; mag += std::fabs((double) dq[(size_t) j] * xd[(size_t) j]); }
                const double e = std::fabs((double) a[(size_t) i] - ref);
                max_abs = std::max(max_abs, e);
                max_rel = std::max(max_rel, e / std::max(1e-30, mag));
                if (ref > cv) { second = cv; cv = ref; cbest = i; }
                else second = std::max(second, ref);
            }
            ties += cv - second < 1e-5;
            miss_cpu += cbest >= 0 && id[0] != cbest;
        }
        std::printf("planted, %d trials over %d rows: picks differing from the replaced path's %d, from the CPU reference's "
                    "%d (near-ties %d); pick logit vs native_mmvq: %s (%d differ); a second call: %s; native_mmvq vs CPU on "
                    "the near-best rows max abs %.3e, max rel (to the sum of |terms|) %.3e\n",
                    trials, rows, miss, miss_cpu, ties, bits ? "FAIL" : "bitwise", bits, again ? "DIFFERS" : "same", max_abs, max_rel);
        if (miss > trials / 100 || bits || again || max_rel > 1e-5) fail = 1;
    }
    // 2. a tie: row lo (below hi) holds hi's bytes; the planted row is hi
    {
        const int lo = 1000, hi = rows - 77;
        std::memcpy(&h.hw[(size_t) lo * rb], &h.hw[(size_t) hi * rb], rb);
        ck(cudaMemcpy((uint8_t*) h.w + (size_t) lo * rb, &h.hw[(size_t) hi * rb], rb, cudaMemcpyHostToDevice), "tie row");
        k::q80_screen_pack(h.w, n_in, rows, h.screen, s);
        plant(h, {hi}, {0.0}, xs, 0.5f, rng, hxf);
        ck(cudaMemcpy(b.x, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
        run_both(h, b, s);
        int32_t id[3];
        ck(cudaMemcpy(id, b.id, 12, cudaMemcpyDeviceToHost), "id");
        const bool ok = id[0] == lo && id[2] == lo;
        std::printf("tie between rows %d and %d: screen %d, replaced path %d: %s\n", lo, hi, id[0], id[2], ok ? "ok" : "FAIL");
        if (!ok) fail = 1;
    }
    // 3. unplanted random activations
    {
        int miss = 0, bits = 0, again = 0;
        const int n3 = std::max(1, trials / 10);
        for (int tr = 0; tr < n3; ++tr) {
            for (auto& v : hxf) v = nd(rng);
            ck(cudaMemcpy(b.x, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
            run_both(h, b, s);
            ck(cudaStreamSynchronize(s), "sync");
            int32_t id[3];
            float lg;
            ck(cudaMemcpy(id, b.id, 12, cudaMemcpyDeviceToHost), "id");
            ck(cudaMemcpy(&lg, b.lg, 4, cudaMemcpyDeviceToHost), "lg");
            ck(cudaMemcpy(a.data(), b.y, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            miss += id[0] != id[2];
            again += id[0] != id[1];
            bits += std::memcmp(&lg, &a[(size_t) id[0]], 4) != 0;
        }
        std::printf("unplanted, %d trials (flat logits, the overflow path): picks differing from the replaced path's %d; "
                    "pick logit vs native_mmvq: %s; a second call: %s\n", n3, miss, bits ? "FAIL" : "bitwise", again ? "DIFFERS" : "same");
        if (bits || again) fail = 1;
    }
    // 4. a head that ends inside a tile
    {
        Head t = make_head(4113, rng, s);
        int miss = 0, bits = 0, past = 0;
        for (int tr = 0; tr < 40; ++tr) {
            const int r0 = 4096 + (int) (rng() % 17u);   // the last tile's rows
            plant(t, {r0}, {0.0}, xs, 0.8f, rng, hxf);
            ck(cudaMemcpy(b.x, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
            run_both(t, b, s);
            int32_t id[3];
            float lg;
            ck(cudaMemcpy(id, b.id, 12, cudaMemcpyDeviceToHost), "id");
            ck(cudaMemcpy(&lg, b.lg, 4, cudaMemcpyDeviceToHost), "lg");
            ck(cudaMemcpy(a.data(), b.y, (size_t) t.rows * 4, cudaMemcpyDeviceToHost), "a");
            miss += id[0] != id[2];
            past += id[0] >= t.rows;
            bits += id[0] < t.rows && std::memcmp(&lg, &a[(size_t) id[0]], 4) != 0;
        }
        std::printf("4,113 rows, planted in the last tile: picks differing %d, past the end %d, pick logit %s\n", miss, past,
                    bits ? "FAIL" : "bitwise");
        if (miss > 1 || past || bits) fail = 1;
        free_head(t);
    }
    // 5. cold microbench: the screen against native_mmvq + the greedy sampler, on a flat activation (every tile near the
    // best: the overflow path) and on a planted one (a few rows near the best)
    {
        void* flush = nullptr;
        ck(cudaMalloc(&flush, 512u << 20), "flush");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        k::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.f;
        const double mb_sc = (double) k::q80_screen_bytes(n_in, rows) / 1e6, mb_hd = (double) rows * rb / 1e6;
        for (int planted = 0; planted < 2; ++planted) {
            if (planted) plant(h, {(int) (rng() % (unsigned) rows)}, {0.0}, xs, 0.8f, rng, hxf);
            else for (auto& v : hxf) v = nd(rng);
            ck(cudaMemcpy(b.x, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
            k::native_quantize_q8_1(b.x, b.xq, n_in, 1, s);
            float tot[2] = {0, 0};
            const int reps = 60;
            for (int it = 0; it < reps + 4; ++it)
                for (int v = 0; v < 2; ++v) {
                    ck(cudaMemsetAsync(flush, it, 512u << 20, s), "flush");
                    cudaEventRecord(e0, s);
                    if (v == 0) k::q80_screen_top1(h.screen, h.w, b.xq, n_in, rows, h.scratch, b.id, s);
                    else {
                        k::native_mmvq(8, h.w, b.xq, b.y, n_in, rows, 1, s);
                        k::sample_tokens(b.y, 1, rows, nullptr, 0, sp, b.id + 2, s);
                    }
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (it >= 4) tot[v] += ms;
                }
            const double u0 = 1e3 * tot[0] / reps, u1 = 1e3 * tot[1] / reps;
            std::printf("cold, %d rows of %d, %s activation: screen %.1f us (copy %.1f MB, %.0f GB/s) | native_mmvq + greedy "
                        "sampler %.1f us (%.1f MB, %.0f GB/s) | %.2fx\n",
                        rows, n_in, planted ? "planted" : "flat", u0, mb_sc, mb_sc * 1e3 / u0, u1, mb_hd, mb_hd * 1e3 / u1, u1 / u0);
        }
        cudaFree(flush);
    }
    ck(cudaGetLastError(), "end");
    free_head(h);

    // 6. q80_screen_vhead at N_IN = 2048 (Qwen4-35B-A3B shape): top-64 exactness across NC = 1, 4, 8 + col_from + bench
    {
        constexpr int vn = 2048, vbpr = vn / 32, vrb = vbpr * blk;
        const int vrows = 65536;
        std::vector<uint8_t> vhw((size_t) vrows * vrb);
        for (size_t i = 0; i < vhw.size(); i += 4) {
            const uint32_t r = rng();
            std::memcpy(&vhw[i], &r, std::min<size_t>(4, vhw.size() - i));
        }
        for (size_t bi = 0; bi < (size_t) vrows * vbpr; ++bi) {
            const __half d = __float2half(std::fabs(nd(rng)) * 2e-4f + 1e-5f);
            std::memcpy(&vhw[bi * blk], &d, 2);
        }
        void *vw = nullptr, *vsc = nullptr, *vscr = nullptr, *vxq = nullptr;
        float *vx = nullptr, *vy_ref = nullptr, *vy_scr = nullptr;
        int* d_cf = nullptr;
        ck(cudaMalloc(&vw, vhw.size()), "vw");
        ck(cudaMemcpy(vw, vhw.data(), vhw.size(), cudaMemcpyHostToDevice), "vw up");
        ck(cudaMalloc(&vsc, k::q80_screen_bytes(vn, vrows)), "vsc");
        ck(cudaMalloc(&vscr, k::q80_screen_vhead_scratch_bytes()), "vscr");
        ck(cudaMemset(vscr, 0, k::q80_screen_vhead_scratch_bytes()), "vscr 0");
        ck(cudaMalloc(&vx, (size_t) 8 * vn * 4), "vx");
        ck(cudaMalloc(&vxq, k::native_q8_1_bytes(vn, 8)), "vxq");
        ck(cudaMalloc(&vy_ref, (size_t) 8 * vrows * 4), "vy_ref");
        ck(cudaMalloc(&vy_scr, (size_t) 8 * vrows * 4), "vy_scr");
        ck(cudaMalloc(&d_cf, 4), "cf");
        k::q80_screen_pack(vw, vn, vrows, vsc, s);
        ck(cudaStreamSynchronize(s), "vpack");

        auto dequant2k = [&](int r, std::vector<float>& out) {
            out.assign(vn, 0.0f);
            for (int bi = 0; bi < vbpr; ++bi) {
                const uint8_t* bp = &vhw[(size_t) r * vrb + (size_t) bi * blk];
                __half dh;
                std::memcpy(&dh, bp, 2);
                const float d = __half2float(dh);
                for (int l = 0; l < 32; ++l) out[(size_t) bi * 32 + l] = d * (float) (int8_t) bp[2 + l];
            }
        };
        std::vector<float> hx8((size_t) 8 * vn), ref((size_t) 8 * vrows), got((size_t) 8 * vrows), dq2;
        for (int c = 0; c < 8; ++c) {
            for (int i = 0; i < vn; ++i) hx8[(size_t) c * vn + i] = xs * 0.8f * nd(rng);
            for (int p = 0; p < 8; ++p) {
                const int pr = (int) (rng() % (unsigned) vrows);
                dequant2k(pr, dq2);
                double nn = 0;
                for (float v : dq2) nn += (double) v * v;
                const double alpha = (20.0 - 1.5 * p) / nn;
                for (int i = 0; i < vn; ++i) hx8[(size_t) c * vn + i] += (float) (alpha * dq2[(size_t) i]);
            }
        }
        ck(cudaMemcpy(vx, hx8.data(), hx8.size() * 4, cudaMemcpyHostToDevice), "vx up");
        k::native_quantize_q8_1(vx, vxq, vn, 8, s);
        // exact 1-column reference for each column
        for (int c = 0; c < 8; ++c) {
            const char* xqc = (const char*) vxq + (size_t) c * k::native_q8_1_bytes(vn, 1);
            k::native_mmvq(8, vw, xqc, vy_ref + (size_t) c * vrows, vn, vrows, 1, s);
        }
        ck(cudaMemcpy(ref.data(), vy_ref, ref.size() * 4, cudaMemcpyDeviceToHost), "ref");

        int vmiss = 0, vbits = 0;
        for (int nc : {1, 2, 4, 8}) {
            k::q80_screen_vhead(vsc, vw, vxq, vy_scr, vn, vrows, nc, vscr, s, nullptr);
            ck(cudaMemcpy(got.data(), vy_scr, (size_t) nc * vrows * 4, cudaMemcpyDeviceToHost), "got");
            for (int c = 0; c < nc; ++c) {
                std::vector<int> ord_ref((size_t) vrows), ord_got((size_t) vrows);
                for (int r = 0; r < vrows; ++r) ord_ref[r] = ord_got[r] = r;
                const float* rc = ref.data() + (size_t) c * vrows;
                const float* gc = got.data() + (size_t) c * vrows;
                auto cmp = [](const float* p) {
                    return [p](int a, int b) { return p[a] > p[b] || (p[a] == p[b] && a < b); };
                };
                std::partial_sort(ord_ref.begin(), ord_ref.begin() + 64, ord_ref.end(), cmp(rc));
                std::partial_sort(ord_got.begin(), ord_got.begin() + 64, ord_got.end(), cmp(gc));
                for (int j = 0; j < 64; ++j) {
                    if (ord_ref[j] != ord_got[j]) ++vmiss;
                    else if (std::memcmp(&rc[ord_ref[j]], &gc[ord_got[j]], 4) != 0) ++vbits;
                }
            }
        }
        // col_from skip test + keep_d = 1 test: full skip leaves scratch clean for a subsequent run
        const int cf_all = 4, cf_part = 2, keep1 = 1;
        int* d_keep = nullptr;
        ck(cudaMalloc(&d_keep, 4), "d_keep");
        ck(cudaMemcpy(d_keep, &keep1, 4, cudaMemcpyHostToDevice), "keep1");
        ck(cudaMemcpy(d_cf, &cf_all, 4, cudaMemcpyHostToDevice), "cf_all");
        k::q80_screen_vhead(vsc, vw, vxq, vy_scr, vn, vrows, 4, vscr, s, d_cf, d_keep);
        ck(cudaMemcpy(d_cf, &cf_part, 4, cudaMemcpyHostToDevice), "cf_part");
        k::q80_screen_vhead(vsc, vw, vxq, vy_scr, vn, vrows, 4, vscr, s, d_cf, d_keep);
        ck(cudaMemcpy(got.data(), vy_scr, (size_t) 4 * vrows * 4, cudaMemcpyDeviceToHost), "got_cf");
        for (int c = 2; c < 4; ++c) {
            const float* rc = ref.data() + (size_t) c * vrows;
            const float* gc = got.data() + (size_t) c * vrows;
            const int best_r = (int) (std::max_element(rc, rc + vrows) - rc);
            const int best_g = (int) (std::max_element(gc, gc + vrows) - gc);
            if (best_r != best_g || std::memcmp(&rc[best_r], &gc[best_g], 4) != 0) ++vmiss;
        }
        cudaFree(d_keep);
        std::printf("q80_screen_vhead (%d x %d, NC=1,2,4,8 + col_from): top-64 misses %d, logit bit diffs %d\n",
                    vrows, vn, vmiss, vbits);
        if (vmiss || vbits) fail = 1;

        // Cold microbench of q80_screen_vhead vs native_mmvq at 248320 x 2048 for NC = 1, 2, 4, 6, 8
        if (argc > 3 && std::strcmp(argv[3], "--vbench") == 0) {
            const int brows = 248320;
            void *bw = nullptr, *bsc = nullptr, *bfl = nullptr;
            float* by = nullptr;
            ck(cudaMalloc(&bw, (size_t) brows * vrb), "bw");
            ck(cudaMemset(bw, 0, (size_t) brows * vrb), "bw 0");
            for (int r = 0; r < brows; r += vrows) {
                const int n = std::min(vrows, brows - r);
                ck(cudaMemcpy((uint8_t*) bw + (size_t) r * vrb, vhw.data(), (size_t) n * vrb, cudaMemcpyHostToDevice), "bw cp");
            }
            ck(cudaMalloc(&bsc, k::q80_screen_bytes(vn, brows)), "bsc");
            ck(cudaMalloc(&by, (size_t) 8 * brows * 4), "by");
            ck(cudaMalloc(&bfl, 512u << 20), "bfl");
            k::q80_screen_pack(bw, vn, brows, bsc, s);
            ck(cudaStreamSynchronize(s), "bpack");
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int nc : {1, 2, 4, 6, 8}) {
                float t_scr = 0, t_ref = 0;
                const int reps = 20;
                for (int it = 0; it < reps + 2; ++it) {
                    ck(cudaMemsetAsync(bfl, it, 512u << 20, s), "fl");
                    cudaEventRecord(e0, s);
                    k::q80_screen_vhead(bsc, bw, vxq, by, vn, brows, nc, vscr, s, nullptr);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (it >= 2) t_scr += ms;

                    ck(cudaMemsetAsync(bfl, it + 17, 512u << 20, s), "fl2");
                    cudaEventRecord(e0, s);
                    k::native_mmvq(8, bw, vxq, by, vn, brows, nc, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (it >= 2) t_ref += ms;
                }
                std::printf("vhead cold %dx%d NC=%d: screen %.2f ms | native_mmvq %.2f ms | %.2fx\n",
                            brows, vn, nc, t_scr / reps, t_ref / reps, t_ref / t_scr);
            }
            cudaFree(bfl);
            cudaFree(by);
            cudaFree(bsc);
            cudaFree(bw);
        }

        cudaFree(d_cf);
        cudaFree(vy_scr);
        cudaFree(vy_ref);
        cudaFree(vxq);
        cudaFree(vx);
        cudaFree(vscr);
        cudaFree(vsc);
        cudaFree(vw);
    }
    std::printf("%s\n", fail ? "q80_screen_parity: FAIL" : "q80_screen_parity: OK");
    return fail;
}
