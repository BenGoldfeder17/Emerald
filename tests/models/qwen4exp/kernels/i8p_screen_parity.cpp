// tests/models/qwen4exp/kernels/i8p_screen_parity.cpp - the int8 head behind its 2-bit copy (i8p_screen.hpp) against the
// exact head (i8p_head, every row):
//   k 1..64, 1 to 130 columns: the K largest entries of every column, their order and their bits are the exact head's and
//   every other entry is below them; k 0: every entry is the exact head's; twice in a row, over a scratch of any contents;
//   how far a logit ever lay above the copy's approximation, in the standard deviations its margin counts in, which must
//   stay below three quarters of the margin (four fifths with --head); the rows scored exactly;
//   a copy whose margins are a sixth of what they should be: the rows scored exactly give it away, and the whole head runs;
//   a column that is not finite beside finite ones: every row of it as the exact head's.
// Columns point at rows of the head as a model's do, some at several rows at once, some at none.
//
//   i8p_screen_parity [n_out] [seeds]                          synthetic rows and columns
//   i8p_screen_parity --head FILE --x FILE [--cols N] [--skip N] [--every N] [--bench]
// FILE of --head: a pack's head_i8 section (the int8 rows, then their FP32 scales); of --x: windows of head inputs, each
// two int32 (columns, kind) and its FP32 rows. --bench: us per call, the screens and the exact head side by side.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_screen.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);      \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace i8 = basalt::prefill::i8;
using namespace basalt::kernels;

constexpr int K = 2048, TW = 130;   // the widest window checked
constexpr int kKeeps[] = {1, 2, 20, 64};

int fails = 0;
void fail(const char* what, int T, int k, long a = 0, long b = 0) {
    if (++fails <= 20) std::printf("FAIL %s: T %d k %d (%ld %ld)\n", what, T, k, a, b);
}

struct Buffers {
    int n = 0;
    void *planes = nullptr, *copy = nullptr, *scratch = nullptr, *old = nullptr;
    float *x = nullptr, *y = nullptr, *ref = nullptr;
    int* k = nullptr;
    cudaStream_t s = nullptr;
};

Buffers make(const std::vector<int8_t>& codes, const std::vector<float>& scales) {
    Buffers b;
    b.n = (int) scales.size();
    CK(cudaStreamCreate(&b.s));
    CK(cudaMalloc(&b.planes, w8a8_plane_bytes(b.n, K)));
    CK(cudaMemcpy(b.planes, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(i8::plane_scales(b.planes, b.n, K), scales.data(), scales.size() * 4, cudaMemcpyHostToDevice));
    i8p_pack(b.planes, K, b.n, b.s);
    CK(cudaMalloc(&b.copy, i8p_screen_bytes(b.n)));
    CK(cudaMemset(b.copy, 0xa5, i8p_screen_bytes(b.n)));
    i8p_screen_pack(b.planes, K, b.n, b.copy, b.s);
    CK(cudaStreamSynchronize(b.s));
    CK(cudaMalloc(&b.x, (size_t) TW * K * 4));
    CK(cudaMalloc(&b.y, (size_t) TW * b.n * 4));
    CK(cudaMalloc(&b.ref, (size_t) TW * b.n * 4));
    CK(cudaMalloc(&b.k, 4));
    CK(cudaMalloc(&b.scratch, i8p_screen_scratch_bytes(b.n)));
    CK(cudaMemset(b.scratch, 0xff, i8p_screen_scratch_bytes(b.n)));
    CK(cudaMalloc(&b.old, i8p_vhead_scratch_bytes()));
    CK(cudaMemset(b.old, 0, i8p_vhead_scratch_bytes()));
    return b;
}
void drop(Buffers& b) {
    for (void* p : {b.planes, b.copy, b.scratch, b.old, (void*) b.x, (void*) b.y, (void*) b.ref, (void*) b.k}) CK(cudaFree(p));
    CK(cudaStreamDestroy(b.s));
}

std::vector<float> down(const Buffers& b, const float* d, int T) {
    std::vector<float> v((size_t) T * b.n);
    CK(cudaMemcpyAsync(v.data(), d, v.size() * 4, cudaMemcpyDeviceToHost, b.s));
    CK(cudaStreamSynchronize(b.s));
    return v;
}

template <class F>
void each_column(int T, F&& f) {
    const int nt = std::min(T, 8);
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&, i] { for (int t = i; t < T; t += nt) f(t); });
    for (std::thread& t : th) t.join();
}

struct Best {   // the exact head's 64 best rows of a column, the larger first, the lower row on a tie
    std::array<int, kI8pKeepMax> row;
};
std::vector<Best> best_of(const std::vector<float>& ref, int n, int T) {
    std::vector<Best> out((size_t) T);
    each_column(T, [&](int t) {
        const float* y = ref.data() + (size_t) t * n;
        auto before = [&](int a, int b) { return y[a] > y[b] || (y[a] == y[b] && a < b); };
        std::vector<int> o((size_t) n);
        for (int r = 0; r < n; ++r) o[(size_t) r] = r;
        std::partial_sort(o.begin(), o.begin() + kI8pKeepMax, o.end(), before);
        std::copy_n(o.begin(), kI8pKeepMax, out[(size_t) t].row.begin());
    });
    return out;
}

struct Seen {
    std::vector<long> scored;         // rows scored exactly, a column (k 64 and k 1 apart)
    std::vector<long> scored1;
    // the logits' distance above the approximation in sigmas: the largest (all rows, a column's 64 best, its best), its squares' sum
    double worst = 0.0, worst_top = 0.0, worst_best = 0.0, below = 0.0, sum2 = 0.0;
    int64_t rows = 0, over[10] = {}, top_over[10] = {};   // rows past 1, 2, .. 10 sigmas above, and those among the 64 best
};

void check_window(Buffers& b, int T, Seen& seen, bool all_keeps) {
    const int n = b.n;
    w8a8_quantize(b.x, b.x, K, T, b.s);
    i8p_head(b.planes, K, n, b.x, T, b.ref, b.s);
    const std::vector<float> ref = down(b, b.ref, T);
    const std::vector<Best> best = best_of(ref, n, T);
    std::vector<long> scored((size_t) T);
    std::vector<int> bad((size_t) T);
    for (int keep : kKeeps) {
        if (!all_keeps && keep != 1 && keep != kI8pKeepMax) continue;
        for (int rep = 0; rep < (all_keeps ? 2 : 1); ++rep) {
            CK(cudaMemcpyAsync(b.k, &keep, 4, cudaMemcpyHostToDevice, b.s));
            CK(cudaMemsetAsync(b.y, 0x7f, (size_t) T * n * 4, b.s));
            i8p_screen_vhead(b.copy, b.planes, K, n, b.x, T, b.y, b.k, b.scratch, b.s);
            const std::vector<float> got = down(b, b.y, T);
            each_column(T, [&](int t) {
                const float *rc = ref.data() + (size_t) t * n, *vc = got.data() + (size_t) t * n;
                bad[(size_t) t] = -1;
                std::vector<uint8_t> in((size_t) n, 0);
                for (int i = 0; i < keep; ++i) {
                    const int r = best[(size_t) t].row[(size_t) i];
                    in[(size_t) r] = 1;
                    if (std::memcmp(&rc[r], &vc[r], 4) != 0 && bad[(size_t) t] < 0) bad[(size_t) t] = r;
                }
                const int last = best[(size_t) t].row[(size_t) keep - 1];
                const float kth = rc[last];
                long s = 0;
                for (int r = 0; r < n; ++r) {
                    const bool same = std::memcmp(&rc[r], &vc[r], 4) == 0;
                    s += same;
                    // an entry outside the K best: its own logit, which the order puts behind them, or below them all
                    if (!in[(size_t) r] && !same && !(vc[r] < kth) && bad[(size_t) t] < 0) bad[(size_t) t] = r;
                }
                scored[(size_t) t] = s;
            });
            for (int t = 0; t < T; ++t)
                if (bad[(size_t) t] >= 0) fail("the K best rows against the exact head", T, keep, t, bad[(size_t) t]);
            if (rep == 0 && keep == kI8pKeepMax) seen.scored.insert(seen.scored.end(), scored.begin(), scored.end());
            if (rep == 0 && keep == 1) seen.scored1.insert(seen.scored1.end(), scored.begin(), scored.end());
        }
    }
    if (all_keeps) {
        const int zero = 0;
        CK(cudaMemcpyAsync(b.k, &zero, 4, cudaMemcpyHostToDevice, b.s));
        CK(cudaMemsetAsync(b.y, 0x7f, (size_t) T * n * 4, b.s));
        i8p_screen_vhead(b.copy, b.planes, K, n, b.x, T, b.y, b.k, b.scratch, b.s);
        const std::vector<float> got = down(b, b.y, T);
        if (std::memcmp(got.data(), ref.data(), got.size() * 4) != 0) fail("k 0 against the exact head", T, 0);
    }
    if (T > kI8pScreenCols) return;
    // the approximation and its sigma: the edges at 0 and at 1
    const int one = 1;
    CK(cudaMemcpyAsync(b.k, &one, 4, cudaMemcpyHostToDevice, b.s));
    i8p_screen_edges(b.copy, K, n, b.x, T, 0.0f, b.y, b.k, b.scratch, b.s);
    const std::vector<float> mid = down(b, b.y, T);
    i8p_screen_edges(b.copy, K, n, b.x, T, 1.0f, b.y, b.k, b.scratch, b.s);
    const std::vector<float> up = down(b, b.y, T);
    std::vector<Seen> part((size_t) T);
    each_column(T, [&](int t) {
        Seen& p = part[(size_t) t];
        for (int r = 0; r < n; ++r) {
            const size_t i = (size_t) t * n + (size_t) r;
            const double sg = (double) up[i] - (double) mid[i];
            if (!(sg > 0.0)) continue;
            const double z = ((double) ref[i] - (double) mid[i]) / sg;
            p.worst = std::max(p.worst, z);
            p.below = std::max(p.below, -z);
            p.sum2 += z * z;
            ++p.rows;
            for (int j = 0; j < 10 && z > j + 1; ++j) ++p.over[j];
        }
        for (int r : best[(size_t) t].row) {
            const size_t i = (size_t) t * n + (size_t) r;
            if (!(up[i] > mid[i])) continue;
            const double z = ((double) ref[i] - mid[i]) / ((double) up[i] - mid[i]);
            p.worst_top = std::max(p.worst_top, z);
            if (r == best[(size_t) t].row[0]) p.worst_best = std::max(p.worst_best, z);
            for (int j = 0; j < 10 && z > j + 1; ++j) ++p.top_over[j];
        }
    });
    for (const Seen& p : part) {
        seen.worst = std::max(seen.worst, p.worst);
        seen.worst_top = std::max(seen.worst_top, p.worst_top);
        seen.worst_best = std::max(seen.worst_best, p.worst_best);
        seen.below = std::max(seen.below, p.below);
        seen.sum2 += p.sum2;
        seen.rows += p.rows;
        for (int j = 0; j < 10; ++j) { seen.over[j] += p.over[j]; seen.top_over[j] += p.top_over[j]; }
    }
}

void print_list(const char* what, std::vector<long> v) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    double mean = 0.0;
    for (long x : v) mean += (double) x / (double) v.size();
    std::printf("rows scored exactly, %s: mean %.0f, median %ld, 99%% %ld, most %ld\n", what, mean, v[v.size() / 2],
                v[v.size() * 99 / 100], v.back());
}
void print_seen(const Seen& s) {
    print_list("k 1", s.scored1);
    print_list("k 64", s.scored);
    std::printf("logits against the approximation, %lld rows: rms %.3f sigma; the farthest above %.2f (a list's margin: %.0f), of a "
                "column's 64 best %.2f, of its best %.2f (its margin: %.0f), below %.2f\nrows farther above than", (long long) s.rows,
                std::sqrt(s.sum2 / (double) std::max<int64_t>(s.rows, 1)), s.worst, (double) i8p_screen_sigmas(2), s.worst_top,
                s.worst_best, (double) i8p_screen_sigmas(1), s.below);
    for (int j = 2; j < 10; ++j) std::printf(" %d: %lld", j + 1, (long long) s.over[j]);
    std::printf("; of the 64 best");
    for (int j = 2; j < 10; ++j) std::printf(" %d: %lld", j + 1, (long long) s.top_over[j]);
    std::printf("\n");
}

template <class F>
double graph_us(cudaStream_t s, F&& body, int replays = 21) {
    cudaGraph_t g;
    cudaGraphExec_t e;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    body();
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&e, g, 0));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(e, s));
    std::vector<float> ms;
    for (int r = 0; r < replays; ++r) {
        CK(cudaEventRecord(a, s));
        CK(cudaGraphLaunch(e, s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float t;
        CK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaGraphExecDestroy(e));
    CK(cudaGraphDestroy(g));
    return ms[ms.size() / 2] * 1e3;
}

void bench(Buffers& b) {
    std::printf("us per call, %d rows (medians of 21 graph replays)\n  T    exact   6-bit k1  6-bit k64   2-bit k1  2-bit k20  2-bit k64  "
                "its sweep    2-bit k0\n", b.n);
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 48, 64, 96, 128}) {
        w8a8_quantize(b.x, b.x, K, T, b.s);
        const double e = graph_us(b.s, [&] { i8p_head(b.planes, K, b.n, b.x, T, b.ref, b.s); });
        double v[7] = {};
        for (int i = 0; i < 7; ++i) {
            const int keep = i == 0 || i == 2 || i == 5 ? 1 : i == 3 ? 20 : i == 6 ? 0 : 64;
            CK(cudaMemcpy(b.k, &keep, 4, cudaMemcpyHostToDevice));
            if (i < 2 && T > i8p_vhead_columns()) continue;
            if (i == 5 && T > kI8pScreenCols) continue;
            v[i] = graph_us(b.s, [&] {
                if (i < 2) i8p_vhead(b.planes, K, b.n, b.x, T, b.y, b.k, b.old, b.s);
                else if (i != 5) i8p_screen_vhead(b.copy, b.planes, K, b.n, b.x, T, b.y, b.k, b.scratch, b.s);
                else i8p_screen_edges(b.copy, K, b.n, b.x, T, -1.0f, b.y, b.k, b.scratch, b.s);
            });
        }
        std::printf("%3d %8.0f %10.0f %10.0f %10.0f %10.0f %10.0f %10.0f %10.0f\n", T, e, v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
    }
}

// The same over blocks of TW columns taken all along the file of --x: what a window costs depends on its columns, since a
// few of them (one in a hundred) have most of the head within the margin.
void bench_states(Buffers& b, const std::vector<float>& pool) {
    const size_t blocks = pool.size() / ((size_t) TW * K);
    if (blocks == 0) return;
    std::printf("us per call over %zu places of the file: mean (the slowest)\n  T         exact        6-bit k1       6-bit k20        "
                "2-bit k1       2-bit k20\n", blocks);
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 48, 64}) {
        std::printf("%3d", T);
        for (int i = 0; i < 5; ++i) {
            if ((i == 1 || i == 2) && T > i8p_vhead_columns()) { std::printf(" %15s", "-"); continue; }
            const int keep = i == 2 || i == 4 ? 20 : 1;
            CK(cudaMemcpy(b.k, &keep, 4, cudaMemcpyHostToDevice));
            double sum = 0.0, most = 0.0;
            for (size_t p = 0; p < blocks; ++p) {
                CK(cudaMemcpy(b.x, pool.data() + p * TW * K, (size_t) T * K * 4, cudaMemcpyHostToDevice));
                w8a8_quantize(b.x, b.x, K, T, b.s);
                const double us = graph_us(b.s, [&] {
                    if (i == 0) i8p_head(b.planes, K, b.n, b.x, T, b.ref, b.s);
                    else if (i < 3) i8p_vhead(b.planes, K, b.n, b.x, T, b.y, b.k, b.old, b.s);
                    else i8p_screen_vhead(b.copy, b.planes, K, b.n, b.x, T, b.y, b.k, b.scratch, b.s);
                }, 5);
                sum += us / (double) blocks;
                most = std::max(most, us);
            }
            std::printf(" %7.0f (%5.0f)", sum, most);
        }
        std::printf("\n");
    }
}

// one column of infinities among finite ones
void not_finite(Buffers& b) {
    for (int T : {2, 5, 12}) {
        std::vector<float> x((size_t) T * K);
        CK(cudaMemcpy(x.data(), b.x, x.size() * 4, cudaMemcpyDeviceToHost));
        const std::vector<float> was = x;
        for (int k = 0; k < K; k += 3) x[(size_t) K + k] = k % 2 ? INFINITY : -INFINITY;
        CK(cudaMemcpy(b.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        w8a8_quantize(b.x, b.x, K, T, b.s);
        i8p_head(b.planes, K, b.n, b.x, T, b.ref, b.s);
        const std::vector<float> ref = down(b, b.ref, T);
        for (int keep : {1, 20}) {
            CK(cudaMemcpyAsync(b.k, &keep, 4, cudaMemcpyHostToDevice, b.s));
            i8p_screen_vhead(b.copy, b.planes, K, b.n, b.x, T, b.y, b.k, b.scratch, b.s);
            const std::vector<float> got = down(b, b.y, T);
            if (std::memcmp(got.data() + b.n, ref.data() + b.n, (size_t) b.n * 4) != 0) fail("a column that is not finite", T, keep, 1);
            const int top = (int) (std::max_element(ref.begin(), ref.begin() + b.n) - ref.begin());
            if ((int) (std::max_element(got.begin(), got.begin() + b.n) - got.begin()) != top) fail("the column beside it", T, keep, 0);
        }
        CK(cudaMemcpy(b.x, was.data(), was.size() * 4, cudaMemcpyHostToDevice));
    }
}

// the records' error scales (the third float of 32 bytes behind the codes) cut to a sixth, last of all: the copy is spoilt
void short_margins(Buffers& b) {
    uint8_t* recs = static_cast<uint8_t*>(b.copy) + (size_t) b.n * (K / 4);
    std::vector<float> r((size_t) b.n * 8);
    CK(cudaMemcpy(r.data(), recs, r.size() * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < b.n; ++i) r[(size_t) i * 8 + 2] /= 6.0f;
    CK(cudaMemcpy(recs, r.data(), r.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(b.scratch, 0, i8p_screen_scratch_bytes(b.n)));
    for (int T : {8, 24, 64}) {
        w8a8_quantize(b.x, b.x, K, T, b.s);
        i8p_head(b.planes, K, b.n, b.x, T, b.ref, b.s);
        const std::vector<float> ref = down(b, b.ref, T);
        const int keep = kI8pKeepMax;
        CK(cudaMemcpyAsync(b.k, &keep, 4, cudaMemcpyHostToDevice, b.s));
        i8p_screen_vhead(b.copy, b.planes, K, b.n, b.x, T, b.y, b.k, b.scratch, b.s);
        const std::vector<float> got = down(b, b.y, T);
        if (std::memcmp(got.data(), ref.data(), got.size() * 4) != 0) fail("margins that do not fit went unnoticed", T, keep);
    }
    if (i8p_screen_fallbacks(b.scratch, b.s) != 3) fail("windows counted", 0, 0, i8p_screen_fallbacks(b.scratch, b.s));
}

// rows as a trained head's: positions of their own mean and spread, rows of different sizes, a few far codes
void synthetic(int n, std::mt19937& rng, std::vector<int8_t>& codes, std::vector<float>& scales, std::vector<float>& x) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.25f, 2.0f);
    std::vector<float> mu(K), d(K);
    for (int k = 0; k < K; ++k) {
        mu[(size_t) k] = 0.4f * nd(rng);
        d[(size_t) k] = 0.5f + 0.5f * ud(rng);
    }
    codes.resize((size_t) n * K);
    scales.resize((size_t) n);
    for (int r = 0; r < n; ++r) {
        const float spread = 12.0f + 12.0f * ud(rng);
        for (int k = 0; k < K; ++k) {
            const int q = (int) std::lrint(spread * (mu[(size_t) k] + d[(size_t) k] * nd(rng)));
            codes[(size_t) r * K + k] = (int8_t) std::clamp(q, -127, 127);
        }
        if (r % 97 == 0) codes[(size_t) r * K + (r * 7) % K] = (int8_t) ((r & 1) ? 127 : -127);
        if (r % 1009 == 0) std::fill_n(codes.begin() + (int64_t) r * K, K, (int8_t) 0);
        scales[(size_t) r] = 0.3f * ud(rng) / 127.0f;
    }
    x.resize((size_t) TW * K);
    for (int t = 0; t < TW; ++t) {
        for (int k = 0; k < K; ++k) x[(size_t) t * K + k] = nd(rng) * (k % 211 == t % 211 ? 20.0f : 1.0f);
        for (int j = 0; j < t % 5; ++j) {   // toward j rows
            const int r = (int) (rng() % (unsigned) n);
            for (int k = 0; k < K; ++k) x[(size_t) t * K + k] += 0.02f * (float) codes[(size_t) r * K + k];
        }
    }
    for (int k = 0; k < K; ++k) x[(size_t) 7 * K + k] = 0.0f;   // a column of zeros: every logit is one
}

}  // namespace

int main(int argc, char** argv) {
    std::string head, xs;
    long cols = 4096, skip = 0, every = 1, nth = 0;
    bool do_bench = false;
    std::vector<int> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--head" && i + 1 < argc) head = argv[++i];
        else if (a == "--x" && i + 1 < argc) xs = argv[++i];
        else if (a == "--cols" && i + 1 < argc) cols = std::atol(argv[++i]);
        else if (a == "--skip" && i + 1 < argc) skip = std::atol(argv[++i]);
        else if (a == "--every" && i + 1 < argc) every = std::max(std::atol(argv[++i]), 1l);
        else pos.push_back(std::atoi(argv[i]));
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("i8p_screen_parity: no CUDA device, skipped\n");
        return 77;
    }
    if (!head.empty()) {
        std::vector<int8_t> codes;
        std::vector<float> scales;
        std::FILE* f = std::fopen(head.c_str(), "rb");
        if (f == nullptr) { std::printf("cannot read %s\n", head.c_str()); return 1; }
        constexpr int n = 248320;
        codes.resize((size_t) n * K);
        scales.resize((size_t) n);
        if (std::fread(codes.data(), 1, codes.size(), f) != codes.size() || std::fread(scales.data(), 4, scales.size(), f) != scales.size()) {
            std::printf("%s is not a head of %d rows\n", head.c_str(), n);
            return 1;
        }
        std::fclose(f);
        Buffers b = make(codes, scales);
        Seen seen;
        long windows = 0, seen_cols = 0, by_t[TW + 1] = {};
        std::vector<float> keep((size_t) TW * K);   // the last columns, for the timings
        size_t kept = 0;
        std::vector<float> pool, block;             // and a block of them every 2,000 columns
        long read = 0;
        if (std::FILE* g = std::fopen(xs.c_str(), "rb")) {
            int32_t hd[2];
            std::vector<float> rows;
            while (seen_cols < cols && std::fread(hd, 4, 2, g) == 2) {
                rows.resize((size_t) hd[0] * K);
                if (std::fread(rows.data(), 4, rows.size(), g) != rows.size()) break;
                const int T = std::min(hd[0], TW);
                if (do_bench && (read % 2000 < 1000 || !block.empty())) {
                    block.insert(block.end(), rows.begin(), rows.end());
                    if (block.size() >= (size_t) TW * K) {
                        pool.insert(pool.end(), block.begin(), block.begin() + (int64_t) TW * K);
                        block.clear();
                        read = 1000;
                    }
                }
                read += hd[0];
                if ((skip -= hd[0]) >= 0 || nth++ % every != 0) continue;
                CK(cudaMemcpy(b.x, rows.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice));
                check_window(b, T, seen, false);
                for (int t = 0; t < T; ++t, ++kept) std::copy_n(rows.data() + (size_t) t * K, K, keep.data() + (kept % TW) * K);
                ++windows;
                ++by_t[T];
                seen_cols += T;
            }
            std::fclose(g);
        } else {
            std::printf("cannot read %s\n", xs.c_str());
            return 1;
        }
        std::printf("%ld windows, %ld columns; windows by columns:", windows, seen_cols);
        for (int t = 1; t <= TW; ++t) if (by_t[t] > 0) std::printf(" %d:%ld", t, by_t[t]);
        std::printf("\n");
        if (kept >= (size_t) TW) {   // the same columns side by side in windows of every width
            CK(cudaMemcpy(b.x, keep.data(), keep.size() * 4, cudaMemcpyHostToDevice));
            for (int T : {1, 3, 8, 9, 16, 17, 24, 32, 33, 40, 48, 56, 63, 64, 65, 128, 130}) check_window(b, T, seen, true);
        }
        print_seen(seen);
        if (seen.worst > 0.8 * i8p_screen_sigmas(kI8pKeepMax) || seen.worst_best > 0.8 * i8p_screen_sigmas(1))
            fail("a logit past four fifths of the margin", 0, 0, (long) seen.worst);
        if (do_bench) {
            bench(b);
            bench_states(b, pool);
        }
        drop(b);
    } else {
        const int n_out = !pos.empty() ? pos[0] : 20096, seeds = pos.size() > 1 ? pos[1] : 2;
        for (int seed = 1; seed <= seeds; ++seed) {
            std::mt19937 rng((unsigned) seed);
            std::vector<int8_t> codes;
            std::vector<float> scales, x;
            synthetic(n_out, rng, codes, scales, x);
            Buffers b = make(codes, scales);
            CK(cudaMemcpy(b.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            Seen seen;
            for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 24, 25, 32, 33, 40, 47, 48, 56, 63, 64, 65, 72, 128, 130}) check_window(b, T, seen, true);
            print_seen(seen);
            if (seen.worst > 0.75 * i8p_screen_sigmas(kI8pKeepMax)) fail("a logit past three quarters of the margin", 0, 0, (long) seen.worst);
            if (do_bench) bench(b);
            not_finite(b);
            short_margins(b);
            drop(b);
        }
    }
    std::printf("i8p_screen_parity: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
