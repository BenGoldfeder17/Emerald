// tests/models/qwen4exp/prefill/kept_state_parity.cpp - a prompt chunk that keeps running states on its way (prefill/kept_rows.hpp)
// writes, bit for bit, the rows of one that keeps none, and each kept state is the one a chunk that ends there leaves: the gated
// delta rule with its conv history and the norm's int8 rows (gdn_recurrence_bf16), the QSA indexer's appends and the PLE history.
// Qwen4-35B-A3B's shape. Exit 77 without a CUDA device.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/prefill/kept_rows.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace k = basalt::kernels;
namespace q4 = basalt::models::qwen4exp;
using basalt::prefill::KeptState;
using basalt::prefill::detail::in_pieces;
using basalt::prefill::detail::KeptRow;

int failures = 0;
void check(const char* what, bool ok) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "kept_state_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <class T> T* dev(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy in");
    // the call may return before the bytes are there, and the stream under test does not wait for the default one: zeros of a
    // buffer that landed late were taken for the state kept in it
    ck(cudaStreamSynchronize(nullptr), "landed");
    return d;
}
template <class T> T* zeros(size_t n) { return dev(std::vector<T>(n)); }
bool same(const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    ck(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost), "copy out");
    ck(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost), "copy out");
    return std::memcmp(x.data(), y.data(), bytes) == 0;
}
std::mt19937 rng(7);
std::vector<float> randn(size_t n, float sd) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
std::vector<uint16_t> bf16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        out[i] = (uint16_t) (u >> 16);
    }
    return out;
}

constexpr int64_t T = 2055;                       // the last packet is a short one
const std::vector<int64_t> kRows{0, 16, 1040, 2048};   // before the first row, inside, and the last whole packet

void gdn(cudaStream_t s) {
    constexpr int64_t S = 128, HV = 32, C = 2 * 16 * S + HV * S, K = HV * S;
    const size_t state_n = (size_t) (S * HV * S), hist_n = (size_t) C * 3;
    const uint16_t *qkv = dev(bf16(randn((size_t) (T * C), 1.0f))), *z = dev(bf16(randn((size_t) (T * K), 1.0f)));
    const float *conv_w = dev(randn((size_t) C * 4, 0.4f)), *gamma = dev(randn((size_t) S, 1.0f)), *ab = dev(randn((size_t) (T * 2 * HV), 1.0f));
    const float *dt = dev(randn((size_t) HV, 1.0f)), *a = dev(std::vector<float>((size_t) HV, -0.05f));
    float *gate = zeros<float>((size_t) (T * HV)), *beta = zeros<float>((size_t) (T * HV));
    k::gdn_gates(ab, dt, a, gate, beta, T, s, (int) HV);
    void* work = nullptr;
    ck(cudaMalloc(&work, k::gdn_work_bytes(T, (int) HV)), "work");
    const std::vector<float> state0 = randn(state_n, 0.1f), hist0 = randn(hist_n, 1.0f);
    struct Out {
        float *state, *hist, *scales;
        uint16_t* y;
        int8_t* codes;
    };
    const auto fresh = [&] {
        return Out{dev(state0), dev(hist0), zeros<float>((size_t) T), zeros<uint16_t>((size_t) (T * K)), zeros<int8_t>((size_t) (T * K))};
    };
    const auto run = [&](const Out& o, int64_t at, int64_t n) {
        k::gdn_recurrence_bf16(o.state, o.hist, qkv + at * C, conv_w, gate + at * HV, beta + at * HV, z + at * K, gamma, 1e-6f, work,
                               o.y + at * K, n, s, k::GdnGate::Silu, nullptr, nullptr, nullptr, nullptr, (int) HV, o.codes + at * K,
                               o.scales + at);
    };
    const Out whole = fresh(), cut = fresh();
    run(whole, 0, T);
    std::vector<KeptState> states(kRows.size());
    std::vector<KeptRow> rows;
    std::vector<float*> to;
    for (size_t i = 0; i < kRows.size(); ++i) {
        rows.push_back({kRows[i], &states[i]});
        to.push_back(zeros<float>(state_n + hist_n));
    }
    (void) in_pieces(rows, T, [&](int64_t at, int64_t n) { run(cut, at, n); }, [&](const KeptRow& r) {
        float* const d = to[(size_t) (r.state - states.data())];
        ck(cudaMemcpyAsync(d, cut.state, state_n * 4, cudaMemcpyDeviceToDevice, s), "keep");
        ck(cudaMemcpyAsync(d + state_n, cut.hist, hist_n * 4, cudaMemcpyDeviceToDevice, s), "keep");
        return true;
    });
    ck(cudaStreamSynchronize(s), "gdn");
    // y is not compared: with int8 rows asked for, the kernel uses it as working memory and only the codes and scales are its output.
    check("gdn: its int8 rows and their scales", same(whole.codes, cut.codes, (size_t) (T * K)) && same(whole.scales, cut.scales, (size_t) T * 4));
    check("gdn: the state and the conv history after it", same(whole.state, cut.state, state_n * 4) && same(whole.hist, cut.hist, hist_n * 4));
    for (size_t i = 0; i < kRows.size(); ++i) {
        const Out part = fresh();
        if (kRows[i] > 0) run(part, 0, kRows[i]);
        ck(cudaStreamSynchronize(s), "gdn part");
        char what[96];
        std::snprintf(what, sizeof what, "gdn: the state kept at row %lld is a chunk of those rows' end", (long long) kRows[i]);
        check(what, same(part.state, to[i], state_n * 4) && same(part.hist, to[i] + state_n, hist_n * 4));
    }
}

void indexer(cudaStream_t s) {
    const k::QsaShapes sh = k::qsa_real_shapes();
    const int64_t D = sh.idx_dim, P0 = 34, cells = P0 + T + 8, blocks = cells / sh.idx_block + 2;   // P0 inside a block of four
    const float *raw = dev(randn((size_t) (T * D), 1.0f)), *before = dev(randn((size_t) (P0 * D), 1.0f)), *gamma = dev(randn((size_t) D, 1.0f));
    const k::RopeScaling scaling;
    const auto fresh = [&] {
        k::QsaIndexerBuffers b{zeros<float>((size_t) ((sh.idx_block - 1) * D)), zeros<float>((size_t) D), zeros<float>((size_t) (blocks * D)), D,
                               zeros<int32_t>(1)};
        k::native_qsa_indexer_append_batch(before, P0, 0, 0, gamma, 1e-6f, b, sh, cells, scaling, s);
        return b;
    };
    const auto append = [&](const k::QsaIndexerBuffers& b, int64_t at, int64_t n) {
        k::native_qsa_indexer_append_batch(raw + at * D, n, P0 + at, 0, gamma, 1e-6f, b, sh, cells, scaling, s);
    };
    const auto equal = [&](const k::QsaIndexerBuffers& a, const k::QsaIndexerBuffers& b, bool pooled) {
        return same(a.tail, b.tail, (size_t) ((sh.idx_block - 1) * D) * 4) && same(a.dead, b.dead, (size_t) D * 4) &&
               same(a.block_pos, b.block_pos, 4) && (!pooled || same(a.pooled, b.pooled, (size_t) (blocks * D) * 4));
    };
    const k::QsaIndexerBuffers whole = fresh(), cut = fresh();
    append(whole, 0, T);
    bool kept_same = true;
    std::vector<KeptState> states(kRows.size());
    std::vector<KeptRow> rows;
    for (size_t i = 0; i < kRows.size(); ++i) rows.push_back({kRows[i], &states[i]});
    (void) in_pieces(rows, T, [&](int64_t at, int64_t n) { append(cut, at, n); }, [&](const KeptRow& r) {
        const k::QsaIndexerBuffers part = fresh();
        if (r.row > 0) append(part, 0, r.row);
        ck(cudaStreamSynchronize(s), "indexer part");
        kept_same = kept_same && equal(part, cut, false);
        return true;
    });
    ck(cudaStreamSynchronize(s), "indexer");
    check("indexer: the pooled rows, the tail and the dead keys of a chunk that keeps states", equal(whole, cut, true));
    check("indexer: a state kept inside it is a chunk of those rows' end", kept_same);
}

void ple(cudaStream_t s) {
    const int64_t D = k::ple_hc_dim(), H = k::NG_HIST, rows = 40;
    const std::vector<float> h0 = randn((size_t) (H * D), 1.0f);
    const float* normalized = dev(randn((size_t) (rows * D), 1.0f));
    bool ok = true;
    for (const int n : {1, 5, 9, 16, 40}) {
        float *one = dev(h0), *batch = dev(h0);
        for (int t = 0; t < n; ++t) k::ple_history_advance(one, normalized + t * D, s);
        k::native_ple_history(batch, normalized, n, s);
        ck(cudaStreamSynchronize(s), "ple");
        ok = ok && same(one, batch, (size_t) (H * D) * 4);
    }
    check("ple: the history moved past n rows is n tokens' advances", ok);
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    q4::active_shape_index_ref() = q4::kA3bShape;
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    gdn(s);
    indexer(s);
    ple(s);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
