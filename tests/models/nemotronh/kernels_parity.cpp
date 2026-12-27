// tests/models/nemotronh/kernels_parity.cpp - GPU parity suite for Nemotron-H (Cascade-3) kernels against exact FP64
// CPU references: Mamba-2 conv1d+SiLU+commit, FP32 register-resident SSM scan (step-by-step == window == rollback ==
// prefill == batched segments, and the prompt chunks' own kernel), gated group RMSNorm (norm_before_gate=false), NoPE GQA
// attention (FP16/INT8/FP8 KV, decode vs prompt vs FP64 ref), glue kernels, and uncapped gateless relu2 NVFP4 experts at E=2688, Fe=1920 (GPU decode
// vs GPU prefill vs CPU fallback vs FP64 ref).
#include "basalt/models/nemotronh/kernels.hpp"

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::nemotronh;
namespace bk = basalt::kernels;
namespace fp4 = basalt::prefill::fp4;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
    if (!ok) ++g_fail;
}

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(1);
    }
    return p;
}

template <class T>
void h2d(T* dst, const std::vector<T>& src) {
    if (!src.empty()) cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice);
}

template <class T>
std::vector<T> d2h(const T* src, size_t n) {
    std::vector<T> out(n);
    if (n) cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost);
    return out;
}

double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
double softplus_d(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

float rel_l2_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0.0 ? (float) std::sqrt(num / den) : (float) std::sqrt(num);
}

// ---- 1. Mamba-2 conv1d + SiLU + commit + SSM scan + rollback + batch segs ---------------------------------------------
void test_mamba2() {
    MambaShape s;   // Exact Cascade-3 Mamba-2 dimensions!
    s.n_heads = 64; s.head_dim = 64; s.n_groups = 8; s.d_state = 128; s.conv_kernel = 4;
    const int T = 19;
    const int cd = s.conv_dim();
    const int di = s.d_inner();
    const int ld_proj = s.in_cols();

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> proj((size_t) T * ld_proj);
    std::vector<float> dt_raw((size_t) T * s.n_heads);
    std::vector<float> conv_w((size_t) cd * s.conv_kernel);
    std::vector<float> conv_b((size_t) cd);
    std::vector<float> A(s.n_heads), dt_bias(s.n_heads), D(s.n_heads);
    for (float& v : proj) v = nd(rng);
    for (float& v : dt_raw) v = nd(rng) - 1.5f;
    for (float& v : conv_w) v = nd(rng);
    for (float& v : conv_b) v = nd(rng) * 0.2f;
    for (int h = 0; h < s.n_heads; ++h) {
        A[h] = -std::exp(nd(rng) * 0.5f);
        dt_bias[h] = nd(rng) * 0.5f - 1.0f;
        D[h] = 1.0f + nd(rng) * 0.2f;
    }

    // Exact FP64 CPU reference
    std::vector<double> conv_st_ref((size_t) (s.conv_kernel - 1) * cd, 0.0);
    std::vector<double> ssm_ref(s.ssm_floats(), 0.0);
    std::vector<float> conv_ref((size_t) T * cd), y_ref((size_t) T * di);
    const int gs = s.group_state();
    for (int r = 0; r < T; ++r) {
        // conv1d + silu
        for (int c = 0; c < cd; ++c) {
            double acc = conv_b[c];
            for (int tap = 0; tap < s.conv_kernel - 1; ++tap)
                acc += conv_st_ref[(size_t) tap * cd + c] * conv_w[(size_t) c * s.conv_kernel + tap];
            const double cur = proj[(size_t) r * ld_proj + di + c];
            acc += cur * conv_w[(size_t) c * s.conv_kernel + (s.conv_kernel - 1)];
            conv_ref[(size_t) r * cd + c] = (float) silu_d(acc);
            for (int tap = 0; tap < s.conv_kernel - 2; ++tap)
                conv_st_ref[(size_t) tap * cd + c] = conv_st_ref[(size_t) (tap + 1) * cd + c];
            conv_st_ref[(size_t) (s.conv_kernel - 2) * cd + c] = cur;
        }
        // SSM step
        for (int h = 0; h < s.n_heads; ++h) {
            const int g = h / (s.n_heads / s.n_groups);
            const double dt = softplus_d((double) dt_raw[(size_t) r * s.n_heads + h] + (double) dt_bias[h]);
            const double dA = std::exp(dt * (double) A[h]);
            for (int p = 0; p < s.head_dim; ++p) {
                const double x = conv_ref[(size_t) r * cd + (size_t) h * s.head_dim + p];
                double y = (double) D[h] * x;
                for (int n = 0; n < s.d_state; ++n) {
                    const size_t si = ((size_t) h * s.head_dim + p) * s.d_state + n;
                    const double b = conv_ref[(size_t) r * cd + di + (size_t) g * s.d_state + n];
                    const double c = conv_ref[(size_t) r * cd + di + gs + (size_t) g * s.d_state + n];
                    ssm_ref[si] = ssm_ref[si] * dA + dt * x * b;
                    y += ssm_ref[si] * c;
                }
                y_ref[(size_t) r * di + (size_t) h * s.head_dim + p] = (float) y;
            }
        }
    }

    float *d_proj = dalloc<float>(proj.size()), *d_dt = dalloc<float>(dt_raw.size());
    float *d_cw = dalloc<float>(conv_w.size()), *d_cb = dalloc<float>(conv_b.size());
    float *d_A = dalloc<float>(s.n_heads), *d_db = dalloc<float>(s.n_heads), *d_D = dalloc<float>(s.n_heads);
    float *d_cst = dalloc<float>(s.conv_state_floats()), *d_ssm = dalloc<float>(s.ssm_floats());
    float *d_ssm_win = dalloc<float>(s.ssm_floats());
    float *d_conv = dalloc<float>((size_t) T * cd), *d_y = dalloc<float>((size_t) T * di);
    float *d_in_copy = dalloc<float>((size_t) T * cd);
    h2d(d_proj, proj); h2d(d_dt, dt_raw); h2d(d_cw, conv_w); h2d(d_cb, conv_b);
    h2d(d_A, A); h2d(d_db, dt_bias); h2d(d_D, D);

    // (a) Full prefill T=19 in one call
    cudaMemset(d_cst, 0, s.conv_state_floats() * 4);
    cudaMemset(d_ssm, 0, s.ssm_floats() * 4);
    mamba2_conv_silu(d_proj, ld_proj, di, d_cw, d_cb, d_cst, T, s, d_conv, nullptr, nullptr);
    mamba2_conv_commit(d_proj + di, ld_proj, 0, d_cst, 1, T, s, nullptr);
    mamba2_scan(d_conv, d_dt, d_A, d_db, d_D, d_ssm, d_ssm, T, s, d_y, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> y_prefill = d2h(d_y, y_ref.size());
    const std::vector<float> ssm_prefill = d2h(d_ssm, s.ssm_floats());
    const std::vector<float> cst_prefill = d2h(d_cst, s.conv_state_floats());
    const float err_prefill = max_abs_diff(y_prefill, y_ref);
    check(err_prefill < 1e-4f, "mamba2 prefill (T=19, 64x64x128) vs FP64 ref max_abs=" + std::to_string(err_prefill));

    // (b) Step-by-step T=1 decode for all 19 tokens
    cudaMemset(d_cst, 0, s.conv_state_floats() * 4);
    cudaMemset(d_ssm, 0, s.ssm_floats() * 4);
    std::vector<float> y_step(y_ref.size());
    for (int r = 0; r < T; ++r) {
        mamba2_conv_silu(d_proj + (size_t) r * ld_proj, ld_proj, di, d_cw, d_cb, d_cst, 1, s, d_conv, d_in_copy, nullptr);
        mamba2_scan(d_conv, d_dt + (size_t) r * s.n_heads, d_A, d_db, d_D, d_ssm, d_ssm_win, 1, s, d_y, nullptr);
        cudaMemcpy(d_ssm, d_ssm_win, s.ssm_floats() * 4, cudaMemcpyDeviceToDevice);
        mamba2_conv_commit(d_in_copy, cd, 0, d_cst, 1, 1, s, nullptr);
        auto row = d2h(d_y, di);
        std::copy(row.begin(), row.end(), y_step.begin() + (size_t) r * di);
    }
    const std::vector<float> ssm_step = d2h(d_ssm, s.ssm_floats());
    const std::vector<float> cst_step = d2h(d_cst, s.conv_state_floats());
    check(std::memcmp(y_step.data(), y_prefill.data(), y_step.size() * 4) == 0,
          "mamba2 T=1 step-by-step == prefill T=19 BIT-EXACT");
    check(std::memcmp(ssm_step.data(), ssm_prefill.data(), ssm_step.size() * 4) == 0 &&
              std::memcmp(cst_step.data(), cst_prefill.data(), cst_step.size() * 4) == 0,
          "mamba2 final ssm_state & conv_state BIT-EXACT between T=1 and T=19");

    // (c) Window + rollback test: run window of 7 at pos 0, settle only 4, then window of 15 at pos 4!
    cudaMemset(d_cst, 0, s.conv_state_floats() * 4);
    cudaMemset(d_ssm, 0, s.ssm_floats() * 4);
    mamba2_conv_silu(d_proj, ld_proj, di, d_cw, d_cb, d_cst, 7, s, d_conv, d_in_copy, nullptr);
    mamba2_scan(d_conv, d_dt, d_A, d_db, d_D, d_ssm, d_ssm_win, 7, s, d_y, nullptr);
    // Rollback: keep only first 4 rows (re-scan 4 rows from committed d_ssm, commit 4 rows to d_cst)
    mamba2_scan(d_conv, d_dt, d_A, d_db, d_D, d_ssm, d_ssm, 4, s, nullptr, nullptr);
    mamba2_conv_commit(d_in_copy, cd, 0, d_cst, 1, 4, s, nullptr);
    // Run remaining 15 rows from pos 4
    mamba2_conv_silu(d_proj + (size_t) 4 * ld_proj, ld_proj, di, d_cw, d_cb, d_cst, 15, s, d_conv, d_in_copy, nullptr);
    mamba2_scan(d_conv, d_dt + (size_t) 4 * s.n_heads, d_A, d_db, d_D, d_ssm, d_ssm_win, 15, s, d_y + (size_t) 4 * di, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> y_rb = d2h(d_y + (size_t) 4 * di, (size_t) 15 * di);
    check(std::memcmp(y_rb.data(), y_prefill.data() + (size_t) 4 * di, y_rb.size() * 4) == 0,
          "mamba2 window rollback (7 -> keep 4 -> run 15) BIT-EXACT vs prefill");

    // (d) Batched segments: 2 segments (seg0: rows 0..6 from zero state, seg1: rows 7..18 from zero state)
    float *d_cst0 = dalloc<float>(s.conv_state_floats()), *d_cst1 = dalloc<float>(s.conv_state_floats());
    float *d_s0 = dalloc<float>(s.ssm_floats()), *d_sw0 = dalloc<float>(s.ssm_floats());
    float *d_s1 = dalloc<float>(s.ssm_floats()), *d_sw1 = dalloc<float>(s.ssm_floats());
    float *d_ri0 = dalloc<float>((size_t) kRows * cd), *d_rc0 = dalloc<float>((size_t) kRows * cd), *d_rd0 = dalloc<float>((size_t) kRows * s.n_heads);
    float *d_ri1 = dalloc<float>((size_t) kRows * cd), *d_rc1 = dalloc<float>((size_t) kRows * cd), *d_rd1 = dalloc<float>((size_t) kRows * s.n_heads);
    cudaMemset(d_cst0, 0, s.conv_state_floats() * 4); cudaMemset(d_cst1, 0, s.conv_state_floats() * 4);
    cudaMemset(d_s0, 0, s.ssm_floats() * 4); cudaMemset(d_s1, 0, s.ssm_floats() * 4);
    MambaSeg h_segs[2] = {
        {d_cst0, d_ri0, d_rc0, d_rd0, d_s0, d_sw0, 0, 7},
        {d_cst1, d_ri1, d_rc1, d_rd1, d_s1, d_sw1, 7, 12},
    };
    MambaSeg* d_segs = dalloc<MambaSeg>(2);
    cudaMemcpy(d_segs, h_segs, sizeof(h_segs), cudaMemcpyHostToDevice);
    MambaOff off{};
    mamba2_conv_silu_segs(d_proj, ld_proj, di, d_cw, d_cb, d_dt, s, d_segs, 2, off, 12, nullptr);
    mamba2_scan_segs(d_A, d_db, d_D, s, d_segs, 2, off, d_y, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> y_seg0 = d2h(d_y, (size_t) 7 * di);
    check(std::memcmp(y_seg0.data(), y_prefill.data(), y_seg0.size() * 4) == 0,
          "mamba2 batched seg0 BIT-EXACT vs lone prefill");
    // Verify seg1 against lone run starting at row 7 from zero state
    cudaMemset(d_cst, 0, s.conv_state_floats() * 4);
    cudaMemset(d_ssm, 0, s.ssm_floats() * 4);
    mamba2_conv_silu(d_proj + (size_t) 7 * ld_proj, ld_proj, di, d_cw, d_cb, d_cst, 12, s, d_conv, nullptr, nullptr);
    mamba2_scan(d_conv, d_dt + (size_t) 7 * s.n_heads, d_A, d_db, d_D, d_ssm, d_ssm, 12, s, d_in_copy, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> y_seg1 = d2h(d_y + (size_t) 7 * di, (size_t) 12 * di);
    const std::vector<float> y_seg1_lone = d2h(d_in_copy, (size_t) 12 * di);
    check(std::memcmp(y_seg1.data(), y_seg1_lone.data(), y_seg1.size() * 4) == 0,
          "mamba2 batched seg1 BIT-EXACT vs lone run");

    // (e) Gated group RMSNorm (norm_before_gate = false, group_size = 512)
    std::vector<float> norm_w(di);
    for (float& v : norm_w) v = 1.0f + nd(rng) * 0.2f;
    float* d_nw = dalloc<float>(di);
    float* d_gn = dalloc<float>((size_t) T * di);
    uint16_t* d_act = dalloc<uint16_t>((size_t) T * di);
    h2d(d_nw, norm_w);
    h2d(d_y, y_prefill);
    mamba2_gated_group_rmsnorm(d_y, d_proj, ld_proj, d_nw, 1e-5f, T, s, d_gn, d_act, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> gn_got = d2h(d_gn, (size_t) T * di);
    const std::vector<uint16_t> act_got = d2h(d_act, (size_t) T * di);
    std::vector<float> gn_ref((size_t) T * di);
    const int gsz = s.group_size();
    for (int r = 0; r < T; ++r) {
        for (int g = 0; g < s.n_groups; ++g) {
            std::vector<double> u(gsz);
            double ss = 0.0;
            for (int i = 0; i < gsz; ++i) {
                const int idx = g * gsz + i;
                u[i] = (double) y_prefill[(size_t) r * di + idx] * silu_d((double) proj[(size_t) r * ld_proj + idx]);
                ss += u[i] * u[i];
            }
            const double inv = 1.0 / std::sqrt(ss / gsz + 1e-5);
            for (int i = 0; i < gsz; ++i) {
                const int idx = g * gsz + i;
                gn_ref[(size_t) r * di + idx] = (float) (u[i] * inv * (double) norm_w[idx]);
            }
        }
    }
    const float gn_err = max_abs_diff(gn_got, gn_ref);
    check(gn_err < 1e-5f, "mamba2 gated group RMSNorm (norm_before_gate=false, gs=512) max_abs=" + std::to_string(gn_err));
    bool act_ok = true;
    for (size_t i = 0; i < gn_got.size(); ++i) {
        const uint16_t want = __bfloat16_as_ushort(__float2bfloat16_rn(gn_got[i]));
        if (act_got[i] != want) { act_ok = false; break; }
    }
    check(act_ok, "mamba2 gated group RMSNorm BF16 act matches bf16(out) bit-for-bit");

    for (void* p : {(void*) d_proj, (void*) d_dt, (void*) d_cw, (void*) d_cb, (void*) d_A, (void*) d_db, (void*) d_D,
                    (void*) d_cst, (void*) d_ssm, (void*) d_ssm_win, (void*) d_conv, (void*) d_y, (void*) d_in_copy,
                    (void*) d_cst0, (void*) d_cst1, (void*) d_s0, (void*) d_sw0, (void*) d_s1, (void*) d_sw1,
                    (void*) d_ri0, (void*) d_rc0, (void*) d_rd0, (void*) d_ri1, (void*) d_rc1, (void*) d_rd1,
                    (void*) d_segs, (void*) d_nw, (void*) d_gn, (void*) d_act})
        cudaFree(p);
}

// The prompt path's scan against the one every other path uses: chunk after chunk in place, as a prompt is read, against one
// pass over all rows. Outputs, the state left and the rows behind a chunk, bit for bit, from a state that is not zero.
void scan_rows_against_scan(const MambaShape& s, const std::vector<int>& chunks, bool pdl, const std::string& what) {
    constexpr int guard = 5;   // rows behind a chunk that must stay as they are
    int total = 0, most = 0;
    for (const int c : chunks) total += c, most = std::max(most, c);
    const size_t cd = (size_t) s.conv_dim(), di = (size_t) s.d_inner(), nh = (size_t) s.n_heads, ss = s.ssm_floats();
    std::mt19937 rng(47);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const auto random = [&](size_t n, float mean, float dev) {
        std::vector<float> v(n);
        for (float& x : v) x = mean + dev * nd(rng);
        return v;
    };
    std::vector<float> xbc = random((size_t) total * cd, 0.0f, 1.5f), dt = random((size_t) total * nh, -2.0f, 3.0f), a(nh);
    for (float& v : a) v = -std::exp(nd(rng));
    for (int r = 0; r < total; ++r) {
        if (r % 13 == 5) std::fill_n(xbc.begin() + (std::ptrdiff_t) ((size_t) r * cd), cd, r & 1 ? 0.0f : -0.0f);
        if (r % 29 == 3) dt[(size_t) r * nh + (size_t) r % nh] = 40.0f;   // softplus's straight part
    }
    float *d_x = dalloc<float>(xbc.size()), *d_dt = dalloc<float>(dt.size()), *d_a = dalloc<float>(nh), *d_db = dalloc<float>(nh),
          *d_d = dalloc<float>(nh), *d_s0 = dalloc<float>(ss), *d_sa = dalloc<float>(ss), *d_sb = dalloc<float>(ss),
          *d_ya = dalloc<float>((size_t) total * di), *d_yb = dalloc<float>((size_t) (total + guard) * di),
          *d_steps = dalloc<float>((size_t) (most + 1) * nh * 2);
    h2d(d_x, xbc); h2d(d_dt, dt); h2d(d_a, a); h2d(d_db, random(nh, -1.0f, 0.5f)); h2d(d_d, random(nh, 1.0f, 0.3f));
    h2d(d_s0, random(ss, 0.0f, 2.0f));

    mamba2_scan(d_x, d_dt, d_a, d_db, d_d, d_s0, d_sa, total, s, d_ya, nullptr);
    cudaMemcpy(d_sb, d_s0, ss * 4, cudaMemcpyDeviceToDevice);
    cudaMemset(d_yb, 0x7b, (size_t) (total + guard) * di * 4);
    cudaMemset(d_steps, 0x7b, (size_t) (most + 1) * nh * 8);
    cudaDeviceSynchronize();
    const std::vector<uint32_t> want = d2h((const uint32_t*) d_ya, (size_t) total * di);
    std::string bad;
    size_t at = 0;
    for (const int rows : chunks) {
        {
            bk::PdlScope scope(pdl, true);
            mamba2_scan_rows(d_x + at * cd, d_dt + at * nh, d_a, d_db, d_d, d_sb, d_sb, rows, s, d_steps, d_yb + at * di, nullptr);
        }
        cudaDeviceSynchronize();
        const std::vector<uint32_t> got = d2h((const uint32_t*) (d_yb + at * di), (size_t) (rows + guard) * di);
        size_t rows_off = 0, spilt = 0;
        for (size_t r = 0; r < (size_t) rows; ++r) rows_off += std::memcmp(&got[r * di], &want[(at + r) * di], di * 4) != 0;
        for (size_t i = (size_t) rows * di; i < got.size(); ++i) spilt += got[i] != 0x7b7b7b7bu;
        if (rows_off + spilt)
            bad += " [" + std::to_string(rows) + " rows at " + std::to_string(at) + ": " + std::to_string(rows_off) + " differ, " +
                   std::to_string(spilt) + " written behind them]";
        at += (size_t) rows;
    }
    const std::vector<uint32_t> tail = d2h((const uint32_t*) d_steps + (size_t) most * nh * 2, nh * 2);
    if (std::any_of(tail.begin(), tail.end(), [](uint32_t v) { return v != 0x7b7b7b7bu; })) bad += " [steps written past the chunk]";
    const std::vector<float> sa = d2h(d_sa, ss), sb = d2h(d_sb, ss), ya = d2h(d_ya, (size_t) total * di);
    if (std::memcmp(sa.data(), sb.data(), ss * 4) != 0) bad += " [the state left differs]";
    const auto finite = [](const std::vector<float>& v) { return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }); };
    if (!finite(sa) || !finite(ya)) bad += " [the reference is not finite]";
    check(bad.empty(), "mamba2_scan_rows " + what + ", " + std::to_string(chunks.size()) + " chunks over " + std::to_string(total) +
                           " rows BIT-EXACT vs one mamba2_scan" + bad);
    for (float* p : {d_x, d_dt, d_a, d_db, d_d, d_s0, d_sa, d_sb, d_ya, d_yb, d_steps}) cudaFree(p);
}

void test_mamba2_rows() {
    const std::vector<int> chunks = {1, 7, 8, 9, 2048, 15, 16, 17, 2, 255, 256, 257, 3, 2047, 4, 5, 31, 33, 98};
    const MambaShape cascade;
    scan_rows_against_scan(cascade, chunks, false, "64x64x128");
    scan_rows_against_scan(cascade, {chunks.rbegin(), chunks.rend()}, true, "64x64x128 backwards, early launches");
    MambaShape s;
    s.n_heads = 6; s.head_dim = 48; s.n_groups = 2;
    scan_rows_against_scan(s, {2, 21, 8}, false, "6x48x128");
    s.head_dim = 24;   // not in blocks of 16: the plain scan's
    scan_rows_against_scan(s, {3, 9}, false, "6x24x128");
    s.head_dim = 64; s.d_state = 64;
    scan_rows_against_scan(s, {3, 9}, false, "6x64x64");
}

// ---- 2. NoPE GQA Attention (FP16 / INT8 / FP8 KV, decode vs prompt vs FP64 ref) ---------------------------------------
void test_attention() {
    AttnShape sh{32, 2, 128};   // Exact Cascade-3 attention shape!
    const int T = 140;
    const int qd = sh.n_head * sh.hd, kd = sh.n_kv * sh.hd;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.5f);   // unnormed realistic scale
    std::vector<float> Q((size_t) T * qd), K((size_t) T * kd), V((size_t) T * kd);
    for (float& v : Q) v = nd(rng);
    for (float& v : K) v = nd(rng);
    for (float& v : V) v = nd(rng);

    // Exact FP64 causal NoPE GQA reference
    std::vector<float> ref((size_t) T * qd);
    const double scale = 1.0 / std::sqrt((double) sh.hd);
    const int G = sh.n_head / sh.n_kv;
    for (int r = 0; r < T; ++r) {
        for (int h = 0; h < sh.n_head; ++h) {
            const int kv_h = h / G;
            std::vector<double> scores(r + 1);
            double mx = -1e300;
            for (int j = 0; j <= r; ++j) {
                double dot = 0.0;
                for (int d = 0; d < sh.hd; ++d)
                    dot += (double) Q[(size_t) r * qd + h * sh.hd + d] * (double) K[(size_t) j * kd + kv_h * sh.hd + d];
                scores[j] = dot * scale;
                mx = std::max(mx, scores[j]);
            }
            double sum = 0.0;
            for (int j = 0; j <= r; ++j) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
            for (int d = 0; d < sh.hd; ++d) {
                double acc = 0.0;
                for (int j = 0; j <= r; ++j) acc += (scores[j] / sum) * (double) V[(size_t) j * kd + kv_h * sh.hd + d];
                ref[(size_t) r * qd + h * sh.hd + d] = (float) acc;
            }
        }
    }

    float *d_q = dalloc<float>(Q.size()), *d_k = dalloc<float>(K.size()), *d_v = dalloc<float>(V.size());
    float *d_out = dalloc<float>(Q.size()), *d_scr = dalloc<float>(attn_scratch_floats(kRows, sh.n_head, sh.hd));
    int32_t* d_pos = dalloc<int32_t>(T);
    std::vector<int32_t> h_pos(T);
    for (int i = 0; i < T; ++i) h_pos[i] = i;
    h2d(d_q, Q); h2d(d_k, K); h2d(d_v, V); h2d(d_pos, h_pos);

    const struct { KvType t; const char* name; float tol; } cases[] = {
        {KvType::F16,  "fp16", 3e-3f},
        {KvType::Int8, "int8", 2.5e-2f},
        {KvType::F8,   "fp8",  8e-2f},
    };
    for (const auto& tc : cases) {
        const size_t cell = (size_t) sh.n_kv * (size_t) kv_head_bytes(tc.t, sh.hd);
        void *dk = dalloc<uint8_t>((size_t) T * cell), *dv = dalloc<uint8_t>((size_t) T * cell);
        SegKv seg{dk, dv, T, 0, 0};

        KvWrite kw;
        kw.k = d_k; kw.v = d_v; kw.ldk = kd; kw.ldv = kd; kw.pos = d_pos;
        kw.sh = sh; kw.kv_type = tc.t; kw.kv.c[0] = seg;
        attn_store_kv(kw, T, nullptr);

        // Prompt attention over [0..T-1]
        AttnPrompt ap{d_q, 0, sh, tc.t, seg, d_out};
        attn_prompt(ap, T, nullptr);
        cudaDeviceSynchronize();
        const std::vector<float> got_p = d2h(d_out, ref.size());
        const float rel_p = rel_l2_diff(got_p, ref);
        check(rel_p < tc.tol, std::string("attn_prompt (") + tc.name + ", T=140, 32x2x128) rel_l2=" + std::to_string(rel_p));

        // Decode attention over last 12 rows (positions 128..139)
        AttnDecode ad;
        ad.q = d_q + (size_t) 128 * qd; ad.ldq = qd; ad.pos = d_pos + 128;
        ad.sh = sh; ad.kv_type = tc.t; ad.kv.c[0] = seg; ad.max_keys = 256;
        ad.scratch = d_scr; ad.out = d_out;
        attn_decode(ad, 12, nullptr);
        cudaDeviceSynchronize();
        const std::vector<float> got_d = d2h(d_out, (size_t) 12 * qd);
        const std::vector<float> ref_d(ref.begin() + (size_t) 128 * qd, ref.end());
        const float rel_d = rel_l2_diff(got_d, ref_d);
        check(rel_d < tc.tol, std::string("attn_decode (") + tc.name + ", rows 128..139) rel_l2=" + std::to_string(rel_d));

        cudaFree(dk);
        cudaFree(dv);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_scr); cudaFree(d_pos);
}

// ---- 3. Uncapped gateless relu2 NVFP4 experts at real Cascade-3 shape (E=2688, Fe=1920) -------------------------------
double decode_e2m1(uint8_t nib) {
    static constexpr double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

double decode_ue4m3(uint8_t b) {
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    if (e == 0) return std::ldexp((double) m, -9);
    if (e == 15 && m == 7) return 0.0;
    return std::ldexp(1.0 + (double) m / 8.0, e - 7);
}

// Builds a synthetic NVFP4 matrix ([rows][cols], 36B per 64 values) and returns its exact FP64 dequantized values (before tensor scale).
std::vector<uint8_t> make_nvfp4_mat(int rows, int cols, std::mt19937& rng, std::vector<double>& deq_out) {
    const int nb = cols / 64;
    const size_t row_b = (size_t) nb * 36;
    std::vector<uint8_t> buf((size_t) rows * row_b, 0);
    deq_out.assign((size_t) rows * cols, 0.0);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> sc_dist(0x28, 0x48);   // clean positive normal UE4M3 scales (~0.25 .. 4.0)
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = buf.data() + (size_t) r * row_b + (size_t) b * 36;
            for (int sb = 0; sb < 4; ++sb) {
                const uint8_t sbyte = (uint8_t) sc_dist(rng);
                blk[sb] = sbyte;
                const double sc = decode_ue4m3(sbyte);
                uint8_t* qs = blk + 4 + sb * 8;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = (uint8_t) nib_dist(rng);
                    const uint8_t hi = (uint8_t) nib_dist(rng);
                    qs[j] = (uint8_t) ((hi << 4) | lo);
                    deq_out[(size_t) r * cols + b * 64 + sb * 16 + j] = decode_e2m1(lo) * sc;
                    deq_out[(size_t) r * cols + b * 64 + sb * 16 + j + 8] = decode_e2m1(hi) * sc;
                }
            }
        }
    }
    return buf;
}

void test_nvfp4_relu2_experts() {
    const int E = 2688, Fe = 1920, T = 4;   // Exact Cascade-3 dimensions!
    bk::NativeExpertLayout L = bk::native_expert_layout(40, 40, E, Fe);
    bk::native_expert_gateless(L, std::numeric_limits<float>::infinity());
    check(bk::native_expert_supported(40, 40, E, Fe), "native_expert_supported accepts NVFP4 at E=2688, Fe=1920");

    std::mt19937 rng(2026);
    std::vector<double> Wup, Wdn;
    std::vector<uint8_t> up_b = make_nvfp4_mat(Fe, E, rng, Wup);
    std::vector<uint8_t> dn_b = make_nvfp4_mat(E, Fe, rng, Wdn);
    const float s_up = 0.015f, s_down = 0.025f;

    std::vector<uint8_t> blob(L.bytes, 0);
    std::memcpy(blob.data(), up_b.data(), up_b.size());
    std::memcpy(blob.data() + L.down_off, dn_b.data(), dn_b.size());
    const float tail[4] = {s_up, s_up, s_down, 0.0f};
    std::memcpy(blob.data() + L.bytes - 16, tail, 16);

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> X((size_t) T * E);
    for (float& v : X) v = nd(rng);

    // Exact FP64 reference: down(relu(up(x))^2)
    std::vector<float> ref((size_t) T * E);
    for (int t = 0; t < T; ++t) {
        std::vector<double> h(Fe);
        for (int f = 0; f < Fe; ++f) {
            double s = 0.0;
            for (int c = 0; c < E; ++c) s += Wup[(size_t) f * E + c] * (double) X[(size_t) t * E + c];
            const double u = std::max(s * (double) s_up, 0.0);
            h[f] = u * u;
        }
        for (int c = 0; c < E; ++c) {
            double s = 0.0;
            for (int f = 0; f < Fe; ++f) s += Wdn[(size_t) c * Fe + f] * h[f];
            ref[(size_t) t * E + c] = (float) (s * (double) s_down);
        }
    }

    // (a) GPU decode: native_expert_grouped
    uint8_t* d_blob = dalloc<uint8_t>(L.bytes);
    h2d(d_blob, blob);
    float* d_x = dalloc<float>(X.size());
    h2d(d_x, X);
    void* d_xq = dalloc<uint8_t>((size_t) T * (size_t) (E / 32) * 36);
    std::vector<float> ones(E, 1.0f);
    float* d_ones = dalloc<float>(E);
    h2d(d_ones, ones);
    bk::quantize_q8_1_rows(d_x, T, E, d_xq, nullptr);

    unsigned long long h_ptr[1] = {(unsigned long long) d_blob};
    int32_t h_start[2] = {0, T}, h_ng[1] = {1}, h_dst[T], h_tok[T];
    for (int t = 0; t < T; ++t) { h_dst[t] = t; h_tok[t] = t; }
    auto* d_ptr = dalloc<unsigned long long>(1);
    auto* d_start = dalloc<int32_t>(2);
    auto* d_ng = dalloc<int32_t>(1);
    auto* d_dst = dalloc<int32_t>(T);
    auto* d_tok = dalloc<int32_t>(T);
    cudaMemcpy(d_ptr, h_ptr, sizeof(h_ptr), cudaMemcpyHostToDevice);
    cudaMemcpy(d_start, h_start, sizeof(h_start), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ng, h_ng, sizeof(h_ng), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dst, h_dst, sizeof(h_dst), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, h_tok, sizeof(h_tok), cudaMemcpyHostToDevice);
    void* d_scr = dalloc<uint8_t>(bk::native_expert_scratch_bytes(L, T));
    float* d_out = dalloc<float>((size_t) T * E);
    bk::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 1, T, d_xq, d_scr, d_out, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> got_dec = d2h(d_out, ref.size());
    const float rel_dec = rel_l2_diff(got_dec, ref);
    check(rel_dec < 2e-2f, "NVFP4 uncapped relu2 GPU decode (E=2688, Fe=1920) vs FP64 ref rel_l2=" + std::to_string(rel_dec));

    // (b) GPU prefill: prefill::fp4 (relu2 = true, two = true)
    int32_t* d_tile_off = dalloc<int32_t>(2);
    int32_t* d_blk_off = dalloc<int32_t>(2);
    void* d_a4x = dalloc<uint8_t>(fp4::token_bytes(T, 2 * E));
    float* d_gsx = dalloc<float>(T);
    void* d_a4h = dalloc<uint8_t>(fp4::a4_bytes(T, 2 * Fe, 1));
    float* d_gsh = dalloc<float>(fp4::scale_count(T, 1));
    float* d_h = dalloc<float>((size_t) T * Fe);
    fp4::plan_blocks(d_start, 1, d_tile_off, d_blk_off, nullptr);
    fp4::quantize_tokens(d_x, T, E, E, d_a4x, d_gsx, nullptr, true);
    fp4::Product up;
    up.blobs = d_ptr; up.blk_off = d_blk_off; up.blocks = fp4::max_blocks(T, 1); up.n = 1;
    up.w_rows = Fe; up.w_cols = E; up.a4 = d_a4x; up.gs = d_gsx; up.bounds = d_start;
    up.ids = d_tok; up.tokens = T; up.relu2 = true; up.tail_off = L.bytes - 16;
    up.dst = d_h; up.ld_dst = Fe; up.two = true;
    fp4::run(up, nullptr);
    fp4::quantize(d_h, nullptr, d_start, d_tile_off, 1, d_a4h, d_gsh, Fe, Fe, T, nullptr, true);
    fp4::Product dn = up;
    dn.relu2 = false; dn.ids = nullptr; dn.w_off = L.down_off; dn.w_rows = E; dn.w_cols = Fe;
    dn.a4 = d_a4h; dn.gs = d_gsh; dn.tile_off = d_tile_off; dn.dst = d_out; dn.dst_ids = d_dst; dn.ld_dst = E;
    fp4::run(dn, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> got_pre = d2h(d_out, ref.size());
    const float rel_pre = rel_l2_diff(got_pre, ref);
    check(rel_pre < 2.5e-2f, "NVFP4 uncapped relu2 GPU prefill::fp4 (E=2688, Fe=1920) vs FP64 ref rel_l2=" + std::to_string(rel_pre));

    // (c) CPU fallback: native_gu_rows + native_down_rows
    bk::cpu::NativeFmt cf;
    std::string err;
    check(bk::cpu::native_fmt(40, 40, E, Fe, cf, err), "cpu native_fmt ok: " + err);
    bk::cpu::native_fmt_gateless(cf, std::numeric_limits<float>::infinity());
    check(cf.bytes == L.bytes, "cpu NativeFmt::bytes == GPU NativeExpertLayout::bytes");
    std::vector<uint8_t> act_buf((size_t) T * bk::cpu::kNativeActBytes, 0);
    std::vector<uint8_t> hq_buf((size_t) T * bk::cpu::kNativeHBytes, 0);
    std::vector<float> ff_buf((size_t) T * Fe, 0.0f);
    std::vector<float> cpu_out((size_t) T * E, 0.0f);
    const void* act_ptrs[T];
    const void* hq_ptrs[T];
    float* ff_ptrs[T];
    float* out_ptrs[T];
    for (int t = 0; t < T; ++t) {
        bk::cpu::native_quant_act(cf, X.data() + (size_t) t * E, act_buf.data() + (size_t) t * bk::cpu::kNativeActBytes);
        act_ptrs[t] = act_buf.data() + (size_t) t * bk::cpu::kNativeActBytes;
        ff_ptrs[t] = ff_buf.data() + (size_t) t * Fe;
        out_ptrs[t] = cpu_out.data() + (size_t) t * E;
    }
    bk::cpu::native_gu_rows(cf, blob.data(), act_ptrs, T, ff_ptrs, 0, Fe);
    for (int t = 0; t < T; ++t) {
        bk::cpu::native_quant_h(cf, ff_ptrs[t], hq_buf.data() + (size_t) t * bk::cpu::kNativeHBytes);
        hq_ptrs[t] = hq_buf.data() + (size_t) t * bk::cpu::kNativeHBytes;
    }
    bk::cpu::native_down_rows(cf, blob.data(), hq_ptrs, T, out_ptrs, 0, E);
    const float rel_cpu = rel_l2_diff(cpu_out, ref);
    const float rel_gpu_cpu = rel_l2_diff(got_dec, cpu_out);
    check(rel_cpu < 2e-2f && rel_gpu_cpu < 5e-3f,
          "NVFP4 uncapped relu2 CPU fallback vs FP64=" + std::to_string(rel_cpu) + " vs GPU=" + std::to_string(rel_gpu_cpu));

    for (void* p : {(void*) d_blob, (void*) d_x, (void*) d_xq, (void*) d_ones, (void*) d_ptr, (void*) d_start,
                    (void*) d_ng, (void*) d_dst, (void*) d_tok, (void*) d_scr, (void*) d_out, (void*) d_tile_off,
                    (void*) d_blk_off, (void*) d_a4x, (void*) d_gsx, (void*) d_a4h, (void*) d_gsh, (void*) d_h})
        cudaFree(p);
}

// ---- 4. Glue kernels --------------------------------------------------------------------------------------------------
void test_glue() {
    const int T = 5, E = 2688, k = 6;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> x((size_t) T * E), w(E), sh((size_t) T * E), ex((size_t) T * k * E), wt((size_t) T * k);
    for (float& v : x) v = nd(rng);
    for (float& v : w) v = 1.0f + nd(rng) * 0.1f;
    for (float& v : sh) v = nd(rng);
    for (float& v : ex) v = nd(rng);
    for (float& v : wt) v = std::fabs(nd(rng));

    float *d_x = dalloc<float>(x.size()), *d_w = dalloc<float>(E), *d_xn = dalloc<float>(x.size());
    uint16_t* d_act = dalloc<uint16_t>(x.size());
    void* d_xq = dalloc<uint8_t>((size_t) T * (size_t) (E / 32) * 36);
    h2d(d_x, x); h2d(d_w, w);
    moe_norm_pack(d_x, d_w, 1e-5f, T, E, d_xn, d_act, d_xq, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> xn_got = d2h(d_xn, x.size());
    std::vector<float> xn_ref(x.size());
    for (int r = 0; r < T; ++r) {
        double ss = 0.0;
        for (int c = 0; c < E; ++c) ss += (double) x[(size_t) r * E + c] * x[(size_t) r * E + c];
        const double inv = 1.0 / std::sqrt(ss / E + 1e-5);
        for (int c = 0; c < E; ++c) xn_ref[(size_t) r * E + c] = (float) (x[(size_t) r * E + c] * inv * w[c]);
    }
    check(max_abs_diff(xn_got, xn_ref) < 1e-5f, "moe_norm_pack RMSNorm matches FP64 ref");

    float *d_sh = dalloc<float>(sh.size()), *d_ex = dalloc<float>(ex.size()), *d_wt = dalloc<float>(wt.size());
    h2d(d_sh, sh); h2d(d_ex, ex); h2d(d_wt, wt);
    moe_combine_add(d_x, d_sh, d_ex, d_wt, T, k, E, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> comb_got = d2h(d_x, x.size());
    std::vector<float> comb_ref = x;
    for (int r = 0; r < T; ++r)
        for (int c = 0; c < E; ++c) {
            double s = sh[(size_t) r * E + c];
            for (int j = 0; j < k; ++j) s += (double) wt[(size_t) r * k + j] * ex[((size_t) r * k + j) * E + c];
            comb_ref[(size_t) r * E + c] = (float) ((double) comb_ref[(size_t) r * E + c] + s);
        }
    check(max_abs_diff(comb_got, comb_ref) < 1e-5f, "moe_combine_add matches FP64 ref");

    for (void* p : {(void*) d_x, (void*) d_w, (void*) d_xn, (void*) d_act, (void*) d_xq, (void*) d_sh, (void*) d_ex, (void*) d_wt})
        cudaFree(p);
}

// The drafter's hand-off: rows kept by position (a lone window's, a batch window's segments), read back side by side across
// the store's end, and a commit's positions.
void test_draft_rows() {
    constexpr int T = 11, W = 640, slots = 16, taps = 3;
    const int64_t ld = (int64_t) taps * W + 128;   // zeros behind the last layer's
    std::mt19937 rng(17);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> x((size_t) T * W);
    for (float& v : x) v = g(rng);
    std::vector<int32_t> pos(T);
    for (int i = 0; i < T; ++i) pos[(size_t) i] = 1000 + i;   // rows 8 .. 15, then 0 .. 2 of the store
    float* d_x = dalloc<float>(x.size());
    int32_t *d_pos = dalloc<int32_t>(T), *d_p3 = dalloc<int32_t>(3 * 300);
    uint16_t *a = dalloc<uint16_t>((size_t) slots * ld), *b = dalloc<uint16_t>((size_t) slots * ld), *out = dalloc<uint16_t>((size_t) T * ld);
    MambaSeg* d_seg = dalloc<MambaSeg>(3);
    h2d(d_x, x); h2d(d_pos, pos);
    cudaMemset(a, 0xff, (size_t) slots * ld * 2); cudaMemset(b, 0, (size_t) slots * ld * 2);
    const auto want = [&](int row, int c) {
        const __nv_bfloat16 h = __float2bfloat16(x[(size_t) row * W + c]);
        uint16_t v;
        std::memcpy(&v, &h, 2);
        return v;
    };
    for (int j = 0; j < taps; ++j) tap_rows(d_x, T, W, d_pos, a, ld, (int64_t) j * W, slots, nullptr, 0, nullptr);
    tap_gather(a, ld, slots, d_pos, T, out, nullptr);
    cudaDeviceSynchronize();
    std::vector<uint16_t> got = d2h(out, (size_t) T * ld);
    int bad = 0;
    for (int r = 0; r < T; ++r)
        for (int c = 0; c < (int) ld; ++c) bad += got[(size_t) r * ld + c] != (c < taps * W ? want(r, c % W) : (uint16_t) 0);
    check(bad == 0, "tap_rows and tap_gather keep and return every row BIT-EXACT across the store's end");
    cudaMemset(out, 0xff, (size_t) T * ld * 2);
    pack_padded(d_x, T, W, W + 128, out, nullptr);
    cudaDeviceSynchronize();
    got = d2h(out, (size_t) T * (W + 128));
    bad = 0;
    for (int r = 0; r < T; ++r)
        for (int c = 0; c < W + 128; ++c) bad += got[(size_t) r * (W + 128) + c] != (c < W ? want(r, c) : (uint16_t) 0);
    check(bad == 0, "pack_padded packs each row and zeros the columns past it");

    // the convolution's rows for a padded product: the shared kernel's, packed
    {
        const int group = 16;
        std::vector<float> dyn((size_t) T * 4 * (W / group)), base(2 * W);
        for (float& v : dyn) v = 0.1f * g(rng);
        for (float& v : base) v = g(rng);
        float *d_dyn = dalloc<float>(dyn.size()), *d_base = dalloc<float>(base.size()), *d_y = dalloc<float>((size_t) T * W);
        uint16_t* ref = dalloc<uint16_t>((size_t) T * (W + 128));
        h2d(d_dyn, dyn); h2d(d_base, base);
        bk::dyn_conv2(d_x, d_dyn, 4 * (W / group), d_base, d_y, T, W, group, nullptr);
        pack_padded(d_y, T, W, W + 128, ref, nullptr);
        dyn_conv2_padded(d_x, d_dyn, 4 * (W / group), d_base, out, T, W, W + 128, group, nullptr);
        cudaDeviceSynchronize();
        check(d2h(out, (size_t) T * (W + 128)) == d2h(ref, (size_t) T * (W + 128)), "dyn_conv2_padded is dyn_conv2, packed, BIT-EXACT");
        for (void* p : {(void*) d_dyn, (void*) d_base, (void*) d_y, (void*) ref}) cudaFree(p);
    }

    // rows 0 .. 3 session a's, 4 .. 6 one's without a drafter, 7 .. 10 session b's
    std::vector<MambaSeg> seg(3);
    seg[0].row0 = 0, seg[0].rows = 4, seg[0].taps = a;
    seg[1].row0 = 4, seg[1].rows = 3;
    seg[2].row0 = 7, seg[2].rows = 4, seg[2].taps = b;
    h2d(d_seg, seg);
    cudaMemset(a, 0, (size_t) slots * ld * 2);
    tap_rows(d_x, T, W, d_pos, nullptr, ld, W, slots, d_seg, 3, nullptr);
    cudaDeviceSynchronize();
    const std::vector<uint16_t> ga = d2h(a, (size_t) slots * ld), gb = d2h(b, (size_t) slots * ld);
    bad = 0;
    for (int s = 0; s < slots; ++s)
        for (int c = 0; c < (int) ld; ++c) {
            uint16_t wa = 0, wb = 0;
            for (int r = 0; r < T; ++r)
                if (pos[(size_t) r] % slots == s && c / W == 1) {
                    if (r < 4) wa = want(r, c % W);
                    if (r >= 7) wb = want(r, c % W);
                }
            bad += (ga[(size_t) s * ld + c] != wa) + (gb[(size_t) s * ld + c] != wb);
        }
    check(bad == 0, "a batch window's rows go to their own sessions' stores, and nowhere without a drafter");

    position_rows(70000, 300, d_p3, nullptr);
    cudaDeviceSynchronize();
    const std::vector<int32_t> p3 = d2h(d_p3, 900);
    bad = 0;
    for (int i = 0; i < 900; ++i) bad += p3[(size_t) i] != 70000 + i / 3;
    check(bad == 0, "position_rows writes each row's position three times");
    for (void* p : {(void*) d_x, (void*) d_pos, (void*) d_p3, (void*) a, (void*) b, (void*) out, (void*) d_seg}) cudaFree(p);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    test_mamba2();
    test_mamba2_rows();
    test_attention();
    test_nvfp4_relu2_experts();
    test_glue();
    test_draft_rows();
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
