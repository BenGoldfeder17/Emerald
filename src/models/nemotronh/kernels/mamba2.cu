// src/models/nemotronh/kernels/mamba2.cu - Nemotron-H Mamba-2 CUDA kernels: causal depthwise conv1d + SiLU,
// register-resident FP32 SSM scan (bit-exact across decode, batch windows, rollback and prefill), and gated group RMSNorm.
#include "basalt/models/nemotronh/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::nemotronh {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kMaxConv = 8;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotronh ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

template <int T>
__device__ float block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// ---- Causal depthwise conv1d + SiLU -----------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) mamba2_conv_silu_kernel(
    const float* __restrict__ proj, int64_t ld_proj, int64_t xbc_off, const float* __restrict__ w,
    const float* __restrict__ bias, const float* __restrict__ state, int rows, int conv_dim, int K,
    float* __restrict__ out, float* __restrict__ in_copy) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int c = blockIdx.x * kThreads + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= conv_dim || r >= rows) return;
    const float* wc = w + (size_t) c * K;
    float acc = bias ? bias[c] : 0.0f;
    const int km1 = K - 1;
    for (int tap = 0; tap < K; ++tap) {
        const int t = r - km1 + tap;
        const float v = t < 0 ? state[(size_t) (km1 + t) * conv_dim + c]
                              : proj[(size_t) t * ld_proj + xbc_off + c];
        acc = fmaf(v, wc[tap], acc);
    }
    if (in_copy) in_copy[(size_t) r * conv_dim + c] = proj[(size_t) r * ld_proj + xbc_off + c];
    out[(size_t) r * conv_dim + c] = silu(acc);
}

__global__ void __launch_bounds__(kThreads) mamba2_conv_commit_kernel(
    const float* __restrict__ in, int64_t ld_in, int64_t in_stride, float* __restrict__ state,
    int layers, int rows, int conv_dim, int K) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int c = blockIdx.x * kThreads + threadIdx.x;
    const int l = blockIdx.y;
    if (c >= conv_dim || l >= layers) return;
    const int km1 = K - 1;
    float* st = state + (size_t) l * (size_t) km1 * (size_t) conv_dim;
    const float* src = in + (size_t) l * (size_t) in_stride;
    float old[kMaxConv];
    for (int k = 0; k < km1; ++k) old[k] = st[(size_t) k * conv_dim + c];
    for (int k = 0; k < km1; ++k) {
        const int t = rows - km1 + k;
        st[(size_t) k * conv_dim + c] = t < 0 ? old[km1 + t] : src[(size_t) t * ld_in + c];
    }
}

__global__ void __launch_bounds__(kThreads) mamba2_conv_silu_segs_kernel(
    const float* __restrict__ proj, int64_t ld_proj, int64_t xbc_off, const float* __restrict__ w,
    const float* __restrict__ bias, const float* __restrict__ dt_in, int n_heads, int conv_dim, int K,
    const MambaSeg* __restrict__ segs, MambaOff off) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const MambaSeg sg = segs[blockIdx.z];
    const int r = blockIdx.y;
    const int c = blockIdx.x * kThreads + threadIdx.x;
    if (r >= sg.rows || c >= conv_dim) return;
    const float* state = sg.conv_state + off.conv_state;
    const float* wc = w + (size_t) c * K;
    float acc = bias ? bias[c] : 0.0f;
    const int km1 = K - 1;
    for (int tap = 0; tap < K; ++tap) {
        const int t = r - km1 + tap;
        const float v = t < 0 ? state[(size_t) (km1 + t) * conv_dim + c]
                              : proj[(size_t) (sg.row0 + t) * ld_proj + xbc_off + c];
        acc = fmaf(v, wc[tap], acc);
    }
    const float raw = proj[(size_t) (sg.row0 + r) * ld_proj + xbc_off + c];
    sg.rec_in[off.rec_conv + (size_t) r * conv_dim + c] = raw;
    sg.rec_conv[off.rec_conv + (size_t) r * conv_dim + c] = silu(acc);
    if (c < n_heads) {
        sg.rec_dt[off.rec_dt + (size_t) r * n_heads + c] = dt_in[(size_t) (sg.row0 + r) * n_heads + c];
    }
}

// ---- Register-resident FP32 SSM scan ----------------------------------------------------------------------------------
// Each block owns one (head h, p0..p0+3) tile; thread n in [0, DS) holds S[h, p0+0..3, n] in 4 float registers.
// Fixed warp-then-warp-order reduction ensures bit-exact parity for any `rows` (decode, batch window, rollback, prefill).

template <int DS>
__device__ __forceinline__ void mamba2_scan_body(
    const float* __restrict__ xbc, const float* __restrict__ dt_raw, const float* __restrict__ A,
    const float* __restrict__ dt_bias, const float* __restrict__ D, const float* __restrict__ ssm_in,
    float* __restrict__ ssm_out, int rows, int n_heads, int head_dim, int n_groups, float* __restrict__ out) {
    constexpr int kBlockThreads = DS < 32 ? 32 : DS;
    constexpr int kWarps = kBlockThreads / 32;
    __shared__ float part[2][4][4];   // double-buffered warp partials: [step & 1][p_local][warp]

    const int tid = threadIdx.x;
    const int p0 = blockIdx.x * 4;
    const int h = blockIdx.y;
    const int g = h / (n_heads / n_groups);
    const int d_inner = n_heads * head_dim;
    const int gs = n_groups * DS;
    const int conv_dim = d_inner + 2 * gs;
    const bool active = tid < DS;

    const size_t sbase = ((size_t) h * head_dim + p0) * DS;
    float s0 = active ? ssm_in[sbase + 0 * DS + tid] : 0.0f;
    float s1 = active ? ssm_in[sbase + 1 * DS + tid] : 0.0f;
    float s2 = active ? ssm_in[sbase + 2 * DS + tid] : 0.0f;
    float s3 = active ? ssm_in[sbase + 3 * DS + tid] : 0.0f;

    const float ah = A[h];
    const float db = dt_bias[h];
    const float dh = D[h];
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int r = 0; r < rows; ++r) {
        const float dt = softplus(dt_raw[(size_t) r * n_heads + h] + db);
        const float dA = expf(dt * ah);
        const float* row = xbc + (size_t) r * conv_dim;
        const float* xr = row + (size_t) h * head_dim + p0;
        const float x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
        const float b = active ? row[d_inner + (size_t) g * DS + tid] : 0.0f;
        const float c = active ? row[d_inner + gs + (size_t) g * DS + tid] : 0.0f;

        const float dtx0 = dt * x0, dtx1 = dt * x1, dtx2 = dt * x2, dtx3 = dt * x3;
        s0 = fmaf(dtx0, b, s0 * dA);
        s1 = fmaf(dtx1, b, s1 * dA);
        s2 = fmaf(dtx2, b, s2 * dA);
        s3 = fmaf(dtx3, b, s3 * dA);

        if (out) {
            float y0 = active ? s0 * c : 0.0f;
            float y1 = active ? s1 * c : 0.0f;
            float y2 = active ? s2 * c : 0.0f;
            float y3 = active ? s3 * c : 0.0f;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                y0 += __shfl_xor_sync(0xffffffffu, y0, o);
                y1 += __shfl_xor_sync(0xffffffffu, y1, o);
                y2 += __shfl_xor_sync(0xffffffffu, y2, o);
                y3 += __shfl_xor_sync(0xffffffffu, y3, o);
            }
            if constexpr (kWarps == 1) {
                if (tid == 0) {
                    float* o = out + (size_t) r * d_inner + (size_t) h * head_dim + p0;
                    o[0] = y0 + dh * x0;
                    o[1] = y1 + dh * x1;
                    o[2] = y2 + dh * x2;
                    o[3] = y3 + dh * x3;
                }
            } else {
                const int buf = r & 1;
                if (lane == 0) {
                    part[buf][0][warp] = y0;
                    part[buf][1][warp] = y1;
                    part[buf][2][warp] = y2;
                    part[buf][3][warp] = y3;
                }
                __syncthreads();
                if (tid < 4) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) sum += part[buf][tid][w];
                    const float xk = tid == 0 ? x0 : tid == 1 ? x1 : tid == 2 ? x2 : x3;
                    out[(size_t) r * d_inner + (size_t) h * head_dim + p0 + tid] = sum + dh * xk;
                }
            }
        }
    }

    if (active) {
        ssm_out[sbase + 0 * DS + tid] = s0;
        ssm_out[sbase + 1 * DS + tid] = s1;
        ssm_out[sbase + 2 * DS + tid] = s2;
        ssm_out[sbase + 3 * DS + tid] = s3;
    }
}

template <int DS>
__global__ void __launch_bounds__(DS < 32 ? 32 : DS) mamba2_scan_kernel(
    const float* __restrict__ xbc, const float* __restrict__ dt_raw, const float* __restrict__ A,
    const float* __restrict__ dt_bias, const float* __restrict__ D, const float* __restrict__ ssm_in,
    float* __restrict__ ssm_out, int rows, int n_heads, int head_dim, int n_groups, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    mamba2_scan_body<DS>(xbc, dt_raw, A, dt_bias, D, ssm_in, ssm_out, rows, n_heads, head_dim, n_groups, out);
}

template <int DS>
__global__ void __launch_bounds__(DS < 32 ? 32 : DS) mamba2_scan_segs_kernel(
    const float* __restrict__ A, const float* __restrict__ dt_bias, const float* __restrict__ D,
    int n_heads, int head_dim, int n_groups, const MambaSeg* __restrict__ segs, MambaOff off, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const MambaSeg sg = segs[blockIdx.z];
    if (sg.rows <= 0) return;
    const int d_inner = n_heads * head_dim;
    mamba2_scan_body<DS>(sg.rec_conv + off.rec_conv, sg.rec_dt + off.rec_dt, A, dt_bias, D,
                         sg.ssm + off.ssm, sg.ssm_win + off.ssm, sg.rows, n_heads, head_dim, n_groups,
                         out ? out + (size_t) sg.row0 * d_inner : nullptr);
}

// ---- The scan over a prompt chunk's rows ------------------------------------------------------------------------------
// The same sums in the same order as mamba2_scan_body, so the same bits, with less work a row.

// Each (row, head)'s step (dt, exp(dt A)) once, where the scan body works it out in every warp
__global__ void __launch_bounds__(kThreads) mamba2_steps_kernel(
    const float* __restrict__ dt_raw, const float* __restrict__ A, const float* __restrict__ dt_bias, int rows, int n_heads,
    float2* __restrict__ steps) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= rows * n_heads) return;
    const int h = i % n_heads;
    const float dt = softplus(dt_raw[i] + dt_bias[h]);
    steps[i] = make_float2(dt, expf(dt * A[h]));
}

// mamba2_scan_body for d_state 128 over 16 values of p a block.  Its sum of a (row, p) over n is a butterfly over the warp's
// lanes (16, 8, 4, 2, 1 apart), then the four warps in order.  There every lane adds up every p; here the lanes share the p out
// as they go (a lane keeps half of its values at a step and takes the other lane's part of them), which adds the same pairs:
// 16 shuffles for 16 sums instead of 80.  Register k of a lane holds p = k ^ perm, so that what it sends is always the upper
// half.  A row's inputs are asked for while the row before is computed, and four rows share a barrier.  The launch bound of six
// blocks keeps the registers of a block low enough: 2,048 rows in 1.8 ms on the N1X, 2.0 without it, mamba2_scan 5.7.
constexpr int kScanP = 16, kScanRows = 4;

struct ScanRow {
    float2 x[kScanP / 2];
    float b, c;
    float2 step;
};

__global__ void __launch_bounds__(128, 6) mamba2_scan_rows_kernel(
    const float* __restrict__ xbc, const float2* __restrict__ steps, const float* __restrict__ D, const float* ssm_in,
    float* ssm_out, int rows, int n_heads, int head_dim, int n_groups, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    constexpr int DS = 128;
    __shared__ alignas(16) float part[2][kScanRows][kScanP][4];   // [batch & 1][row][p][warp]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.y, p0 = blockIdx.x * kScanP, g = h / (n_heads / n_groups);
    const int d_inner = n_heads * head_dim, gs = n_groups * DS, conv_dim = d_inner + 2 * gs;
    const int perm = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2;
    const bool odd = (lane >> 1) & 1;                  // the last split: which of a pair this lane keeps
    const int my_p = perm + odd, my_row = (lane & 1) + 2 * (warp & 1);
    const bool writes = warp < 2;                      // 64 threads write a batch's 4 x 16 outputs
    const float dh = D[h];
    const float* xh = xbc + (size_t) h * head_dim + p0;
    const float* bh = xbc + d_inner + (size_t) g * DS + tid;
    float* oh = out + (size_t) h * head_dim + p0 + my_p;

    float s[kScanP];
#pragma unroll
    for (int k = 0; k < kScanP; ++k) s[k] = ssm_in[((size_t) h * head_dim + p0 + (k ^ perm)) * DS + tid];

    const auto load = [&](int r) {
        ScanRow in;
        const size_t at = (size_t) r * conv_dim;
        in.step = steps[(size_t) r * n_heads + h];
        in.b = bh[at];
        in.c = bh[at + gs];
#pragma unroll
        for (int m = 0; m < kScanP / 2; ++m) in.x[m] = *reinterpret_cast<const float2*>(xh + at + ((2 * m) ^ perm));
        return in;
    };
    ScanRow next = load(0);
    float my_x = 0.0f;
    int buf = 0;
    for (int r = 0; r < rows; ++r) {
        const ScanRow in = next;
        if (r + 1 < rows) next = load(r + 1);
        const float dt = in.step.x, dA = in.step.y;
        float y[kScanP];
#pragma unroll
        for (int k = 0; k < kScanP; ++k) {
            const float dtx = dt * ((k & 1) ? in.x[k >> 1].y : in.x[k >> 1].x);
            s[k] = fmaf(dtx, in.b, s[k] * dA);
            y[k] = __fmul_rn(s[k], in.c);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = __fadd_rn(y[k], __shfl_xor_sync(0xffffffffu, y[k + 8], 16));
#pragma unroll
        for (int k = 0; k < 4; ++k) y[k] = __fadd_rn(y[k], __shfl_xor_sync(0xffffffffu, y[k + 4], 8));
#pragma unroll
        for (int k = 0; k < 2; ++k) y[k] = __fadd_rn(y[k], __shfl_xor_sync(0xffffffffu, y[k + 2], 4));
        float v = __fadd_rn(odd ? y[1] : y[0], __shfl_xor_sync(0xffffffffu, odd ? y[0] : y[1], 2));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
        const int rb = r % kScanRows;
        if ((lane & 1) == (rb & 1)) part[buf][rb][my_p][warp] = v;
        if (rb == my_row) my_x = odd ? in.x[0].y : in.x[0].x;
        if (rb == kScanRows - 1 || r == rows - 1) {
            __syncthreads();   // the batch's parts are there, and the batch's before are read
            if (writes && my_row <= rb) {
                const float4 q = *reinterpret_cast<const float4*>(part[buf][my_row][my_p]);
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.0f, q.x), q.y), q.z), q.w);
                oh[(size_t) (r - rb + my_row) * d_inner] = sum + dh * my_x;
            }
            buf ^= 1;
        }
    }
#pragma unroll
    for (int k = 0; k < kScanP; ++k) ssm_out[((size_t) h * head_dim + p0 + (k ^ perm)) * DS + tid] = s[k];
}

// ---- Gated Group RMSNorm (norm_before_gate = false) -------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) mamba2_gated_group_rmsnorm_kernel(
    const float* __restrict__ y, const float* __restrict__ gate, int64_t ld_gate, const float* __restrict__ w,
    float eps, int d_inner, int group_size, float* __restrict__ out, uint16_t* __restrict__ act) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int base = g * group_size;
    const float* yr = y + (size_t) r * d_inner + base;
    const float* gr = gate + (size_t) r * ld_gate + base;
    const float* wr = w + base;

    float vals[4];
    float ss = 0.0f;
    if (group_size <= 4 * kThreads) {
        int cnt = 0;
        for (int i = threadIdx.x; i < group_size; i += kThreads) {
            const float u = yr[i] * silu(gr[i]);
            vals[cnt++] = u;
            ss += u * u;
        }
        const float inv = 1.0f / sqrtf(block_sum<kThreads>(ss) / (float) group_size + eps);
        int idx = 0;
        for (int i = threadIdx.x; i < group_size; i += kThreads) {
            const float v = vals[idx++] * inv * wr[i];
            const size_t at = (size_t) r * d_inner + base + i;
            if (out) out[at] = v;
            if (act) act[at] = bk::bf16_from_f32(v);
        }
    } else {
        for (int i = threadIdx.x; i < group_size; i += kThreads) {
            const float u = yr[i] * silu(gr[i]);
            ss += u * u;
        }
        const float inv = 1.0f / sqrtf(block_sum<kThreads>(ss) / (float) group_size + eps);
        for (int i = threadIdx.x; i < group_size; i += kThreads) {
            const float v = yr[i] * silu(gr[i]) * inv * wr[i];
            const size_t at = (size_t) r * d_inner + base + i;
            if (out) out[at] = v;
            if (act) act[at] = bk::bf16_from_f32(v);
        }
    }
}

void check_shape(const MambaShape& s) {
    if (s.n_heads <= 0 || s.head_dim <= 0 || (s.head_dim & 3) != 0 || s.n_groups <= 0 ||
        (s.n_heads % s.n_groups) != 0 || (s.d_state != 16 && s.d_state != 32 && s.d_state != 64 && s.d_state != 128) ||
        s.conv_kernel < 2 || s.conv_kernel > kMaxConv) {
        throw std::invalid_argument("nemotronh mamba2: unsupported shape");
    }
}

}  // namespace

void mamba2_conv_silu(const float* proj, int64_t ld_proj, int64_t xbc_off, const float* w, const float* bias,
                      const float* state, int rows, const MambaShape& s, float* out, float* in_copy, void* stream) {
    if (rows <= 0) return;
    check_shape(s);
    const int cd = s.conv_dim();
    const dim3 grid((unsigned) ((cd + kThreads - 1) / kThreads), (unsigned) rows);
    bk::launch_pdl(mamba2_conv_silu_kernel, grid, dim3(kThreads), 0, (cudaStream_t) stream,
                   proj, ld_proj, xbc_off, w, bias, state, rows, cd, s.conv_kernel, out, in_copy);
    check("mamba2_conv_silu");
}

void mamba2_conv_commit(const float* in, int64_t ld_in, int64_t in_stride, float* state, int layers, int rows,
                        const MambaShape& s, void* stream) {
    if (rows <= 0 || layers <= 0) return;
    check_shape(s);
    const int cd = s.conv_dim();
    const dim3 grid((unsigned) ((cd + kThreads - 1) / kThreads), (unsigned) layers);
    bk::launch_pdl(mamba2_conv_commit_kernel, grid, dim3(kThreads), 0, (cudaStream_t) stream,
                   in, ld_in, in_stride, state, layers, rows, cd, s.conv_kernel);
    check("mamba2_conv_commit");
}

void mamba2_scan(const float* xbc, const float* dt_raw, const float* A, const float* dt_bias, const float* D,
                 const float* ssm_in, float* ssm_out, int rows, const MambaShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    check_shape(s);
    const dim3 grid((unsigned) (s.head_dim / 4), (unsigned) s.n_heads);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.d_state) {
        case 16:  bk::launch_pdl(mamba2_scan_kernel<16>,  grid, dim3(32),  0, st, xbc, dt_raw, A, dt_bias, D, ssm_in, ssm_out, rows, s.n_heads, s.head_dim, s.n_groups, out); break;
        case 32:  bk::launch_pdl(mamba2_scan_kernel<32>,  grid, dim3(32),  0, st, xbc, dt_raw, A, dt_bias, D, ssm_in, ssm_out, rows, s.n_heads, s.head_dim, s.n_groups, out); break;
        case 64:  bk::launch_pdl(mamba2_scan_kernel<64>,  grid, dim3(64),  0, st, xbc, dt_raw, A, dt_bias, D, ssm_in, ssm_out, rows, s.n_heads, s.head_dim, s.n_groups, out); break;
        case 128: bk::launch_pdl(mamba2_scan_kernel<128>, grid, dim3(128), 0, st, xbc, dt_raw, A, dt_bias, D, ssm_in, ssm_out, rows, s.n_heads, s.head_dim, s.n_groups, out); break;
    }
    check("mamba2_scan");
}

void mamba2_scan_rows(const float* xbc, const float* dt_raw, const float* A, const float* dt_bias, const float* D,
                      const float* ssm_in, float* ssm_out, int rows, const MambaShape& s, float* steps, float* out,
                      void* stream) {
    if (s.d_state != 128 || s.head_dim % kScanP != 0)
        return mamba2_scan(xbc, dt_raw, A, dt_bias, D, ssm_in, ssm_out, rows, s, out, stream);
    if (rows <= 0) return;
    check_shape(s);
    const cudaStream_t st = (cudaStream_t) stream;
    float2* const step = reinterpret_cast<float2*>(steps);
    bk::launch_pdl(mamba2_steps_kernel, dim3((unsigned) ((rows * s.n_heads + kThreads - 1) / kThreads)), dim3(kThreads), 0, st,
                   dt_raw, A, dt_bias, rows, s.n_heads, step);
    bk::launch_pdl(mamba2_scan_rows_kernel, dim3((unsigned) (s.head_dim / kScanP), (unsigned) s.n_heads), dim3(128), 0, st,
                   xbc, (const float2*) step, D, ssm_in, ssm_out, rows, s.n_heads, s.head_dim, s.n_groups, out);
    check("mamba2_scan_rows");
}

void mamba2_gated_group_rmsnorm(const float* y, const float* gate, int64_t ld_gate, const float* w, float eps,
                                int rows, const MambaShape& s, float* out, void* act, void* stream) {
    if (rows <= 0) return;
    check_shape(s);
    const dim3 grid((unsigned) s.n_groups, (unsigned) rows);
    bk::launch_pdl(mamba2_gated_group_rmsnorm_kernel, grid, dim3(kThreads), 0, (cudaStream_t) stream,
                   y, gate, ld_gate, w, eps, s.d_inner(), s.group_size(), out, static_cast<uint16_t*>(act));
    check("mamba2_gated_group_rmsnorm");
}

void mamba2_conv_silu_segs(const float* proj, int64_t ld_proj, int64_t xbc_off, const float* w, const float* bias,
                           const float* dt_in, const MambaShape& s, const MambaSeg* segs, int nseg,
                           const MambaOff& off, int max_seg_rows, void* stream) {
    if (nseg <= 0 || max_seg_rows <= 0) return;
    check_shape(s);
    const int cd = s.conv_dim();
    const dim3 grid((unsigned) ((cd + kThreads - 1) / kThreads), (unsigned) max_seg_rows, (unsigned) nseg);
    bk::launch_pdl(mamba2_conv_silu_segs_kernel, grid, dim3(kThreads), 0, (cudaStream_t) stream,
                   proj, ld_proj, xbc_off, w, bias, dt_in, s.n_heads, cd, s.conv_kernel, segs, off);
    check("mamba2_conv_silu_segs");
}

void mamba2_scan_segs(const float* A, const float* dt_bias, const float* D, const MambaShape& s,
                      const MambaSeg* segs, int nseg, const MambaOff& off, float* out, void* stream) {
    if (nseg <= 0) return;
    check_shape(s);
    const dim3 grid((unsigned) (s.head_dim / 4), (unsigned) s.n_heads, (unsigned) nseg);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.d_state) {
        case 16:  bk::launch_pdl(mamba2_scan_segs_kernel<16>,  grid, dim3(32),  0, st, A, dt_bias, D, s.n_heads, s.head_dim, s.n_groups, segs, off, out); break;
        case 32:  bk::launch_pdl(mamba2_scan_segs_kernel<32>,  grid, dim3(32),  0, st, A, dt_bias, D, s.n_heads, s.head_dim, s.n_groups, segs, off, out); break;
        case 64:  bk::launch_pdl(mamba2_scan_segs_kernel<64>,  grid, dim3(64),  0, st, A, dt_bias, D, s.n_heads, s.head_dim, s.n_groups, segs, off, out); break;
        case 128: bk::launch_pdl(mamba2_scan_segs_kernel<128>, grid, dim3(128), 0, st, A, dt_bias, D, s.n_heads, s.head_dim, s.n_groups, segs, off, out); break;
    }
    check("mamba2_scan_segs");
}

}  // namespace basalt::models::nemotronh
