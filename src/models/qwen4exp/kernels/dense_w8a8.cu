// src/models/qwen4exp/kernels/dense_w8a8.cu - the W8A8 head of a verify window (see dense_tc.hpp).
//
// The window's head input is quantized once, from the float rows, to one int8 scale per token: the dot of a head row
// with a token is one int32 sum over the whole K on the tensor cores and the row's fp32 scale and the token's scale
// meet once, in the epilogue.  The design follows NInfer's row-scaled W8A8 projection (Apache-2.0): per-row weight
// scales, per-token activation scales, the scales applied to the accumulator at the end.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80p.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int kMaxTok = 1024;   // columns a call takes in one scratch
constexpr int kMaxIn = 8192;
constexpr int kVHist = 1024;    // bins per column of the block-maximum histogram
constexpr float kVBin = 4.0f;   // 0.25-logit bins covering [-128, +127.75]
constexpr int kVListCap = 1024;
constexpr int kVKeepMax = 64;
constexpr int kVWarp = 32;
constexpr int kVWpb = 8;

struct I8VScratch {
    unsigned hist[8][kVHist];
    float thr[8];
    unsigned done;
};

// Layout of the 6-bit exact screening proxy (`hi6` of u = w + 128, matching q80p::hi6):
//   row r of NB = N_IN / 32 blocks: nib[NB] (uint4, bits 2..5) then top[NB] (uint2, bits 6..7) = 24 * NB bytes/row
//   followed by float err_l2[n_out] = ||(u & 3) - 1.5||_2 per row (exact residual L2 norm).
__host__ __device__ constexpr size_t vproxy_row_bytes(int n_in) { return (size_t) (n_in / 32) * 24u; }
__host__ __device__ inline size_t vproxy_codes_bytes(int n_in, int64_t n_out) {
    return (size_t) n_out * vproxy_row_bytes(n_in);
}
__host__ __device__ inline float* vproxy_el2(void* proxy, int n_in, int64_t n_out) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(proxy) + vproxy_codes_bytes(n_in, n_out));
}
__host__ __device__ inline const float* vproxy_el2(const void* proxy, int n_in, int64_t n_out) {
    return reinterpret_cast<const float*>(static_cast<const uint8_t*>(proxy) + vproxy_codes_bytes(n_in, n_out));
}

template <int M>
__device__ __forceinline__ int sum_scatter_i32(int (&v)[M], int lane) {
#pragma unroll
    for (int h = M / 2; h >= 1; h /= 2) {
        const int mask = 32 * h / M;
        const bool up = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const int send = up ? v[i] : v[i + h];
            v[i] = (up ? v[i + h] : v[i]) + __shfl_xor_sync(0xffffffffu, send, mask);
        }
    }
    int r = v[0];
#pragma unroll
    for (int mask = 16 / M; mask >= 1; mask /= 2) r += __shfl_xor_sync(0xffffffffu, r, mask);
    return r;
}

template <int N_IN>
__global__ void __launch_bounds__(128) i8_vproxy_pack_kernel(const int8_t* __restrict__ w_codes, int64_t n_out,
                                                             uint8_t* __restrict__ p_codes, float* __restrict__ p_el2) {
    constexpr int NB = N_IN / 32;
    const int64_t r = blockIdx.x;
    if (r >= n_out) return;
    const int b = threadIdx.x;
    __shared__ float s_e2[4];
    float e2 = 0.0f;
    if (b < NB) {
        const int8_t* src = w_codes + r * N_IN + b * 32;
        uint8_t u[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const uint8_t uv = (uint8_t) src[i] ^ 0x80u;
            u[i] = uv;
            const float d = (float) (uv & 3u) - 1.5f;
            e2 += d * d;
        }
        uint32_t nib[4], top[2];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t x = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                x |= ((uint32_t) ((u[8 * p + j] >> 2) & 15u) | ((uint32_t) ((u[8 * p + 4 + j] >> 2) & 15u) << 4)) << (8 * j);
            nib[p] = x;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t t = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < 4; ++k) t |= ((uint32_t) (u[16 * h + 4 * k + j] >> 6)) << (8 * j + 2 * k);
            top[h] = t;
        }
        uint8_t* dst = p_codes + (size_t) r * vproxy_row_bytes(N_IN);
        reinterpret_cast<uint4*>(dst)[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
        reinterpret_cast<uint2*>(dst + (size_t) NB * 16)[b] = make_uint2(top[0], top[1]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) e2 += __shfl_xor_sync(0xffffffffu, e2, o);
    if ((b & 31) == 0) s_e2[b >> 5] = e2;
    __syncthreads();
    if (b == 0) {
        const float tot = s_e2[0] + s_e2[1] + s_e2[2] + s_e2[3];
        p_el2[r] = sqrtf(tot) * 1.0001f;
    }
}

template <int N_IN, int NC>
__global__ void __launch_bounds__(kVWpb * kVWarp) i8_vhead_screen_kernel(const uint8_t* __restrict__ p_codes,
                                                                         const float* __restrict__ p_el2,
                                                                         const float* __restrict__ w_scales,
                                                                         const int8_t* __restrict__ act_g,
                                                                         const float* __restrict__ a_scales,
                                                                         float* __restrict__ y, int n_out,
                                                                         const int* __restrict__ k,
                                                                         I8VScratch* __restrict__ vs) {
    constexpr int NB = N_IN / 32;
    constexpr int NP = (NB + 31) / 32;
    constexpr int NA4 = N_IN / 16;
    constexpr size_t RB = vproxy_row_bytes(N_IN);
    constexpr int P = NC <= 1 ? 1 : NC <= 2 ? 2 : NC <= 4 ? 4 : 8;
    __shared__ __align__(16) int4 act[NC][NA4];
    __shared__ float sa_sh[NC];
    __shared__ float norm_sh[NC];
    __shared__ float l1_sh[NC];
    __shared__ int sum_sh[NC];
    __shared__ int bad[NC];
    __shared__ float wmax[kVWpb][NC];
    __shared__ bool last;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);
    const int row0 = (int) blockIdx.x * kVWpb + warp;
    const int stride = (int) gridDim.x * kVWpb;

    uint4 cur_n[NP];
    uint2 cur_t[NP];
    float cur_sw = 0.0f, cur_el2 = 0.0f;
    if (keep != 0 && row0 < n_out) {
        const uint8_t* rp = p_codes + (size_t) row0 * RB;
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int b = lane + 32 * i;
            if (b < NB) {
                cur_n[i] = __ldcs(reinterpret_cast<const uint4*>(rp) + b);
                cur_t[i] = __ldcs(reinterpret_cast<const uint2*>(rp + (size_t) NB * 16) + b);
            }
        }
        cur_sw = __ldcs(w_scales + row0);
        cur_el2 = __ldcs(p_el2 + row0);
    }
    pdl_wait();
    if (keep == 0) return;

    const int4* ag4 = reinterpret_cast<const int4*>(act_g);
    for (int i = tid; i < NC * NA4; i += blockDim.x) {
        const int j = i / NA4, c = i - j * NA4;
        act[j][c] = __ldg(ag4 + (size_t) j * NA4 + c);
    }
    __syncthreads();
    if (warp < NC) {
        int s1 = 0, s2 = 0;
        unsigned sabs = 0u;
        for (int c = lane; c < NA4; c += 32) {
            const int4 v = act[warp][c];
            s1 = __dp4a(v.x, 0x01010101, s1);
            s1 = __dp4a(v.y, 0x01010101, s1);
            s1 = __dp4a(v.z, 0x01010101, s1);
            s1 = __dp4a(v.w, 0x01010101, s1);
            s2 = __dp4a(v.x, v.x, s2);
            s2 = __dp4a(v.y, v.y, s2);
            s2 = __dp4a(v.z, v.z, s2);
            s2 = __dp4a(v.w, v.w, s2);
            sabs = __dp4a((unsigned) __vabs4((unsigned) v.x), 0x01010101u, sabs);
            sabs = __dp4a((unsigned) __vabs4((unsigned) v.y), 0x01010101u, sabs);
            sabs = __dp4a((unsigned) __vabs4((unsigned) v.z), 0x01010101u, sabs);
            sabs = __dp4a((unsigned) __vabs4((unsigned) v.w), 0x01010101u, sabs);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
            s2 += __shfl_xor_sync(0xffffffffu, s2, o);
            sabs += __shfl_xor_sync(0xffffffffu, sabs, o);
        }
        if (lane == 0) {
            const float sa = a_scales[warp];
            const float asa = fabsf(sa);
            sa_sh[warp] = sa;
            sum_sh[warp] = s1;
            norm_sh[warp] = sqrtf((float) s2) * asa;
            l1_sh[warp] = 1.5f * (float) sabs * asa;
            bad[warp] = isfinite(sa) ? 0 : 1;
        }
    }
    __syncthreads();

    const int col = lane / (32 / P);
    const bool is_writer = (col < NC) && (lane % (32 / P) == 0);
    float lmax = __int_as_float(0xff800000);

    for (int row = row0; row < n_out; row += stride) {
        if (row != row0) {
            const uint8_t* rp = p_codes + (size_t) row * RB;
#pragma unroll
            for (int i = 0; i < NP; ++i) {
                const int b = lane + 32 * i;
                if (b < NB) {
                    cur_n[i] = __ldcs(reinterpret_cast<const uint4*>(rp) + b);
                    cur_t[i] = __ldcs(reinterpret_cast<const uint2*>(rp + (size_t) NB * 16) + b);
                }
            }
            cur_sw = __ldcs(w_scales + row);
            cur_el2 = __ldcs(p_el2 + row);
        }
        int dp[P];
#pragma unroll
        for (int j = 0; j < P; ++j) dp[j] = 0;
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int b = lane + 32 * i;
            if (b < NB) {
                const uint4 nb = cur_n[i];
                const uint2 tp = cur_t[i];
                uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
                q80p::hi6(nb.x, tp.x, 0, h0, h1);
                q80p::hi6(nb.y, tp.x, 1, h2, h3);
                q80p::hi6(nb.z, tp.y, 2, h4, h5);
                q80p::hi6(nb.w, tp.y, 3, h6, h7);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a0 = act[j][2 * b];
                    const int4 a1 = act[j][2 * b + 1];
                    int d = dp[j];
                    d = __dp4a((int) h0, a0.x, d);
                    d = __dp4a((int) h1, a0.y, d);
                    d = __dp4a((int) h2, a0.z, d);
                    d = __dp4a((int) h3, a0.w, d);
                    d = __dp4a((int) h4, a1.x, d);
                    d = __dp4a((int) h5, a1.y, d);
                    d = __dp4a((int) h6, a1.z, d);
                    d = __dp4a((int) h7, a1.w, d);
                    dp[j] = d;
                }
            }
        }
        const int total_dp = sum_scatter_i32<P>(dp, lane);
        if (col < NC) {
            // Exact identity: w = 4 * hi6 - 126.5 + (lo2 - 1.5); 8 * dp - 253 * sum_a is exact in int32.
            const float dot_c = 0.5f * (float) (8 * total_dp - 253 * sum_sh[col]);
            const float c = __fmul_rn(__fmul_rn(dot_c, sa_sh[col]), cur_sw);
            const float asw = fabsf(cur_sw);
            const float raw_m = fminf(l1_sh[col] * asw, (cur_el2 * norm_sh[col]) * asw);
            const float m = fmaf(raw_m, 1.001f, fmaf(fabsf(c), 1e-4f, 1e-4f));
            const float hi = c + m;
            const float lo = c - m;
            if (is_writer) y[(size_t) col * n_out + row] = (isfinite(cur_sw) && isfinite(hi)) ? hi : __int_as_float(0x7fc00000);
            if (isfinite(cur_sw) && isfinite(lo)) lmax = fmaxf(lmax, lo);
        }
    }

    if (is_writer) wmax[warp][col] = lmax;
    __syncthreads();
    if (tid < NC && !bad[tid]) {
        float m = wmax[0][tid];
#pragma unroll
        for (int v = 1; v < kVWpb; ++v) m = fmaxf(m, wmax[v][tid]);
        if (m > __int_as_float(0xff800000)) {
            m = fminf(fmaxf(m, -1000.0f), 1000.0f);
            const int bin = min(kVHist - 1, max(0, (int) floorf(m * kVBin) + kVHist / 2));
            atomicAdd(&vs->hist[tid][bin], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kVKeepMax);
    for (int c = warp; c < NC; c += kVWpb) {
        unsigned v[kVHist / 32], tot[kVHist / 32];
#pragma unroll
        for (int i = 0; i < kVHist / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < kVHist / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = kVHist / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)
            vs->thr[c] = (bin > 0 && !bad[c]) ? (float) (bin - kVHist / 2) / kVBin : __int_as_float(0xff800000);
        for (int i = lane; i < kVHist; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done = 0u;
}

template <int N_IN, int NC>
__global__ void __launch_bounds__(kVWpb * kVWarp) i8_vhead_exact_kernel(const int8_t* __restrict__ w_codes,
                                                                        const float* __restrict__ w_scales,
                                                                        const int8_t* __restrict__ act_g,
                                                                        const float* __restrict__ a_scales,
                                                                        float* __restrict__ y, int n_out,
                                                                        int per_block, const int* __restrict__ k,
                                                                        I8VScratch* __restrict__ vs) {
    constexpr int NA4 = N_IN / 16;
    constexpr int NW = NA4 / 32;
    constexpr int P = NC <= 1 ? 1 : NC <= 2 ? 2 : NC <= 4 ? 4 : 8;
    __shared__ __align__(16) int4 act[NC][NA4];
    __shared__ float sa_sh[NC];
    __shared__ uint32_t list[kVListCap];
    __shared__ int cnt;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = k != nullptr ? __ldg(k) : 0;
    const int col = lane / (32 / P);
    const bool is_writer = (col < NC) && (lane % (32 / P) == 0);
    const int4* wg4 = reinterpret_cast<const int4*>(w_codes);

    if (keep == 0) {
        const int row0 = (int) blockIdx.x * kVWpb + warp;
        const int stride = (int) gridDim.x * kVWpb;
        int4 cur[NW];
        float cur_sw = 0.0f;
        if (row0 < n_out) {
            const int4* rp = wg4 + (size_t) row0 * NA4;
#pragma unroll
            for (int c = 0; c < NW; ++c) cur[c] = __ldcs(rp + lane + 32 * c);
            cur_sw = __ldg(w_scales + row0);
        }
        pdl_wait();
        const int4* ag4 = reinterpret_cast<const int4*>(act_g);
        for (int i = tid; i < NC * NA4; i += blockDim.x) {
            const int j = i / NA4, c = i - j * NA4;
            act[j][c] = __ldg(ag4 + (size_t) j * NA4 + c);
        }
        if (tid < NC) sa_sh[tid] = a_scales[tid];
        __syncthreads();
        for (int row = row0; row < n_out; row += stride) {
            const int nrow = row + stride;
            int4 nxt[NW];
            float nxt_sw = 0.0f;
            if (nrow < n_out) {
                const int4* nrp = wg4 + (size_t) nrow * NA4;
#pragma unroll
                for (int c = 0; c < NW; ++c) nxt[c] = __ldcs(nrp + lane + 32 * c);
                nxt_sw = __ldg(w_scales + nrow);
            }
            int dp[P];
#pragma unroll
            for (int j = 0; j < P; ++j) dp[j] = 0;
#pragma unroll
            for (int c = 0; c < NW; ++c) {
                const int idx = lane + 32 * c;
                const int4 wv = cur[c];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 av = act[j][idx];
                    int d = dp[j];
                    d = __dp4a(wv.x, av.x, d);
                    d = __dp4a(wv.y, av.y, d);
                    d = __dp4a(wv.z, av.z, d);
                    d = __dp4a(wv.w, av.w, d);
                    dp[j] = d;
                }
            }
            const int total = sum_scatter_i32<P>(dp, lane);
            if (is_writer) y[(size_t) col * n_out + row] = __fmul_rn(__fmul_rn((float) total, sa_sh[col]), cur_sw);
#pragma unroll
            for (int c = 0; c < NW; ++c) cur[c] = nxt[c];
            cur_sw = nxt_sw;
        }
        return;
    }

    pdl_wait();
    const int4* ag4 = reinterpret_cast<const int4*>(act_g);
    for (int i = tid; i < NC * NA4; i += blockDim.x) {
        const int j = i / NA4, c = i - j * NA4;
        act[j][c] = __ldg(ag4 + (size_t) j * NA4 + c);
    }
    if (tid < NC) sa_sh[tid] = a_scales[tid];
    if (tid == 0) cnt = 0;
    __syncthreads();

    const int r0 = (int) blockIdx.x * per_block;
    const int r1 = min(n_out, r0 + per_block);
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        for (int i = tid; i < r1 - r0; i += blockDim.x) {
            uint32_t m = 0u;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (!(__ldcg(y + (size_t) j * n_out + r0 + i) < thr[j])) m |= 1u << j;
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | (m << 16);
        }
    }
    __syncthreads();
    const int n = cnt;
    if (n == 0) return;

    int4 cur[NW];
    float cur_sw = 0.0f;
    if (warp < n) {
        const int r = r0 + (int) (list[warp] & 0xffffu);
        const int4* rp = wg4 + (size_t) r * NA4;
#pragma unroll
        for (int c = 0; c < NW; ++c) cur[c] = __ldcs(rp + lane + 32 * c);
        cur_sw = __ldg(w_scales + r);
    }
    for (int i = warp; i < n; i += kVWpb) {
        int4 nxt[NW];
        float nxt_sw = 0.0f;
        if (i + kVWpb < n) {
            const int nr = r0 + (int) (list[i + kVWpb] & 0xffffu);
            const int4* nrp = wg4 + (size_t) nr * NA4;
#pragma unroll
            for (int c = 0; c < NW; ++c) nxt[c] = __ldcs(nrp + lane + 32 * c);
            nxt_sw = __ldg(w_scales + nr);
        }
        int dp[P];
#pragma unroll
        for (int j = 0; j < P; ++j) dp[j] = 0;
#pragma unroll
        for (int c = 0; c < NW; ++c) {
            const int idx = lane + 32 * c;
            const int4 wv = cur[c];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const int4 av = act[j][idx];
                int d = dp[j];
                d = __dp4a(wv.x, av.x, d);
                d = __dp4a(wv.y, av.y, d);
                d = __dp4a(wv.z, av.z, d);
                d = __dp4a(wv.w, av.w, d);
                dp[j] = d;
            }
        }
        const int total = sum_scatter_i32<P>(dp, lane);
        const uint32_t e = list[i];
        const int r = r0 + (int) (e & 0xffffu);
        if (is_writer && ((e >> (16 + col)) & 1u))
            y[(size_t) col * n_out + r] = __fmul_rn(__fmul_rn((float) total, sa_sh[col]), cur_sw);
#pragma unroll
        for (int c = 0; c < NW; ++c) cur[c] = nxt[c];
        cur_sw = nxt_sw;
    }
}

template <int N_IN, int NC>
void launch_vhead_nc(const void* plane, const void* proxy, int n_out, const void* act_plane, float* y,
                     const int* keep_d, I8VScratch* vs, cudaStream_t s) {
    namespace i8 = basalt::prefill::i8;
    static std::atomic<bool> set[64];
    static int g[64][2];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    if (!set[dev].load(std::memory_order_acquire)) {
        static std::mutex mu;
        std::lock_guard<std::mutex> lk(mu);
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8_vhead_screen_kernel<N_IN, 8>, kVWpb * kVWarp, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, i8_vhead_exact_kernel<N_IN, NC>, kVWpb * kVWarp, 0);
            g[dev][0] = std::max(128, (sms > 0 ? sms : 1) * (a > 0 ? a : 1));
            g[dev][1] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    const int screen = std::min(g[dev][0], std::max(1, n_out / kVWpb));
    int exact_grid = g[dev][1];
    if ((long long) exact_grid * kVListCap < n_out) exact_grid = (n_out + kVListCap - 1) / kVListCap;
    const int per_block = (n_out + exact_grid - 1) / exact_grid;
    exact_grid = (n_out + per_block - 1) / per_block;

    const int8_t* w_codes = static_cast<const int8_t*>(plane);
    const float* w_scales = i8::plane_scales(const_cast<void*>(plane), n_out, N_IN);
    const int8_t* act_codes = static_cast<const int8_t*>(act_plane);
    const float* a_scales = i8::plane_scales(const_cast<void*>(act_plane), NC, N_IN);
    const uint8_t* p_codes = static_cast<const uint8_t*>(proxy);
    const float* p_el2 = vproxy_el2(proxy, N_IN, n_out);

    launch_pdl(i8_vhead_screen_kernel<N_IN, NC>, dim3((unsigned) screen), dim3(kVWpb * kVWarp), 0, s,
               p_codes, p_el2, w_scales, act_codes, a_scales, y, n_out, keep_d, vs);
    launch_pdl(i8_vhead_exact_kernel<N_IN, NC>, dim3((unsigned) exact_grid), dim3(kVWpb * kVWarp), 0, s,
               w_codes, w_scales, act_codes, a_scales, y, n_out, per_block, keep_d, vs);
}

template <int N_IN>
void launch_vhead_cols(const void* plane, const void* proxy, int n_out, const void* act_plane, int ncols, float* y,
                       const int* keep_d, I8VScratch* vs, cudaStream_t s) {
    switch (ncols) {
    case 1: launch_vhead_nc<N_IN, 1>(plane, proxy, n_out, act_plane, y, keep_d, vs, s); break;
    case 2: launch_vhead_nc<N_IN, 2>(plane, proxy, n_out, act_plane, y, keep_d, vs, s); break;
    case 3: launch_vhead_nc<N_IN, 3>(plane, proxy, n_out, act_plane, y, keep_d, vs, s); break;
    case 4: launch_vhead_nc<N_IN, 4>(plane, proxy, n_out, act_plane, y, keep_d, vs, s); break;
    case 5: launch_vhead_nc<N_IN, 5>(plane, proxy, n_out, act_plane, y, keep_d, vs, s); break;
    case 6: launch_vhead_nc<N_IN, 6>(plane, proxy, n_out, act_plane, y, keep_d, vs, s); break;
    case 7: launch_vhead_nc<N_IN, 7>(plane, proxy, n_out, act_plane, y, keep_d, vs, s); break;
    default: launch_vhead_nc<N_IN, 8>(plane, proxy, n_out, act_plane, y, keep_d, vs, s); break;
    }
}

// one block a token: the token's scale is its largest magnitude / 127; the codes round once from the float row
__global__ void __launch_bounds__(256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs, int n_in, int ncols) {
    const int tok = (int) blockIdx.x;
    pdl_wait();
    if (tok >= ncols) return;
    const float* xr = x + (size_t) tok * n_in;
    __shared__ float red[8];
    float amax = 0.0f;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (threadIdx.x == 0) xs[tok] = s;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv))), q1 = max(-127, min(127, __float2int_rn(v.y * inv))),
                  q2 = max(-127, min(127, __float2int_rn(v.z * inv))), q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        *reinterpret_cast<uint32_t*>(xo + (size_t) tok * n_in + i) = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                                                      ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
    }
    pdl_launch_dependents();
}

// one plane a (device, activation buffer): a plane follows its buffer's stream order
struct Plane {
    uint8_t* p = nullptr;
    int n_in = 0, ncols = 0;
};
Plane& scratch_of(const void* key) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, Plane> all;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    Plane& pl = all[{dev, key}];
    uint8_t*& p = pl.p;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;   // the first call may come inside a graph capture
    cudaThreadExchangeStreamCaptureMode(&mode);
    const bool fail = (!p && cudaMalloc(&p, basalt::prefill::i8::plane_bytes(kMaxTok, kMaxIn)) != cudaSuccess);
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (fail) {
        basalt::log::error("basalt", "w8a8: scratch allocation failed (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    return pl;
}

}  // namespace

void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream) {
    namespace i8 = basalt::prefill::i8;
    const auto s = (cudaStream_t) stream;
    Plane& pl = scratch_of(key);
    pl.n_in = n_in;
    pl.ncols = ncols;
    launch_pdl(w8a8_quantize_kernel, dim3((unsigned) ncols), dim3(256), (size_t) 0, s, x, (int8_t*) pl.p,
               i8::plane_scales(pl.p, ncols, n_in), n_in, ncols);
}

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return basalt::prefill::i8::plane_bytes(n_out, n_in); }

void w8a8_head_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1, int ncols,
                    float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head_rows: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    i8::Segment seg{plane, n_rows, y, n_rows, i8::plane_scales(const_cast<void*>(plane), n_out, n_in)};
    seg.row_ids = ids;
    i8::gemv_segmented(&seg, 1, n_in, pl.p, ncols, i8::Epilogue::Store, stream);
}

void w8a8_head(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    uint8_t* act = pl.p;
    const i8::Segment seg{plane, n_out, y, n_out, nullptr};
    i8::gemm_segmented(&seg, 1, n_in, act, ncols, i8::Epilogue::Store, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool i8_vhead_supported(int n_in, int n_out, int ncols) noexcept {
    return (n_in == 2048 || n_in == 2560) && n_out > 0 && ncols >= 1 && ncols <= 8;
}

std::size_t i8_vproxy_bytes(int n_in, int64_t n_out) noexcept {
    return vproxy_codes_bytes(n_in, n_out) + (size_t) n_out * sizeof(float);
}

std::size_t i8_vhead_scratch_bytes() noexcept { return sizeof(I8VScratch); }

void i8_vproxy_pack(const void* plane, int n_in, int64_t n_out, void* proxy, void* stream) {
    if (!i8_vhead_supported(n_in, (int) n_out, 1) || plane == nullptr || proxy == nullptr) {
        basalt::log::error("basalt", "i8_vproxy_pack: unsupported shape (%d x %lld)", n_in, (long long) n_out);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const int8_t* w_codes = static_cast<const int8_t*>(plane);
    uint8_t* p_codes = static_cast<uint8_t*>(proxy);
    float* p_el2 = vproxy_el2(proxy, n_in, n_out);
    if (n_in == 2048)
        i8_vproxy_pack_kernel<2048><<<(unsigned) n_out, 128, 0, s>>>(w_codes, n_out, p_codes, p_el2);
    else
        i8_vproxy_pack_kernel<2560><<<(unsigned) n_out, 128, 0, s>>>(w_codes, n_out, p_codes, p_el2);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "i8_vproxy_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void w8a8_vhead(const void* plane, const void* proxy, int n_in, int n_out, const void* x_q8_1, int ncols, float* y,
                const int* keep_d, void* scratch, void* stream) {
    if (!i8_vhead_supported(n_in, n_out, ncols) || plane == nullptr || proxy == nullptr || y == nullptr ||
        scratch == nullptr) {
        basalt::log::error("basalt", "w8a8_vhead: unsupported shape (n_in %d, n_out %d, ncols %d)", n_in, n_out, ncols);
        std::exit(1);
    }
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_vhead: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    I8VScratch* vs = static_cast<I8VScratch*>(scratch);
    if (n_in == 2048) launch_vhead_cols<2048>(plane, proxy, n_out, pl.p, ncols, y, keep_d, vs, s);
    else launch_vhead_cols<2560>(plane, proxy, n_out, pl.p, ncols, y, keep_d, vs, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_vhead: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
