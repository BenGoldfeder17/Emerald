// src/kernels/cuda/q80_screen.cu - see include/basalt/kernels/q80_screen.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose one-column Q8_0 arithmetic the exact rows repeat.
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80p.cuh"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int WARP = 32;

struct Q80B {
    __half d;
    int8_t qs[32];
};
struct Q81B {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && sizeof(Q81B) == 36);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// A Q8_0 word of a block's codes (the blocks are 2-byte aligned).
__device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// One thread per 32-weight group: the group's Q8_0 values fitted into the copy.  PL: the head's rows are in bit planes
// (q80p.cuh), read back to the same codes.
template <int N_IN, bool PL>
__global__ void q80_screen_pack_kernel(const Q80B* __restrict__ head, int64_t n_rows, uint4* __restrict__ wq,
                                       uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * NB) return;
    const int64_t row = i / NB;
    const int g = (int) (i % NB);
    float w[32];
    if constexpr (PL) {
        int8_t q[32];
        float d;
        q80p::block_codes<NB>(reinterpret_cast<const uint8_t*>(head + (size_t) row * NB), g, q, d);
        for (int l = 0; l < 32; ++l) w[l] = d * (float) q[l];
    } else {
        const Q80B* b = head + (size_t) row * NB + g;
        const float d = __half2float(b->d);
        for (int l = 0; l < 32; ++l) w[l] = d * (float) b->qs[l];
    }
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

template <int N_IN>
__global__ void __launch_bounds__(128) q80_screen_score_kernel(const uint4* __restrict__ wq,
                                                               const uint32_t* __restrict__ sc,
                                                               const px::X81* __restrict__ x, int n_rows,
                                                               float2* __restrict__ cand, float2* __restrict__ part) {
    __shared__ px::ScoreShared<N_IN> sh;
    px::score_tile<N_IN, false>(sh, (int) blockIdx.x, wq, sc, x, n_rows, nullptr, cand, part);
}

// ---- one row by one warp, in native_mmvq's order
//
// native_mmvq's one-column Q8_0 kernel for rows of 32 blocks or more runs a row on four warps: thread t takes blocks
// t / 4 + 32 p (p = 0, 1, ...) at words 2 (t % 4), +1, summing in p order; warp 0 adds the other warps' sums in warp
// order before the xor tree.  Lane L stands for its threads L + 32 v (v = 0..3).
template <int NB>
struct Q80Row {
    static constexpr int NP = (NB + 31) / 32;
    int v0[4][NP], v1[4][NP];
    float d[4][NP];
};

template <int NB, bool PL>
__device__ __forceinline__ void q80_row_load(const Q80B* __restrict__ w, int lane, Q80Row<NB>& r) {
    const int kqs = 2 * (lane % 4);
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int p = 0; p < Q80Row<NB>::NP; ++p) {
            const int kbx = 8 * v + lane / 4 + 32 * p;
            if (kbx < NB) {
                if constexpr (PL) {   // words kqs, kqs + 1 of the block: quarter lane % 4 of the planes
                    const q80p::Quarter q =
                        q80p::load_quarter<false, NB>(reinterpret_cast<const uint8_t*>(w), kbx, lane % 4);
                    q80p::codes(q.nib, q.top, q.low, lane % 4, r.v0[v][p], r.v1[v][p]);
                    r.d[v][p] = q.d;
                } else {
                    r.v0[v][p] = q80_word(w[kbx].qs, kqs);
                    r.v1[v][p] = q80_word(w[kbx].qs, kqs + 1);
                    r.d[v][p] = __half2float(w[kbx].d);
                }
            }
        }
}

// xe: per q8_1 block b and word pair p (0..3), {q[2p], q[2p + 1], the block's scale as float}
template <int NB>
__device__ __forceinline__ float q80_row_dot(const Q80Row<NB>& r, const int4* __restrict__ xe, int lane) {
    float s[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        s[v] = 0.0f;
#pragma unroll
        for (int p = 0; p < Q80Row<NB>::NP; ++p) {
            const int kbx = 8 * v + lane / 4 + 32 * p;
            if (kbx < NB) {
                const int4 e = xe[kbx * 4 + lane % 4];
                int sumi = 0;
                sumi = DP4A(r.v0[v][p], e.x, sumi);
                sumi = DP4A(r.v1[v][p], e.y, sumi);
                s[v] += r.d[v][p] * __int_as_float(e.z) * float(sumi);
            }
        }
    }
    float t = s[0];
#pragma unroll
    for (int v = 1; v < 4; ++v) t += s[v];
    return warp_sum(t);
}

// One block: the rows near the best approximate score are scored exactly (a warp per row, two rows in flight), the
// exact best is the pick.
template <int N_IN, bool PROB, bool PL>
__global__ void __launch_bounds__(512) q80_screen_final_kernel(const Q80B* __restrict__ head,
                                                               const Q81B* __restrict__ x, int n_tiles,
                                                               const float2* __restrict__ cand,
                                                               const float2* __restrict__ part,
                                                               int32_t* __restrict__ out_id, float* __restrict__ out_logit,
                                                               float* __restrict__ out_prob) {
    constexpr int NB = N_IN / 32;
    static_assert(NB >= 32, "the one-column layout of rows of 32 blocks or more");
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    const int n = px::collect<false, PROB>(f, n_tiles, nullptr, cand, out_id, out_prob);
    if (n == 0) {
        if (out_logit && tid == 0) *out_logit = __int_as_float(0xff800000);
        return;
    }
    Q80Row<NB> cur, nxt;
    if (warp < n) q80_row_load<NB, PL>(head + (size_t) f.list[warp] * NB, lane, cur);
    for (int c = warp; c < n; c += 16) {
        if (c + 16 < n) q80_row_load<NB, PL>(head + (size_t) f.list[c + 16] * NB, lane, nxt);
        const float y = q80_row_dot<NB>(cur, xe, lane);
        if (lane == 0) f.ex[c] = y;
        cur = nxt;
    }
    __syncthreads();
    if (warp != 0) return;
    px::pick<false, PROB>(f, n, n_tiles, nullptr, part, out_id, out_prob);
    if (out_logit && lane == 0) {
        float best = __int_as_float(0xff800000);
        const int32_t picked = *out_id;
        for (int c = 0; c < n; ++c)
            if (f.list[c] == picked) { best = f.ex[c]; break; }
        *out_logit = best;
    }
}

// ---- the k likeliest rows of several columns

constexpr int kTopGroups = 4;      // groups of 8 columns one score launch takes (a weight fragment serves them all)
constexpr int kTopCols = 8 * kTopGroups;   // columns one score launch takes
constexpr int kTopPer = 8;         // candidates kept per tile of 32 rows and column
constexpr int kTopCand = 128;      // rows rescored exactly per column
constexpr float kTopWide = 12.0f;  // a row is a candidate when its approximate score is within this of the column's best

// Tile `blockIdx.x` (32 rows) against columns 0..nc-1 of x: four warps split the row length, one read of the copy for
// every column; per column the tile's best kTopPer approximate scores (the lower row on a tie).  A group's integer
// P (the 2-bit codes against the column's int8 values) is an int8 MMA, exact; the float chain per (row, column) takes
// the groups in order, as the DP4A form did.  A fragments: row = lane / 4 (+8, +16, +24 for the tile's four row groups),
// k = 4 * (lane % 4) + 0..3 and + 16 of the group: plane (lane % 4) of the row's two words.  B: column lane / 4.
// D: rows as A, columns 2 * (lane % 4) + 0..1.
template <int N_IN>
__global__ void __launch_bounds__(128) q80_screen_score_cols_kernel(const uint4* __restrict__ wq,
                                                                    const uint32_t* __restrict__ sc,
                                                                    const px::X81* __restrict__ x, int nc, int n_rows,
                                                                    int64_t n_tiles, float2* __restrict__ cand) {
    constexpr int kNw4 = px::nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128, "rows of whole uint4 quarters");
    __shared__ __align__(16) float xs[NB][kTopCols], xdd[NB][kTopCols];
    __shared__ float red[4][kTopCols][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tile = (int) blockIdx.x;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {   // constant data: read before the wait
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    pdl_wait();
    for (int i = tid; i < nc * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        const int* q = reinterpret_cast<const int*>(x[c * NB + b].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[c * NB + b].ds);
        xdd[b][c] = d8;
        xs[b][c] = d8 * (float) sum;
    }
    for (int i = tid + nc * NB; i < kTopCols * NB; i += 128) {   // (the columns past nc: zero, never read by a column that is kept)
        const int c = i / NB, b = i % NB;
        xdd[b][c] = 0.0f;
        xs[b][c] = 0.0f;
    }
    __syncthreads();
    const int r = lane >> 2, t = lane & 3;
    float acc[kTopGroups][4][2][2];   // column group, row group, (row r / r + 8 of the MMA), column 2t / 2t + 1
#pragma unroll
    for (int cg = 0; cg < kTopGroups; ++cg)
#pragma unroll
        for (int a4 = 0; a4 < 4; ++a4)
            for (int i = 0; i < 2; ++i) acc[cg][a4][i][0] = acc[cg][a4][i][1] = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            const uint32_t wa = h ? w[j].z : w[j].x, wb = h ? w[j].w : w[j].y;
            uint32_t a[2][4];
            float sg[2][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int src = 16 * mi + 8 * i + r;
                    const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src), v1 = __shfl_sync(0xffffffffu, wb, src);
                    a[mi][i] = (v0 >> (2 * t)) & 0x03030303u;
                    a[mi][2 + i] = (v1 >> (2 * t)) & 0x03030303u;
                    const uint32_t sw = __shfl_sync(0xffffffffu, s[j], src);
                    sg[mi][i] = __half2float(__ushort_as_half((unsigned short) (h ? (sw >> 16) : (sw & 0xffff))));
                }
#pragma unroll
            for (int cg = 0; cg < kTopGroups; ++cg) {
                const int col = cg * 8 + r;
                int bw0 = 0, bw1 = 0;
                if (col < nc) {
                    const int* q = reinterpret_cast<const int*>(x[col * NB + g].qs);
                    bw0 = __ldg(q + t);
                    bw1 = __ldg(q + 4 + t);
                }
                const float2 dd = *reinterpret_cast<const float2*>(&xdd[g][cg * 8 + 2 * t]);
                const float2 xx = *reinterpret_cast<const float2*>(&xs[g][cg * 8 + 2 * t]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                 : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(bw0), "r"(bw1));
                    acc[cg][mi * 2][0][0] += sg[mi][0] * (dd.x * (float) d0 - 1.5f * xx.x);
                    acc[cg][mi * 2][0][1] += sg[mi][0] * (dd.y * (float) d1 - 1.5f * xx.y);
                    acc[cg][mi * 2][1][0] += sg[mi][1] * (dd.x * (float) d2 - 1.5f * xx.x);
                    acc[cg][mi * 2][1][1] += sg[mi][1] * (dd.y * (float) d3 - 1.5f * xx.y);
                }
            }
        }
    }
    // acc[mi * 2][i][cc] holds row 16 * mi + 8 * i + r, column 2t + cc
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                for (int cg = 0; cg < kTopGroups; ++cg) red[warp][cg * 8 + 2 * t + cc][16 * mi + 8 * i + r] = acc[cg][mi * 2][i][cc];
    __syncthreads();
    const int row = tile * 32 + lane;
    for (int c = warp; c < nc; c += 4) {
        float v = red[0][c][lane] + red[1][c][lane] + red[2][c][lane] + red[3][c][lane];
        if (row >= n_rows) v = __int_as_float(0xff800000);
        float2* out = cand + ((size_t) c * n_tiles + tile) * kTopPer;
        for (int k = 0; k < kTopPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) out[k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = __int_as_float(0xff800000);
        }
    }
}

struct TopShared {
    float wmax[16];
    int list[kTopCand];
    float ex[kTopCand];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

// Column blockIdx.x: the candidates within kTopWide of its best approximate score (the kTopCand best of them when more
// qualify, by px::cand_key), each scored exactly with native_mmvq's one-column arithmetic, then the k best exact rows
// (the lower row on a tie) at out + c * stride in row_logprobs' layout, their raw logits as the scores.
template <int N_IN, bool PL>
__global__ void __launch_bounds__(512) q80_screen_topk_kernel(const Q80B* __restrict__ head, const Q81B* __restrict__ x,
                                                              int64_t n_tiles, const float2* __restrict__ cand_all,
                                                              int k, float* __restrict__ out_all, int stride) {
    constexpr int NB = N_IN / 32;
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ TopShared f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, col = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) col * n_tiles * kTopPer;
    float* out = out_all + (size_t) col * stride;
    const Q81B* xc = x + (size_t) col * NB;
    const float ninf = __int_as_float(0xff800000);
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B* blk = xc + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    const int nc = (int) (n_tiles * kTopPer);
    float m = ninf;
    for (int i = tid; i < nc; i += 512) m = fmaxf(m, __ldcg(&cand[i].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
    for (int i = 1; i < 16; ++i) m = fmaxf(m, f.wmax[i]);
    const float lo = m - kTopWide;
    int total = 0;
    if (m > ninf) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kTopCand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
        total = f.cnt;
    }
    if (total > kTopCand) {   // the kTopCand best keys: a radix select over the key's bytes, most significant first
        if (tid == 0) { f.want = 0ull; f.need = kTopCand; }
        unsigned long long mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) f.hist[tid] = 0;
            __syncthreads();
            const unsigned long long want = f.want;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = __ldcg(&cand[i]);
                if (!(c.x > ninf && c.x >= lo)) continue;
                const unsigned long long key = px::cand_key(c);
                if ((key & mask) == want) atomicAdd(&f.hist[(int) ((key >> shift) & 255u)], 1);
            }
            __syncthreads();
            if (warp == 0) {
                int b[8], sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; sum += b[j]; }
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += v;
                }
                const int need = f.need, excl = incl - sum;
                if (excl < need && incl >= need) {
                    int a = excl, j = 0;
                    while (a + b[j] < need) a += b[j++];
                    f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                    f.need = need - a;
                }
            }
            mask |= 255ull << shift;
            __syncthreads();
        }
        const unsigned long long kth = f.want;
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo && px::cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kTopCand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    }
    const int n = total < kTopCand ? total : kTopCand;
    if (n > 0) {
        Q80Row<NB> cur, nxt;
        if (warp < n) q80_row_load<NB, PL>(head + (size_t) f.list[warp] * NB, lane, cur);
        for (int c = warp; c < n; c += 16) {
            if (c + 16 < n) q80_row_load<NB, PL>(head + (size_t) f.list[c + 16] * NB, lane, nxt);
            const float y = q80_row_dot<NB>(cur, xe, lane);
            if (lane == 0) f.ex[c] = y;
            cur = nxt;
        }
    }
    __syncthreads();
    if (tid < 2) out[tid] = 0.0f;
    if (tid < n) {
        const float v = f.ex[tid];
        const int r = f.list[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += f.ex[j] > v || (f.ex[j] == v && f.list[j] < r);
        if (rank < k) {
            reinterpret_cast<int*>(out)[2 + 2 * rank] = r;
            out[3 + 2 * rank] = v;
        }
    }
    for (int j = n + tid; j < k; j += 512) {
        reinterpret_cast<int*>(out)[2 + 2 * j] = -1;
        out[3 + 2 * j] = ninf;
    }
}

// ---- verify-window screened Q8_0 head (all rows approximate into y, top-64+ rescored with native_mmvq's bits)

constexpr int VHIST = 1024;          // bins per column of the tile-maximum histogram
constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
constexpr int VRESCORE = 512;        // threads of a rescoring block
constexpr int VLIST = 8 * VRESCORE;  // per-block list: two scan steps of 4 rows per thread
constexpr float VDELTA = 5.0f;       // safety margin below the keep-th largest 32-row tile maximum (matches px::kDelta)
constexpr int VKEEP = 64;            // the sampler's widest narrow list
constexpr int VMAXCOLS = kTopCols;   // up to 32 columns in one sweep of the 2-bit copy

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[VMAXCOLS][VHIST];
    float thr[VMAXCOLS];
    unsigned done_score;
};

template <int N_IN, int NC>
__global__ void __launch_bounds__(128) q80_screen_vscore_kernel(const uint4* __restrict__ wq,
                                                                const uint32_t* __restrict__ sc,
                                                                const px::X81* __restrict__ x, float* __restrict__ y,
                                                                int n_rows, VScratch* __restrict__ vs,
                                                                const int* __restrict__ col_from,
                                                                const int* __restrict__ keep_d) {
    constexpr int kNw4 = px::nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128 && NC >= 1 && NC <= 8, "rows of whole uint4 quarters");
    __shared__ __align__(16) int xi[NC][N_IN / 4];
    __shared__ float xs[NC][NB], xdd[NC][NB];
    __shared__ float red[4][NC][32];
    __shared__ bool last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_tiles = (int) px::tiles(n_rows);
    int tile = (int) blockIdx.x;
    uint4 w[NW];
    uint32_t s[NW];
    if (tile < n_tiles) {   // constant data: read before the wait
        const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = __ldcs(wq + base + (size_t) j * 32);
            s[j] = __ldcs(sc + base + (size_t) j * 32);
        }
    }
    pdl_wait();
    // no column's pick is used: every block leaves at once (no histogram entry, so the scratch stays clear)
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    for (int i = tid; i < NC * (N_IN / 4); i += 128) {
        const int c = i / (N_IN / 4), e = i % (N_IN / 4);
        xi[c][e] = reinterpret_cast<const int*>(x[c * NB + e / 8].qs)[e % 8];
    }
    for (int i = tid; i < NC * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        const int* q = reinterpret_cast<const int*>(x[c * NB + b].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[c * NB + b].ds);
        xdd[c][b] = d8;
        xs[c][b] = d8 * (float) sum;
    }
    __syncthreads();
    const float ninf = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
            const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int P = 0;
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const uint32_t v = ww[2 * h + q];
                        const int4 x0 = *reinterpret_cast<const int4*>(&xi[c][g * 8 + q * 4]);
                        P = DP4A((int) (v & 0x03030303u), x0.x, P);
                        P = DP4A((int) ((v >> 2) & 0x03030303u), x0.y, P);
                        P = DP4A((int) ((v >> 4) & 0x03030303u), x0.z, P);
                        P = DP4A((int) ((v >> 6) & 0x03030303u), x0.w, P);
                    }
                    acc[c] += sg * (xdd[c][g] * (float) P - 1.5f * xs[c][g]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) red[warp][c][lane] = acc[c];
        __syncthreads();
        const int row = tile * 32 + lane;
        for (int c = warp; c < NC; c += 4) {
            const float v = ((red[0][c][lane] + red[1][c][lane]) + red[2][c][lane]) + red[3][c][lane];
            if (row < n_rows) y[(size_t) c * n_rows + row] = v;
            float tm = row < n_rows ? v : ninf;
#pragma unroll
            for (int o = 16; o; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            if (lane == 0 && tm > ninf) {
                const int bin = min(VHIST - 1, max(0, (int) floorf(tm * VBIN) + VHIST / 2));
                atomicAdd(&vs->hist[c][bin], 1u);
            }
        }
        __syncthreads();
        const int nt = tile + (int) gridDim.x;
        if (nt < n_tiles) {
            const size_t base = ((size_t) nt * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                w[j] = __ldcs(wq + base + (size_t) j * 32);
                s[j] = __ldcs(sc + base + (size_t) j * 32);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned keep = (keep_d != nullptr && *(volatile const int*) keep_d > 0)
                              ? (unsigned) min(VKEEP, *(volatile const int*) keep_d)
                              : (unsigned) VKEEP;
    for (int c = warp; c < NC; c += 4) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (run + tot[i] >= keep) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= keep);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0) {
            const float delta = keep <= 1u ? VDELTA : 6.5f;
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - delta : ninf;
        }
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

// Wide verify-window score (9..32 columns in one sweep of the 2-bit copy): uses the same int8 m16n8k32 MMA group
// loop as q80_screen_score_cols_kernel (bitwise identical group order to DP4A) so 3-4 slot batch windows read the
// 2-bit copy once instead of falling back to the unscreened head.
template <int N_IN>
__global__ void __launch_bounds__(128) q80_screen_vscore_mma_kernel(const uint4* __restrict__ wq,
                                                                    const uint32_t* __restrict__ sc,
                                                                    const px::X81* __restrict__ x, float* __restrict__ y,
                                                                    int nc, int n_rows, VScratch* __restrict__ vs,
                                                                    const int* __restrict__ col_from,
                                                                    const int* __restrict__ keep_d) {
    constexpr int kNw4 = px::nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128, "rows of whole uint4 quarters");
    __shared__ __align__(16) float xs[NB][kTopCols], xdd[NB][kTopCols];
    __shared__ float red[4][kTopCols][32];
    __shared__ bool last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_tiles = (int) px::tiles(n_rows);
    int tile = (int) blockIdx.x;
    uint4 w[NW];
    uint32_t s[NW];
    if (tile < n_tiles) {
        const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = __ldcs(wq + base + (size_t) j * 32);
            s[j] = __ldcs(sc + base + (size_t) j * 32);
        }
    }
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= nc) return;
    for (int i = tid; i < nc * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        const int* q = reinterpret_cast<const int*>(x[c * NB + b].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[c * NB + b].ds);
        xdd[b][c] = d8;
        xs[b][c] = d8 * (float) sum;
    }
    for (int i = tid + nc * NB; i < kTopCols * NB; i += 128) {
        const int c = i / NB, b = i % NB;
        xdd[b][c] = 0.0f;
        xs[b][c] = 0.0f;
    }
    __syncthreads();
    const int r = lane >> 2, t = lane & 3;
    const float ninf = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        float acc[kTopGroups][4][2][2];
#pragma unroll
        for (int cg = 0; cg < kTopGroups; ++cg)
#pragma unroll
            for (int a4 = 0; a4 < 4; ++a4)
                for (int i = 0; i < 2; ++i) acc[cg][a4][i][0] = acc[cg][a4][i][1] = 0.0f;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const uint32_t wa = h ? w[j].z : w[j].x, wb = h ? w[j].w : w[j].y;
                uint32_t a[2][4];
                float sg[2][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int src = 16 * mi + 8 * i + r;
                        const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src), v1 = __shfl_sync(0xffffffffu, wb, src);
                        a[mi][i] = (v0 >> (2 * t)) & 0x03030303u;
                        a[mi][2 + i] = (v1 >> (2 * t)) & 0x03030303u;
                        const uint32_t sw = __shfl_sync(0xffffffffu, s[j], src);
                        sg[mi][i] = __half2float(__ushort_as_half((unsigned short) (h ? (sw >> 16) : (sw & 0xffff))));
                    }
#pragma unroll
                for (int cg = 0; cg < kTopGroups; ++cg) {
                    const int col = cg * 8 + r;
                    int bw0 = 0, bw1 = 0;
                    if (col < nc) {
                        const int* q = reinterpret_cast<const int*>(x[col * NB + g].qs);
                        bw0 = __ldg(q + t);
                        bw1 = __ldg(q + 4 + t);
                    }
                    const float2 dd = *reinterpret_cast<const float2*>(&xdd[g][cg * 8 + 2 * t]);
                    const float2 xx = *reinterpret_cast<const float2*>(&xs[g][cg * 8 + 2 * t]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                     : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(bw0), "r"(bw1));
                        acc[cg][mi * 2][0][0] += sg[mi][0] * (dd.x * (float) d0 - 1.5f * xx.x);
                        acc[cg][mi * 2][0][1] += sg[mi][0] * (dd.y * (float) d1 - 1.5f * xx.y);
                        acc[cg][mi * 2][1][0] += sg[mi][1] * (dd.x * (float) d2 - 1.5f * xx.x);
                        acc[cg][mi * 2][1][1] += sg[mi][1] * (dd.y * (float) d3 - 1.5f * xx.y);
                    }
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                    for (int cg = 0; cg < kTopGroups; ++cg)
                        red[warp][cg * 8 + 2 * t + cc][16 * mi + 8 * i + r] = acc[cg][mi * 2][i][cc];
        __syncthreads();
        const int row = tile * 32 + lane;
        for (int c = warp; c < nc; c += 4) {
            const float v = ((red[0][c][lane] + red[1][c][lane]) + red[2][c][lane]) + red[3][c][lane];
            if (row < n_rows) y[(size_t) c * n_rows + row] = v;
            float tm = row < n_rows ? v : ninf;
#pragma unroll
            for (int o = 16; o; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            if (lane == 0 && tm > ninf) {
                const int bin = min(VHIST - 1, max(0, (int) floorf(tm * VBIN) + VHIST / 2));
                atomicAdd(&vs->hist[c][bin], 1u);
            }
        }
        __syncthreads();
        const int nt = tile + (int) gridDim.x;
        if (nt < n_tiles) {
            const size_t base = ((size_t) nt * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                w[j] = __ldcs(wq + base + (size_t) j * 32);
                s[j] = __ldcs(sc + base + (size_t) j * 32);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned keep = (keep_d != nullptr && *(volatile const int*) keep_d > 0)
                              ? (unsigned) min(VKEEP, *(volatile const int*) keep_d)
                              : (unsigned) VKEEP;
    for (int c = warp; c < nc; c += 4) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (run + tot[i] >= keep) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= keep);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0) {
            const float delta = keep <= 1u ? VDELTA : 6.5f;
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - delta : ninf;
        }
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

template <int N_IN, bool PL>
__global__ void __launch_bounds__(VRESCORE) q80_screen_vrescore_kernel(const Q80B* __restrict__ head,
                                                                       const Q81B* __restrict__ x, float* __restrict__ y,
                                                                       int n_out, int ncols,
                                                                       const VScratch* __restrict__ vs,
                                                                       const int* __restrict__ col_from) {
    constexpr int NB = N_IN / 32;
    extern __shared__ __align__(16) int4 xe[];   // [ncols][NB * 4], then VLIST uint32 entries
    uint32_t* list = reinterpret_cast<uint32_t*>(xe + (size_t) ncols * NB * 4);
    __shared__ float thr[8];
    __shared__ unsigned count;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    for (int i = tid; i < ncols * NB * 4; i += blockDim.x) {
        const int col = i / (NB * 4), sub = i - col * (NB * 4);
        const Q81B* blk = x + (size_t) col * NB + sub / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (sub % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    if (tid < ncols) thr[tid] = __ldcg(&vs->thr[tid]);
    if (tid == 0) count = 0u;
    __syncthreads();
    const int n4 = n_out / 4;
    const int total = ncols * n4;
    constexpr int step = VRESCORE;
    for (int i0 = cf * n4 + (int) blockIdx.x * step; i0 < total; i0 += (int) gridDim.x * step) {
        const int i = i0 + tid;
        unsigned m = 0u;
        int col = 0, r4 = 0;
        if (i < total) {
            col = i / n4;
            r4 = i - col * n4;
            const float4 v = __ldcg(reinterpret_cast<const float4*>(y + (size_t) col * n_out) + r4);
            const float th = thr[col];
            m = (v.x >= th ? 1u : 0u) | (v.y >= th ? 2u : 0u) | (v.z >= th ? 4u : 0u) | (v.w >= th ? 8u : 0u);
        }
        const int cnt = __popc(m);
        int pre = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += u;
        }
        const int wtot = __shfl_sync(0xffffffffu, pre, 31);
        bool full = false;
        if (wtot > 0) {
            unsigned base = 0;
            if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
            base = __shfl_sync(0xffffffffu, base, 31);
            full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
            base += (unsigned) (pre - cnt);
            for (int b = 0; b < 4; ++b)
                if (m & (1u << b)) list[base++] = ((uint32_t) col << 24) | (uint32_t) (4 * r4 + b);
        }
        if (__syncthreads_or(full) || i0 + (int) gridDim.x * step >= total) {
            const unsigned n = count;
            if (n > 0) {
                Q80Row<NB> cur, nxt;
                if ((unsigned) warp < n) {
                    const uint32_t e0 = list[warp];
                    q80_row_load<NB, PL>(head + (size_t) (e0 & 0xffffffu) * NB, lane, cur);
                }
                for (unsigned c = (unsigned) warp; c < n; c += VRESCORE / 32) {
                    const uint32_t e = list[c];
                    if (c + (VRESCORE / 32) < n) {
                        const uint32_t en = list[c + (VRESCORE / 32)];
                        q80_row_load<NB, PL>(head + (size_t) (en & 0xffffffu) * NB, lane, nxt);
                    }
                    const int row = (int) (e & 0xffffffu), cc = (int) (e >> 24);
                    const float v = q80_row_dot<NB>(cur, xe + (size_t) cc * NB * 4, lane);
                    if (lane == 0) y[(size_t) cc * n_out + row] = v;
                    cur = nxt;
                }
            }
            __syncthreads();
            if (tid == 0) count = 0u;
            __syncthreads();
        }
    }
}

// Per-column rescore for wide windows (9..32 columns): blockIdx.y selects the column so each block holds only one
// column's xe[NB * 4] (~4 KiB) in shared memory.
template <int N_IN, bool PL>
__global__ void __launch_bounds__(VRESCORE) q80_screen_vrescore_col_kernel(const Q80B* __restrict__ head,
                                                                           const Q81B* __restrict__ x,
                                                                           float* __restrict__ y, int n_out,
                                                                           const VScratch* __restrict__ vs,
                                                                           const int* __restrict__ col_from) {
    constexpr int NB = N_IN / 32;
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ uint32_t list[VLIST];
    __shared__ unsigned count;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = (int) blockIdx.y;
    pdl_wait();
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (col < cf) return;
    const Q81B* xc = x + (size_t) col * NB;
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B* blk = xc + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    const float th = __ldcg(&vs->thr[col]);
    if (tid == 0) count = 0u;
    __syncthreads();
    float* yc = y + (size_t) col * n_out;
    const int n4 = n_out / 4;
    constexpr int step = VRESCORE;
    for (int i0 = (int) blockIdx.x * step; i0 < n4; i0 += (int) gridDim.x * step) {
        const int r4 = i0 + tid;
        unsigned m = 0u;
        if (r4 < n4) {
            const float4 v = __ldcg(reinterpret_cast<const float4*>(yc) + r4);
            m = (v.x >= th ? 1u : 0u) | (v.y >= th ? 2u : 0u) | (v.z >= th ? 4u : 0u) | (v.w >= th ? 8u : 0u);
        }
        const int cnt = __popc(m);
        int pre = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += u;
        }
        const int wtot = __shfl_sync(0xffffffffu, pre, 31);
        bool full = false;
        if (wtot > 0) {
            unsigned base = 0;
            if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
            base = __shfl_sync(0xffffffffu, base, 31);
            full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
            base += (unsigned) (pre - cnt);
            for (int b = 0; b < 4; ++b)
                if (m & (1u << b)) list[base++] = (uint32_t) (4 * r4 + b);
        }
        if (__syncthreads_or(full) || i0 + (int) gridDim.x * step >= n4) {
            const unsigned n = count;
            if (n > 0) {
                Q80Row<NB> cur, nxt;
                if ((unsigned) warp < n) q80_row_load<NB, PL>(head + (size_t) list[warp] * NB, lane, cur);
                for (unsigned c = (unsigned) warp; c < n; c += VRESCORE / 32) {
                    const uint32_t row = list[c];
                    if (c + (VRESCORE / 32) < n)
                        q80_row_load<NB, PL>(head + (size_t) list[c + (VRESCORE / 32)] * NB, lane, nxt);
                    const float v = q80_row_dot<NB>(cur, xe, lane);
                    if (lane == 0) yc[row] = v;
                    cur = nxt;
                }
            }
            __syncthreads();
            if (tid == 0) count = 0u;
            __syncthreads();
        }
    }
}

template <int N_IN>
size_t vrescore_smem(int ncols) {
    return (size_t) ncols * (N_IN / 32) * 4 * sizeof(int4) + VLIST * sizeof(uint32_t);
}

template <int N_IN>
int vscore_grid(int n_out) {
    static std::atomic<int> grid_max[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q80_screen_vscore_kernel<N_IN, 8>, 128, 0);
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        grid_max[dev].store(gm, std::memory_order_release);
    }
    const int tiles = (int) px::tiles(n_out);
    return tiles < gm ? tiles : gm;
}

template <int N_IN>
int vscore_mma_grid(int n_out) {
    static std::atomic<int> grid_max[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q80_screen_vscore_mma_kernel<N_IN>, 128, 0);
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        grid_max[dev].store(gm, std::memory_order_release);
    }
    const int tiles = (int) px::tiles(n_out);
    return tiles < gm ? tiles : gm;
}

template <int N_IN, int NC>
void launch_vscore(const void* screen, const void* x, float* y, int n_out, VScratch* vs, const int* col_from,
                   const int* keep_d, cudaStream_t s) {
    const unsigned grid = (unsigned) vscore_grid<N_IN>(n_out);
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_out, N_IN);
    launch_pdl(q80_screen_vscore_kernel<N_IN, NC>, dim3(grid), dim3(128), 0, s, wq, sc, (const px::X81*) x, y, n_out,
               vs, col_from, keep_d);
}

template <int N_IN, bool PL>
void launch_vhead(const void* screen, const void* head_q8_0, const void* x_q8_1, float* y, int n_out, int ncols,
                  void* scratch, cudaStream_t s, const int* col_from, const int* keep_d) {
    VScratch* vs = (VScratch*) scratch;
    static int sms[64] = {};
    static std::atomic<bool> ready[64];
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(mu);
        if (!ready[dev].load(std::memory_order_relaxed)) {
            cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
            const cudaError_t ae = cudaFuncSetAttribute(q80_screen_vrescore_kernel<N_IN, PL>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        (int) vrescore_smem<N_IN>(8));
            if (ae != cudaSuccess) {
                basalt::log::error("basalt", "q80_screen_vhead: %s", cudaGetErrorString(ae));
                std::exit(1);
            }
            if (sms[dev] <= 0) sms[dev] = 1;
            ready[dev].store(true, std::memory_order_release);
        }
    }
    if (ncols <= 8) {
        switch (ncols) {
            case 1: launch_vscore<N_IN, 1>(screen, x_q8_1, y, n_out, vs, col_from, keep_d, s); break;
            case 2: launch_vscore<N_IN, 2>(screen, x_q8_1, y, n_out, vs, col_from, keep_d, s); break;
            case 3: launch_vscore<N_IN, 3>(screen, x_q8_1, y, n_out, vs, col_from, keep_d, s); break;
            case 4: launch_vscore<N_IN, 4>(screen, x_q8_1, y, n_out, vs, col_from, keep_d, s); break;
            case 5: launch_vscore<N_IN, 5>(screen, x_q8_1, y, n_out, vs, col_from, keep_d, s); break;
            case 6: launch_vscore<N_IN, 6>(screen, x_q8_1, y, n_out, vs, col_from, keep_d, s); break;
            case 7: launch_vscore<N_IN, 7>(screen, x_q8_1, y, n_out, vs, col_from, keep_d, s); break;
            default: launch_vscore<N_IN, 8>(screen, x_q8_1, y, n_out, vs, col_from, keep_d, s); break;
        }
        launch_pdl(q80_screen_vrescore_kernel<N_IN, PL>, dim3((unsigned) sms[dev]), dim3(VRESCORE),
                   vrescore_smem<N_IN>(ncols), s, (const Q80B*) head_q8_0, (const Q81B*) x_q8_1, y, n_out, ncols,
                   (const VScratch*) vs, col_from);
    } else {
        const unsigned grid = (unsigned) vscore_mma_grid<N_IN>(n_out);
        const uint4* wq = (const uint4*) screen;
        const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_out, N_IN);
        launch_pdl(q80_screen_vscore_mma_kernel<N_IN>, dim3(grid), dim3(128), 0, s, wq, sc, (const px::X81*) x_q8_1, y,
                   ncols, n_out, vs, col_from, keep_d);
        const unsigned bpc = (unsigned) std::max(1, (sms[dev] * 2 + ncols - 1) / ncols);
        launch_pdl(q80_screen_vrescore_col_kernel<N_IN, PL>, dim3(bpc, (unsigned) ncols), dim3(VRESCORE), 0, s,
                   (const Q80B*) head_q8_0, (const Q81B*) x_q8_1, y, n_out, (const VScratch*) vs, col_from);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_planes(int n_in, bool planes, const char* what) {
    if (planes && n_in != 2048) {
        basalt::log::error("basalt", "%s: no planes for rows of %d values", what, n_in);
        std::exit(1);
    }
}

void check_width(int n_in, const char* what) {
    if (!q80_screen_supported(n_in)) {
        basalt::log::error("basalt", "%s: no screen for rows of %d values", what, n_in);
        std::exit(1);
    }
}

}  // namespace

bool q80_screen_supported(int n_in) noexcept { return n_in == 3072 || n_in == 2048; }

size_t q80_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t q80_screen_scratch_bytes(int64_t n_rows) { return px::scratch_bytes(n_rows); }

void q80_screen_pack(const void* head_q8_0, int n_in, int64_t n_rows, void* screen, void* stream, bool planes) {
    check_width(n_in, "q80_screen_pack");
    check_planes(n_in, planes, "q80_screen_pack");
    const cudaStream_t s = (cudaStream_t) stream;
    cudaMemsetAsync(screen, 0, px::bytes(n_rows, n_in), s);   // the last tile's rows past n_rows score as zeros
    const int64_t total = n_rows * (n_in / 32);
    const unsigned blocks = (unsigned) ((total + 127) / 128);
    const Q80B* h = (const Q80B*) head_q8_0;
    uint16_t* sc = px::scales(screen, n_rows, n_in);
    if (n_in == 2048 && planes)
        q80_screen_pack_kernel<2048, true><<<blocks, 128, 0, s>>>(h, n_rows, (uint4*) screen, sc);
    else if (n_in == 2048)
        q80_screen_pack_kernel<2048, false><<<blocks, 128, 0, s>>>(h, n_rows, (uint4*) screen, sc);
    else
        q80_screen_pack_kernel<3072, false><<<blocks, 128, 0, s>>>(h, n_rows, (uint4*) screen, sc);
    check("q80_screen_pack");
}

namespace {
template <int N_IN, bool PL>
void launch_top1(const void* screen, const void* head_q8_0, const void* x_q8_1, int64_t n_rows, void* scratch,
                 int32_t* out_id, cudaStream_t s, float* out_logit, float* out_prob) {
    const int tiles = (int) px::tiles(n_rows);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * px::kPer;
    launch_pdl(q80_screen_score_kernel<N_IN>, dim3((unsigned) tiles), dim3(128), 0, s, (const uint4*) screen,
               (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, N_IN), (const px::X81*) x_q8_1,
               (int) n_rows, cand, part);
    if (out_prob != nullptr)
        launch_pdl(q80_screen_final_kernel<N_IN, true, PL>, dim3(1), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, (const float2*) part, out_id, out_logit, out_prob);
    else
        launch_pdl(q80_screen_final_kernel<N_IN, false, PL>, dim3(1), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, (const float2*) part, out_id, out_logit, out_prob);
}

}  // namespace

void q80_screen_top1(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                     void* scratch, int32_t* out_id, void* stream, float* out_logit, float* out_prob, bool planes) {
    check_width(n_in, "q80_screen_top1");
    check_planes(n_in, planes, "q80_screen_top1");
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_in == 2048 && planes)
        launch_top1<2048, true>(screen, head_q8_0, x_q8_1, n_rows, scratch, out_id, s, out_logit, out_prob);
    else if (n_in == 2048)
        launch_top1<2048, false>(screen, head_q8_0, x_q8_1, n_rows, scratch, out_id, s, out_logit, out_prob);
    else
        launch_top1<3072, false>(screen, head_q8_0, x_q8_1, n_rows, scratch, out_id, s, out_logit, out_prob);
    check("q80_screen_top1");
}

size_t q80_screen_topk_scratch_bytes(int64_t n_rows, int ncols) {
    return (size_t) px::tiles(n_rows) * kTopPer * (size_t) ncols * sizeof(float2);
}

void q80_screen_topk(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows, int ncols,
                     int k, void* scratch, float* out, int stride, void* stream, bool planes) {
    check_width(n_in, "q80_screen_topk");
    check_planes(n_in, planes, "q80_screen_topk");
    if (ncols <= 0) return;
    if (k < 1 || k > kTopCand || stride < 2 + 2 * k) {
        basalt::log::error("basalt", "q80_screen_topk: %d candidates in rows of %d floats", k, stride);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t tiles = px::tiles(n_rows);
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
    float2* cand = (float2*) scratch;
    const size_t xb = (size_t) (n_in / 32) * sizeof(Q81B);
    for (int c0 = 0; c0 < ncols; c0 += kTopCols) {
        const int nc = std::min(kTopCols, ncols - c0);
        const px::X81* xc = (const px::X81*) ((const char*) x_q8_1 + (size_t) c0 * xb);
        float2* cc = cand + (size_t) c0 * tiles * kTopPer;
        if (n_in == 2048)
            launch_pdl(q80_screen_score_cols_kernel<2048>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, xc, nc,
                       (int) n_rows, tiles, cc);
        else
            launch_pdl(q80_screen_score_cols_kernel<3072>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, xc, nc,
                       (int) n_rows, tiles, cc);
    }
    if (n_in == 2048 && planes)
        launch_pdl(q80_screen_topk_kernel<2048, true>, dim3((unsigned) ncols), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, k, out, stride);
    else if (n_in == 2048)
        launch_pdl(q80_screen_topk_kernel<2048, false>, dim3((unsigned) ncols), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, k, out, stride);
    else
        launch_pdl(q80_screen_topk_kernel<3072, false>, dim3((unsigned) ncols), dim3(512), 0, s, (const Q80B*) head_q8_0,
                   (const Q81B*) x_q8_1, tiles, (const float2*) cand, k, out, stride);
    check("q80_screen_topk");
}

bool q80_screen_vhead_supported(int n_in, int n_out, int ncols) noexcept {
    return q80_screen_supported(n_in) && n_out > 0 && (n_out & 3) == 0 && n_out <= (1 << 24) && ncols >= 1 &&
           ncols <= VMAXCOLS;
}

size_t q80_screen_vhead_scratch_bytes() noexcept { return sizeof(VScratch); }

void q80_screen_vhead(const void* screen, const void* head_q8_0, const void* x_q8_1, float* y, int n_in, int n_out,
                      int ncols, void* scratch, void* stream, const int* col_from, const int* keep_d, bool planes) {
    if (!q80_screen_vhead_supported(n_in, n_out, ncols) || !screen || !head_q8_0 || !x_q8_1 || !y || !scratch) {
        basalt::log::error("basalt", "q80_screen_vhead: unsupported shape (n_in %d, n_out %d, ncols %d)", n_in, n_out,
                           ncols);
        std::exit(1);
    }
    check_planes(n_in, planes, "q80_screen_vhead");
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_in == 2048 && planes)
        launch_vhead<2048, true>(screen, head_q8_0, x_q8_1, y, n_out, ncols, scratch, s, col_from, keep_d);
    else if (n_in == 2048)
        launch_vhead<2048, false>(screen, head_q8_0, x_q8_1, y, n_out, ncols, scratch, s, col_from, keep_d);
    else
        launch_vhead<3072, false>(screen, head_q8_0, x_q8_1, y, n_out, ncols, scratch, s, col_from, keep_d);
    check("q80_screen_vhead");
}

}  // namespace basalt::kernels
