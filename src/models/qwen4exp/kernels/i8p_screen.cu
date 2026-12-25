// src/models/qwen4exp/kernels/i8p_screen.cu - see include/basalt/models/qwen4exp/kernels/i8p_screen.hpp.
//
// Four launches: the columns in the copy's units (i8p_sweep_x), the sweep of the copy (i8p_sweep), a threshold a column from
// a few rows scored exactly (i8p_seed), the rows whose upper edge reaches it scored exactly (i8p_pick).
//
// The copy is laid out for the tensor cores: a tile is 16 rows, and a lane's 16 bytes are its own fragments (rows r and
// r + 8 of the tile, r = lane / 4) of four steps of an m16n8k32 product, two bits a code, unpacked by a shift and a mask.
// A warp takes a tile at a time over all 2048 positions, the sums stay integers to the end of the row, and the next 2 KB
// are loaded while these are multiplied.
#include "basalt/models/qwen4exp/kernels/i8p_screen.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "i8p_row.cuh"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int kIn = i8p::kIn;
constexpr int kRows = 16;                 // rows a tile
constexpr int kQuads = kIn / 128;         // a tile's 512-byte pieces, four product steps each
constexpr int kSteps = kIn / 32;          // steps of a row
constexpr int kAhead = 4;                 // pieces in flight a warp
constexpr int kFit = 64;                  // blocks of the pass over the rows' spread
constexpr int kFitStep = 8;               // every eighth row
constexpr float kErrFloor = 0.08f;        // below every row's mean square error (Qwen4's head: 0.09 and up; a Gaussian's two bits: 0.12)
constexpr float kSpare = 0.2f;            // of a margin, that every row scored exactly must leave
constexpr int kFar = 5;                   // positions a row whose error is kept
constexpr int kSeedCap = 256, kSeedHist = 1024;
constexpr float kSeedBins = 8.0f;         // bins a logit
constexpr int kStepTiles = 64, kPickCap = 2048;
constexpr unsigned kWholeLoad = 1u << 16; // eight columns' rows near their thresholds: the pick reads the whole head for them

// The copy: the codes, a record a row, the positions' mean and spread.
struct Rec {      // the logit's scales of mu . x, of u . x' and of the error's sigma; the far positions: fp16 error, position
    float mean, code, err;
    uint32_t far[kFar];
};
static_assert(sizeof(Rec) == 32, "a record is read as two 16-byte words");
struct Spread {
    float mu, d;
};
size_t codes_bytes(int64_t n) { return (size_t) n * (kIn / 4); }
struct Copy {
    uint4* w;
    Rec* rec;
    Spread* sp;
};
Copy copy_of(const void* screen, int64_t n) {
    uint8_t* p = static_cast<uint8_t*>(const_cast<void*>(screen));
    Copy c;
    c.w = reinterpret_cast<uint4*>(p);
    c.rec = reinterpret_cast<Rec*>(p + codes_bytes(n));
    c.sp = reinterpret_cast<Spread*>(p + codes_bytes(n) + (size_t) n * sizeof(Rec));
    return c;
}

struct Col {      // a column's terms: the logit is rec.mean mean + rec.code (off + mul sum u x'), its edges -+ rec.err err
    float mean, off, mul, err;
};
struct Scratch {   // then the tiles' largest upper edges, [kI8pScreenCols][tiles]
    alignas(16) uint2 x[kI8pScreenCols / 8][kSteps][32];   // eight columns' codes f, by the fragments of a step's lanes
    alignas(16) Col col[kI8pScreenCols];
    int bad[kI8pScreenCols];                   // a column without a finite scale: every row exact
    float thr[kI8pScreenCols];
    int screened;                              // 0: every row is scored exactly (k 0, a scored row near its edge, or too many rows)
    int near, fell;                            // a scored row of this window came near its edge; how many windows before it had one
    unsigned load[kI8pScreenCols / 8];         // the share of the head eight columns are expected to have scored (kWholeLoad: all)
};
__host__ __device__ __forceinline__ float* tile_edges(const Scratch* sc) {
    return reinterpret_cast<float*>(const_cast<Scratch*>(sc) + 1);
}

__device__ __forceinline__ void load_codes(const uint8_t* row, int lane, uint32_t (&q)[2][8]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int blk = lane + 32 * i;
        i8p::Block b;
        b.nib = *reinterpret_cast<const uint4*>(row + i8p::nib_at(blk));
        b.top = *reinterpret_cast<const uint2*>(row + i8p::top_at(blk));
        b.low = *reinterpret_cast<const uint2*>(row + i8p::low_at(blk));
        i8p::codes(b, q[i]);
    }
}
__device__ __forceinline__ int code(const uint32_t (&q)[2][8], int i, int j) {
    return (int) (int8_t) ((q[i][j >> 2] >> (8 * (j & 3))) & 0xffu);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// the row's root mean square code (an exact sum)
__device__ __forceinline__ float row_rms(const uint32_t (&q)[2][8]) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int w = 0; w < 8; ++w) s = __dp4a((int) q[i][w], (int) q[i][w], s);
    return sqrtf((float) __reduce_add_sync(0xffffffffu, s) / (float) kIn);
}

// ---- packing: a block's share of the rows' sums and squares at each position (sum[block][k])
__global__ void __launch_bounds__(32) i8p_spread_rows_kernel(const uint8_t* __restrict__ w, int64_t n, float2* __restrict__ sum) {
    __shared__ float2 acc[kIn];
    const int lane = threadIdx.x;
    for (int k = lane; k < kIn; k += 32) acc[k] = make_float2(0.0f, 0.0f);
    __syncthreads();
    const int64_t picks = (n + kFitStep - 1) / kFitStep;
    for (int64_t p = blockIdx.x; p < picks; p += gridDim.x) {
        uint32_t q[2][8];
        load_codes(w + p * kFitStep * i8p::kRowBytes, lane, q);
        const float g = row_rms(q);
        if (!(g > 0.0f)) continue;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 32; ++j) {
                const float c = (float) code(q, i, j) / g;
                float2& a = acc[(lane + 32 * i) * 32 + j];
                a.x += c;
                a.y += c * c;
            }
    }
    __syncthreads();
    for (int k = lane; k < kIn; k += 32) sum[(size_t) blockIdx.x * kIn + k] = acc[k];
}
__global__ void i8p_spread_kernel(const float2* __restrict__ sum, int blocks, int64_t n, Spread* __restrict__ sp) {
    const int k = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= kIn) return;
    double s = 0.0, s2 = 0.0;
    for (int b = 0; b < blocks; ++b) {   // in the blocks' order: the same copy at every start
        const float2 a = sum[(size_t) b * kIn + k];
        s += a.x;
        s2 += a.y;
    }
    const double m = (double) ((n + kFitStep - 1) / kFitStep), mu = s / m, var = s2 / m - mu * mu;
    sp[k] = Spread{(float) mu, var > 1e-6 ? (float) sqrt(var) : 1e-3f};
}

// a warp a row
__global__ void __launch_bounds__(256) i8p_copy_pack_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                          int64_t n, const Spread* __restrict__ sp, uint4* __restrict__ out,
                                                          Rec* __restrict__ rec) {
    __shared__ Spread s[kIn];
    __shared__ uint8_t u[8][kIn];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < kIn; k += 256) s[k] = sp[k];
    __syncthreads();
    const int64_t r = (int64_t) blockIdx.x * 8 + warp;
    if (r >= n) return;
    uint32_t q[2][8];
    load_codes(w + r * i8p::kRowBytes, lane, q);
    const float g = row_rms(q), inv = g > 0.0f ? 1.0f / g : 0.0f;
    auto at = [&](int v) { return (lane + (v & 32)) * 32 + (v & 31); };   // the lane's 64 values -> positions
    float c[64];
    float cc = 0.0f;
#pragma unroll
    for (int v = 0; v < 64; ++v) {   // the codes in their positions' units
        const Spread p = s[at(v)];
        c[v] = ((float) code(q, v >> 5, v & 31) * inv - p.mu) / p.d;
        cc += c[v] * c[v];
    }
    const float step = sqrtf(warp_sum(cc) / (float) kIn), sinv = step > 0.0f ? 1.0f / step : 0.0f;
#pragma unroll
    for (int v = 0; v < 64; ++v) u[warp][at(v)] = (uint8_t) min(3, max(0, (int) floorf(c[v] * sinv + 2.0f)));
    auto level = [&](int v) { return (float) u[warp][at(v)] - 1.5f; };
    // m: the scale that leaves c - m u at a right angle to c, over the positions not kept apart
    uint64_t apart = 0u;
    auto scale = [&]() {
        float a = 0.0f, b = 0.0f;
        for (int v = 0; v < 64; ++v)
            if (!((apart >> v) & 1u)) { a += c[v] * c[v]; b += c[v] * level(v); }
        a = warp_sum(a);
        b = warp_sum(b);
        return b > 0.0f ? a / b : 0.0f;
    };
    float m = scale();
    int owner[kFar], value[kFar];
#pragma unroll
    for (int f = 0; f < kFar; ++f) {   // the farthest positions, one after the other
        float best = -1.0f;
        int bv = 0;
        for (int v = 0; v < 64; ++v) {
            const float e = fabsf(c[v] - m * level(v));
            if (!((apart >> v) & 1u) && e > best) { best = e; bv = v; }
        }
        float top = best;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        owner[f] = __ffs((int) __ballot_sync(0xffffffffu, best == top)) - 1;
        value[f] = bv;
        if (lane == owner[f]) apart |= (uint64_t) 1u << bv;
    }
    m = scale();
    float ee = 0.0f;
    for (int v = 0; v < 64; ++v)
        if (!((apart >> v) & 1u)) { const float e = c[v] - m * level(v); ee += e * e; }
    ee = warp_sum(ee);
    const float a = sw[r] * g;
    Rec rc;
    rc.mean = a;
    rc.code = a * m;
    rc.err = a * sqrtf(ee / (float) kIn);
#pragma unroll
    for (int f = 0; f < kFar; ++f) {
        const int v = value[f];
        const uint32_t e = (uint32_t) __half_as_ushort(__float2half(c[v] - m * level(v))) << 16 | (uint32_t) at(v);
        rc.far[f] = __shfl_sync(0xffffffffu, e, owner[f]);
    }
    if (lane == 0) rec[r] = rc;
    __syncwarp();
    // the tile's fragments: word half of piece i, lane 4 (r % 8) + t, for row r of the tile
    const int64_t tile = r / kRows;
    const int rr = (int) (r % kRows);
    for (int o = lane; o < kQuads * 8; o += 32) {
        const int i = o >> 3, t = (o >> 1) & 3, half = o & 1;
        uint32_t v = 0u;
        for (int st = 0; st < 4; ++st)
            for (int b = 0; b < 4; ++b) v |= (uint32_t) u[warp][(4 * i + st) * 32 + 16 * half + 4 * t + b] << (8 * b + 2 * st);
        uint32_t* d = reinterpret_cast<uint32_t*>(out + (tile * kQuads + i) * 32 + (rr & 7) * 4 + t);
        d[2 * half + (rr >> 3)] = v;
    }
}

// ---- the window's columns in the copy's units, a block a column
__global__ void __launch_bounds__(256) i8p_sweep_x_kernel(const int8_t* x, const float* xs, const Spread* __restrict__ sp,
                                                       float sigmas, const int* k, bool first, Scratch* __restrict__ out) {
    constexpr int V = kIn / 256;   // values a thread
    __shared__ float4 red[8];
    pdl_wait();
    const int c = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, k0 = tid * V;
    if (tid == 0) {
        if (c % 8 == 0) out->load[c / 8] = 0u;
        if (first && c == 0) {
            out->fell += out->near;
            out->near = 0;
            out->screened = *k != 0;
        }
    }
    if (*k == 0) return;   // the screen has nothing to do
    const int8_t* xc = x + (size_t) c * kIn + k0;
    float f[V];
    float amax = 0.0f, mean = 0.0f, ff = 0.0f;
#pragma unroll
    for (int j = 0; j < V; ++j) {
        const Spread p = sp[k0 + j];
        const float v = (float) xc[j];
        f[j] = p.d * v;
        amax = fmaxf(amax, fabsf(f[j]));
        mean += p.mu * v;
        ff += f[j] * f[j];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    mean = warp_sum(mean);
    ff = warp_sum(ff);
    if (lane == 0) red[warp] = make_float4(amax, mean, ff, 0.0f);
    __syncthreads();
    amax = mean = ff = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = red[i];
        amax = fmaxf(amax, v.x);
        mean += v.y;
        ff += v.z;
    }
    __syncthreads();
    const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    uint32_t w[V / 4];
    int sum = 0;
    float ee = 0.0f;
#pragma unroll
    for (int i = 0; i < V / 4; ++i) {
        w[i] = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float v = f[4 * i + b];
            const int q = max(-127, min(127, __float2int_rn(v * inv)));
            const float e = v - s * (float) q;
            w[i] |= (uint32_t) (uint8_t) q << (8 * b);
            sum += q;
            ee += e * e;
        }
    }
#pragma unroll
    for (int i = 0; i < V / 4; ++i) {
        const int k = k0 + 4 * i, kk = k & 31;
        reinterpret_cast<uint32_t*>(&out->x[c >> 3][k >> 5][4 * (c & 7) + ((kk & 15) >> 2)])[kk >> 4] = w[i];
    }
    sum = __reduce_add_sync(0xffffffffu, sum);
    ee = warp_sum(ee);
    if (lane == 0) red[warp] = make_float4((float) sum, ee, 0.0f, 0.0f);
    __syncthreads();
    if (tid != 0) return;
    float total = 0.0f;
    ee = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { total += red[i].x; ee += red[i].y; }
    const float sx = xs[c];
    if (sigmas < 0.0f) sigmas = i8p_screen_sigmas(*k);
    out->col[c] = Col{sx * mean, -1.5f * sx * s * total, sx * s, sigmas * sx * sqrtf(ff + ee / kErrFloor)};
    out->bad[c] = (__float_as_uint(sx) & 0x7f800000u) == 0x7f800000u;
}

__device__ __forceinline__ void mma_u8s8(int (&c)[4], const uint32_t (&a)[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// ---- the sweep: every row's upper edge into y and every tile's largest of them.  A block holds G groups of eight columns
// (their codes fill its shared memory: 99 KB at most on the N1X) and W warps.  More columns than that: `tiles_c` blocks side
// by side walk the same rows, so the copy still leaves the memory once and the others find it in the L2.
template <int G, int W>
__global__ void __launch_bounds__(W * 32) i8p_sweep_kernel(const uint4* __restrict__ w, const Rec* __restrict__ rec,
                                                        const Scratch* sc, float* __restrict__ y, float* __restrict__ edge,
                                                        int n_out, int cols, int tiles_c, const int* k) {
    extern __shared__ __align__(16) uint2 sx[];   // [G][kSteps][32]
    __shared__ __align__(16) Col col[G * 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, t = lane & 3;
    const int tiles = n_out / kRows, stride = gridDim.x / tiles_c * W;
    const int cg = blockIdx.x % tiles_c, c0 = cg * G * 8, nc = min(cols - c0, G * 8);
    int tile = blockIdx.x / tiles_c * W + warp;
    uint4 p[kAhead];
    if (tile < tiles)   // constant: read before the wait
#pragma unroll
        for (int j = 0; j < kAhead; ++j) p[j] = __ldcs(w + ((size_t) tile * kQuads + j) * 32 + lane);
    pdl_wait();
    if (*k == 0) return;   // i8p_head behind the pick scores every row
    for (int i = tid; i < G * kSteps * 32 / 2; i += W * 32)
        reinterpret_cast<uint4*>(sx)[i] = reinterpret_cast<const uint4*>(&sc->x[cg * G][0][0])[i];
    for (int c = tid; c < G * 8; c += W * 32) col[c] = c < nc ? sc->col[c0 + c] : Col{};
    y += (size_t) c0 * n_out;
    edge += (size_t) c0 * tiles;
    __syncthreads();
    for (; tile < tiles; tile += stride) {
        const int row = tile * kRows + r, next = tile + stride;
        float4 rc[2];
        uint4 far[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rc[h] = __ldcs(reinterpret_cast<const float4*>(rec + row + 8 * h));
            far[h] = __ldcs(reinterpret_cast<const uint4*>(rec + row + 8 * h) + 1);
        }
        int acc[G][4] = {};
#pragma unroll 1
        for (int i4 = 0; i4 < kQuads; i4 += kAhead) {
            const bool same = i4 + kAhead < kQuads, more = same || next < tiles;
            const uint4* src = w + (same ? (size_t) tile * kQuads + i4 + kAhead : (size_t) next * kQuads) * 32 + lane;
            const uint2* xb = sx + i4 * 4 * 32 + lane;
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                const uint4 v = p[j];
                if (more) p[j] = __ldcs(src + j * 32);
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const uint32_t a[4] = {(v.x >> (2 * st)) & 0x03030303u, (v.y >> (2 * st)) & 0x03030303u,
                                           (v.z >> (2 * st)) & 0x03030303u, (v.w >> (2 * st)) & 0x03030303u};
#pragma unroll
                    for (int g = 0; g < G; ++g) mma_u8s8(acc[g], a, xb[(g * kSteps + 4 * j + st) * 32]);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const int c = 8 * g + 2 * t + cc;
                const float4 q = *reinterpret_cast<const float4*>(&col[c]);
                float top = __int_as_float(0xff800000);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t fw[kFar] = {__float_as_uint(rc[h].w), far[h].x, far[h].y, far[h].z, far[h].w};
                    float e = 0.0f;   // the far positions' errors times the column's codes there
#pragma unroll
                    for (int f = 0; f < kFar; ++f) {
                        const int k0 = (int) (fw[f] & 0xffffu);
                        const int8_t* xf = reinterpret_cast<const int8_t*>(
                            sx + (g * kSteps + (k0 >> 5)) * 32 + 4 * (2 * t + cc) + ((k0 & 15) >> 2));
                        e = fmaf(__half2float(__ushort_as_half((unsigned short) (fw[f] >> 16))),
                                 (float) xf[((k0 >> 4) & 1) * 4 + (k0 & 3)], e);
                    }
                    const float v = rc[h].x * (q.x + q.z * e) + rc[h].y * (q.y + q.z * (float) acc[g][2 * h + cc]) +
                                    rc[h].z * q.w;
                    if (c < nc) y[(size_t) c * n_out + row + 8 * h] = v;
                    top = fmaxf(top, v);
                }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
                if (r == 0 && c < nc) edge[(size_t) c * tiles + tile] = top;
            }
    }
}

// ---- a column's threshold, a block a column: the tiles of the largest upper edges, a few more than the K asked for, each
// give the row of theirs, and those rows are scored exactly.  They are different rows, so the K-th largest of their logits
// is at or below the K-th largest of the column: a bound that holds whatever the copy says.
// Their logits take the place of their edges in y: whichever of them the threshold came from is never behind another row's.
// A row's logit within a fifth of the margin of its edge says that the margin does not fit this window: every row then.
__device__ __forceinline__ bool near_edge(float edge, float v, float row_err, float col_err) {
    return edge != v && edge - v < kSpare * row_err * col_err;   // (equal: a seed's logit, checked where it was written)
}
__global__ void __launch_bounds__(256) i8p_seed_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                       const Rec* __restrict__ rec, const int8_t* x, const float* xs, float* y, const float* edge,
                                                       int n_out, const int* k, Scratch* sc) {
    __shared__ __align__(16) int4 sx[kCols][2][i8p::kBlocks];
    __shared__ unsigned hist[kSeedHist];
    __shared__ int list[kSeedCap];
    __shared__ float ex[kSeedCap];
    __shared__ int cnt, cut;
    __shared__ float kth;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x, tiles = n_out / kRows;
    const float ninf = __int_as_float(0xff800000);
    pdl_wait();
    const int keep = min(*k, kI8pKeepMax);
    if (keep == 0) return;
    if (sc->bad[c]) {
        if (tid == 0) { sc->thr[c] = ninf; atomicAdd(&sc->load[c / 8], kWholeLoad); }
        return;
    }
    const unsigned want = (unsigned) min(2 * keep + 6, tiles);
    edge += (size_t) c * tiles;
    y += (size_t) c * n_out;
    load_x<1>(x + (size_t) c * kIn, sx);
    for (int i = tid; i < kSeedHist; i += 256) hist[i] = 0u;
    if (tid == 0) cnt = cut = 0;
    __syncthreads();
    auto bin_of = [](float v) {
        return min(kSeedHist - 1, max(0, (int) floorf(fminf(fmaxf(v, -1000.0f), 1000.0f) * kSeedBins) + kSeedHist / 2));
    };
    for (int i = tid; i < tiles; i += 256) atomicAdd(&hist[bin_of(edge[i])], 1u);
    __syncthreads();
    if (warp == 0) {   // the highest bin with `want` tiles in it and above
        unsigned run = 0, row_v = 0;
        int rw = -1;
        for (int i = kSeedHist / 32 - 1; i >= 0 && rw < 0; --i) {
            const unsigned v = hist[i * 32 + lane], tot = __reduce_add_sync(0xffffffffu, v);
            if (run + tot >= want) { rw = i; row_v = v; }
            else run += tot;
        }
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            if (lane == 0) cut = rw * 32 + 31 - __clz((int) m);
        }
    }
    __syncthreads();
    for (int i = tid; i < tiles; i += 256)
        if (bin_of(edge[i]) >= cut) {
            const int at = atomicAdd(&cnt, 1);
            if (at < kSeedCap) list[at] = i;
        }
    __syncthreads();
    const int n0 = cnt, n = min(n0, kSeedCap);
    if (tid < n) {   // the tile's row
        const int row0 = list[tid] * kRows;
        float best = ninf;
        int br = 0;
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            const float v = y[row0 + j];
            if (v > best) { best = v; br = j; }
        }
        list[tid] = row0 + br;
    }
    __syncthreads();
    i8p::Block cur[2], nxt[2];
    if (warp < n) load_row<true, false>(w + (size_t) list[warp] * i8p::kRowBytes, lane, cur);
    for (int i = warp; i < n; i += 8) {
        if (i + 8 < n) load_row<true, false>(w + (size_t) list[i + 8] * i8p::kRowBytes, lane, nxt);
        int s[1];
        row_sums<1>(cur, sx, lane, s);
        if (lane == 0) ex[i] = i8_value(s[0], xs[c], __ldg(sw + list[i]));
        cur[0] = nxt[0];
        cur[1] = nxt[1];
    }
    __syncthreads();
    if (n < keep) {
        if (tid == 0) { sc->thr[c] = ninf; atomicAdd(&sc->load[c / 8], kWholeLoad); }
        return;
    }
    if (tid < n) {
        const float v = ex[tid];
        const int row = list[tid];
        if (near_edge(y[row], v, __ldg(&rec[row].err), sc->col[c].err)) sc->near = 1, sc->screened = 0;
        y[row] = v;
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += ex[j] > v || (ex[j] == v && j < tid);
        if (rank == keep - 1) {
            sc->thr[c] = v;
            kth = v;
        }
    }
    // how many rows that leaves for the exact pass, from the tiles that hold one (rows independent of each other)
    __syncthreads();
    int open = 0;
    for (int i = tid; i < tiles; i += 256) open += !(edge[i] < kth);
    if (open > 0) atomicAdd(&cnt, open);
    __syncthreads();
    if (tid == 0) {
        const float none = 1.0f - (float) (cnt - n0) / (float) tiles;
        atomicAdd(&sc->load[c / 8], (unsigned) ((1.0f - powf(fmaxf(none, 0.0f), 1.0f / kRows)) * (float) kWholeLoad));
    }
}

// ---- the exact pass: the (row, column) pairs whose upper edge reaches the column's threshold, a warp a row.  A block takes
// 1,024 rows at a time and opens only the tiles whose largest edge does; its list holds a step's rows whole.
// blockIdx.y: eight columns; NC: the most of them in use.
template <int NC>
__global__ void __launch_bounds__(256) i8p_pick_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                       const Rec* __restrict__ rec, const int8_t* x, const float* xs, float* y, const float* edge, int n_out,
                                                       int cols, const int* k, Scratch* sc) {
    __shared__ __align__(16) int4 sx[kCols][2][i8p::kBlocks];
    __shared__ float sa[kCols];
    __shared__ uint32_t list[kPickCap], open[kStepTiles];
    __shared__ int cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c0 = blockIdx.y * kCols, nc = min(cols - c0, NC);
    const int tiles = n_out / kRows, steps = (tiles + kStepTiles - 1) / kStepTiles;
    pdl_wait();
    if (*k == 0) return;
    if (cols > kCols) {   // more than the whole head once over in the groups of eight together: the whole head, which reads it once
        unsigned load = 0u;
#pragma unroll
        for (int g = 0; g < kI8pScreenCols / 8; ++g)
            if (g < (cols + kCols - 1) / kCols) load += min(sc->load[g], kWholeLoad);
        if (load > kWholeLoad) {
            if (tid == 0) sc->screened = 0;
            return;
        }
    }
    x += (size_t) c0 * kIn;
    y += (size_t) c0 * n_out;
    edge += (size_t) c0 * tiles;
    for (int i = tid; i < NC * 2 * i8p::kBlocks; i += 256) {
        const int j = i / (2 * i8p::kBlocks), h = (i / i8p::kBlocks) % 2, b = i % i8p::kBlocks;
        sx[j][h][b] = j < nc ? *reinterpret_cast<const int4*>(x + (size_t) j * kIn + 32 * b + 16 * h) : make_int4(0, 0, 0, 0);
    }
    if (tid < kCols) sa[tid] = tid < nc ? xs[c0 + tid] : 0.0f;
    if (tid < kStepTiles) open[tid] = 0u;
    if (tid == 0) cnt = 0;
    float thr[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) thr[j] = j < nc ? sc->thr[c0 + j] : __int_as_float(0x7f800000);
    __syncthreads();
    for (int st = blockIdx.x; st < steps; st += gridDim.x) {
        const int tile0 = st * kStepTiles, i0 = tid % kStepTiles, q = tid / kStepTiles;
        uint32_t m = 0u;
        if (tile0 + i0 < tiles)
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (j % 4 == q && j < nc && !(edge[(size_t) j * tiles + tile0 + i0] < thr[j])) m |= 1u << j;   // NaN: open
        if (m != 0u) atomicOr(&open[i0], m);
        if (__syncthreads_or(m != 0u)) {
            for (int i = tid; i < kStepTiles * kRows; i += 256) {
                const uint32_t o = open[i / kRows];
                if (o == 0u) continue;
                const int row = tile0 * kRows + i;
                uint32_t rm = 0u;
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    if (((o >> j) & 1u) && !(y[(size_t) j * n_out + row] < thr[j])) rm |= 1u << j;
                if (rm != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) row | rm << 24;
            }
            __syncthreads();
            if (tid < kStepTiles) open[tid] = 0u;
        }
        const int n = cnt;
        __syncthreads();
        if (n <= kPickCap - kStepTiles * kRows && st + (int) gridDim.x < steps) continue;   // room for another step
        i8p::Block cur[2], nxt[2];
        if (warp < n) load_row<true, false>(w + (size_t) (list[warp] & 0xffffffu) * i8p::kRowBytes, lane, cur);
        for (int i = warp; i < n; i += 8) {
            if (i + 8 < n) load_row<true, false>(w + (size_t) (list[i + 8] & 0xffffffu) * i8p::kRowBytes, lane, nxt);
            int s[NC];
            row_sums<NC>(cur, sx, lane, s);
            const uint32_t e = list[i];
            const int row = (int) (e & 0xffffffu);
            const float swr = __ldg(sw + row), er = __ldg(&rec[row].err);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j && ((e >> (24 + j)) & 1u)) {
                    float* d = y + (size_t) j * n_out + row;
                    const float v = i8_value(s[j], sa[j], swr);
                    if (near_edge(*d, v, er, sc->col[c0 + j].err)) sc->near = 1, sc->screened = 0;
                    *d = v;
                }
            cur[0] = nxt[0];
            cur[1] = nxt[1];
        }
        __syncthreads();
        if (tid == 0) cnt = 0;
        __syncthreads();
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void need(bool ok, const char* who, int n_in, int n_out, int ncols) {
    if (!ok) {
        basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ncols %d)", who, n_in, n_out, ncols);
        std::exit(1);
    }
}

// a kernel's resident blocks on this device, its shared memory opted in once
template <class F>
int resident(std::atomic<int> (&wave)[64], F* kernel, int threads, size_t smem) {
    const int dev = opt_in_device("i8p screen");
    int grid = wave[dev].load(std::memory_order_acquire);
    if (grid == 0) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (smem > 0)
            opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "i8p screen");
        int sms = 0, per = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        opt_in_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, threads, smem), "i8p screen");
        grid = std::max(sms, 1) * std::max(per, 1);
        wave[dev].store(grid, std::memory_order_release);
    }
    return grid;
}

// one wave: as many blocks for every tile of columns
template <int G, int W>
void launch_sweep(const Copy& cp, const Scratch* sc, float* y, int n_out, int nc, const int* k, cudaStream_t s) {
    static std::atomic<int> wave[64];
    constexpr size_t smem = (size_t) G * kSteps * 32 * sizeof(uint2);
    const int tiles_c = (nc + G * 8 - 1) / (G * 8);
    const int grid = std::min(std::max(resident(wave, i8p_sweep_kernel<G, W>, W * 32, smem) / tiles_c, 1),
                              (n_out / kRows + W - 1) / W) * tiles_c;
    launch_pdl(i8p_sweep_kernel<G, W>, dim3((unsigned) grid), dim3(W * 32), smem, s, (const uint4*) cp.w, (const Rec*) cp.rec,
               sc, y, tile_edges(sc), n_out, nc, tiles_c, k);
}

void sweep(const Copy& cp, int n_out, const int8_t* codes, const float* scales, int nc, float sigmas, float* y, const int* k,
           bool first, Scratch* sc, cudaStream_t s) {
    launch_pdl(i8p_sweep_x_kernel, dim3((unsigned) nc), dim3(256), 0, s, codes, scales, (const Spread*) cp.sp, sigmas, k, first, sc);
    switch ((nc + 7) / 8) {
        case 1: launch_sweep<1, 8>(cp, sc, y, n_out, nc, k, s); break;
        case 2: launch_sweep<2, 8>(cp, sc, y, n_out, nc, k, s); break;
        case 3:
        case 5:
        case 6: launch_sweep<3, 8>(cp, sc, y, n_out, nc, k, s); break;
        default: launch_sweep<4, 16>(cp, sc, y, n_out, nc, k, s); break;
    }
}

template <int NC>
void launch_pick(const uint8_t* w, const float* sw, const Rec* rec, const int8_t* codes, const float* scales, int nc, float* y,
                 int n_out, const int* k, Scratch* sc, cudaStream_t s) {
    static std::atomic<int> wave[64];
    const int groups = (nc + kCols - 1) / kCols, steps = (n_out / kRows + kStepTiles - 1) / kStepTiles;
    const int grid = std::min(std::max(resident(wave, i8p_pick_kernel<NC>, 256, 0) / groups, 1), steps);
    launch_pdl(i8p_pick_kernel<NC>, dim3((unsigned) grid, (unsigned) groups), dim3(256), 0, s, w, sw, rec, codes, scales, y,
               (const float*) tile_edges(sc), n_out, nc, k, sc);
}

struct Act {
    const int8_t* codes;
    const float* scales;
};
Act act_of(const void* x_key, int n_in, int ncols) {
    const void* p = w8a8_act(x_key, n_in, ncols);
    return Act{static_cast<const int8_t*>(p), basalt::prefill::i8::plane_scales(const_cast<void*>(p), ncols, n_in)};
}

}  // namespace

// (the packing's sums stand where the codes go, 512 bytes a row: 2048 rows and more have the room)
bool i8p_screen_supported(int n_in, int64_t n_out) {
    static_assert(kFit * kIn * sizeof(float2) <= (size_t) 2048 * (kIn / 4), "the sums fit the smallest head's codes");
    return n_in == kIn && n_out >= 2048 && n_out % 128 == 0 && n_out < (1 << 24);
}

size_t i8p_screen_bytes(int64_t n_out) { return codes_bytes(n_out) + (size_t) n_out * sizeof(Rec) + kIn * sizeof(Spread); }

void i8p_screen_pack(const void* planes, int n_in, int64_t n_out, void* screen, void* stream) {
    need(i8p_screen_supported(n_in, n_out) && planes && screen, "i8p_screen_pack", n_in, (int) n_out, 0);
    const auto s = (cudaStream_t) stream;
    const Copy cp = copy_of(screen, n_out);
    const uint8_t* w = static_cast<const uint8_t*>(planes);
    const float* sw = basalt::prefill::i8::plane_scales(const_cast<void*>(planes), n_out, n_in);
    float2* sum = static_cast<float2*>(screen);
    i8p_spread_rows_kernel<<<kFit, 32, 0, s>>>(w, n_out, sum);
    i8p_spread_kernel<<<kIn / 128, 128, 0, s>>>(sum, kFit, n_out, cp.sp);
    i8p_copy_pack_kernel<<<(unsigned) ((n_out + 7) / 8), 256, 0, s>>>(w, sw, n_out, cp.sp, cp.w, cp.rec);
    check("i8p_screen_pack");
}

long i8p_screen_fallbacks(const void* scratch, void* stream) {
    const Scratch* sc = static_cast<const Scratch*>(scratch);
    int v[2] = {};
    static_assert(offsetof(Scratch, fell) == offsetof(Scratch, near) + sizeof(int), "read together");
    if (cudaMemcpyAsync(v, &sc->near, sizeof(v), cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess)
        return -1;
    return (long) v[0] + v[1];
}

size_t i8p_screen_scratch_bytes(int64_t n_out) { return sizeof(Scratch) + (size_t) kI8pScreenCols * (n_out / kRows) * sizeof(float); }

void i8p_screen_edges(const void* screen, int n_in, int n_out, const void* x_key, int ncols, float sigmas, float* y,
                      const int* k, void* scratch, void* stream) {
    need(i8p_screen_supported(n_in, n_out) && ncols >= 1 && ncols <= kI8pScreenCols && screen && y && k && scratch,
         "i8p_screen_edges", n_in, n_out, ncols);
    const Act x = act_of(x_key, n_in, ncols);
    sweep(copy_of(screen, n_out), n_out, x.codes, x.scales, ncols, sigmas, y, k, true, static_cast<Scratch*>(scratch),
          (cudaStream_t) stream);
    check("i8p_screen_edges");
}

void i8p_screen_vhead(const void* screen, const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y,
                      const int* k, void* scratch, void* stream) {
    need(i8p_screen_supported(n_in, n_out) && ncols >= 1 && screen && planes && y && k && scratch, "i8p_screen_vhead", n_in,
         n_out, ncols);
    const Act x = act_of(x_key, n_in, ncols);
    const Copy cp = copy_of(screen, n_out);
    Scratch* sc = static_cast<Scratch*>(scratch);
    const auto s = (cudaStream_t) stream;
    const uint8_t* w = static_cast<const uint8_t*>(planes);
    const float* sw = basalt::prefill::i8::plane_scales(const_cast<void*>(planes), n_out, n_in);
    for (int c0 = 0; c0 < ncols; c0 += kI8pScreenCols) {
        const int nc = std::min(kI8pScreenCols, ncols - c0);
        const int8_t* codes = x.codes + (size_t) c0 * kIn;
        const float* scales = x.scales + c0;
        float* yc = y + (size_t) c0 * n_out;
        sweep(cp, n_out, codes, scales, nc, -1.0f, yc, k, c0 == 0, sc, s);
        launch_pdl(i8p_seed_kernel, dim3((unsigned) nc), dim3(256), 0, s, w, sw, (const Rec*) cp.rec, codes, scales, yc,
                   (const float*) tile_edges(sc), n_out, k, sc);
        if (nc == 1) launch_pick<1>(w, sw, cp.rec, codes, scales, nc, yc, n_out, k, sc, s);
        else if (nc == 2) launch_pick<2>(w, sw, cp.rec, codes, scales, nc, yc, n_out, k, sc, s);
        else if (nc <= 4) launch_pick<4>(w, sw, cp.rec, codes, scales, nc, yc, n_out, k, sc, s);
        else launch_pick<8>(w, sw, cp.rec, codes, scales, nc, yc, n_out, k, sc, s);
    }
    i8p_head(planes, n_in, n_out, x_key, ncols, y, stream, &sc->screened);   // every row, unless the screen's list holds
    check("i8p_screen_vhead");
}

}  // namespace basalt::kernels
