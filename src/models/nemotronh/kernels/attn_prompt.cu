// src/models/nemotronh/kernels/attn_prompt.cu - a prompt chunk's attention over fp16 cells, flash style: Muse Glimmer's kernel
// (museglimmer/kernels/attn_prompt.cu, Basalt 7da33cfb8) for this model's cells, without a gate and with the query scaled by
// 1 / sqrt(hd) before it is rounded. A block takes the query heads of one key/value head over a run of positions: its rows
// are (head, position) pairs, head-major, 16 a warp. The first lane stages the tiles of keys and values with tensor copies
// (cp.async.bulk.tensor) into a ring of stages, an mbarrier a stage full and one a stage free, so no tile costs a block
// barrier. The blocks of one key/value head run together and share its tiles in L2.
//
// The softmax is online, in fp32, base 2, and takes the keys 16 at a time in the order of attn_mma.cu's kernel, the rows'
// sums rescaled at each new largest score as there: the same bits. (Muse's 32 at a time save 3 to 4% and change last bits.)
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/nemotronh/kernels.hpp"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::nemotronh {
namespace {

namespace bk = basalt::kernels;
constexpr int HD = 128;
constexpr float kLog2e = 1.4426950408889634f;

constexpr int kKeys = 32, kStages = 5;                // keys a tile, tiles in shared memory
constexpr int kWarps = 12, kThreads = kWarps * 32;    // three warps a scheduler: while one waits for a product the others go on
constexpr int kStageB = 2 * kKeys * HD * 2;           // bytes: a tile's keys then its values
constexpr int kBarAt = kStages * kStageB;
constexpr size_t kSmem = (size_t) kBarAt + 2 * kStages * 8;   // then the barriers
static_assert(kSmem <= 99 * 1024, "the most a block of compute capability 12 may have");

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(su32(b)),
        "r"(parity)
        : "memory");
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(void* dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(b))
                 : "memory");
}

// A tensor map as a kernel argument, at the alignment the hardware needs
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

// A tile of kKeys rows of HD halves in shared memory: two [kKeys][64] halves of the columns, each in the 128-byte swizzle
// the tensor copies write (a row's 16-byte pieces in the order of their index xor the row's index mod 8), so the
// ldmatrix reads of 8 rows find 8 different banks.
__device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

struct Args {
    const float* q;
    int64_t pos0;
    float scale;
    int n_head, n_kv;
    float* out;
    MapArg kmap, vmap;   // [cells][n_kv][HD] halves of the keys, of the values: box 64 x 1 x kKeys
    // the blocks (blockIdx.x, grouped by kv head): the first `big` take 16 * kWarps / G positions each from the chunk's end
    // down, the rest `small` positions each from row `split` down (shape())
    int big, small, split;
};

__global__ void __launch_bounds__(kThreads, 1) attn_prompt_kernel(const __grid_constant__ Args a, int rows) {
    constexpr int KS = HD / 16, NT = HD / 8, KB = kKeys / 16;   // KB: the softmax's steps of 16 keys in a tile
    extern __shared__ __align__(1024) uint8_t sm[];   // 1024: the swizzle's pattern is of the address
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + kBarAt);   // a stage's tile in
    uint64_t* empty = full + kStages;                             // a stage read by every warp
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int G = a.n_head / a.n_kv;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], grouped by kv head with the longest key runs first
    const int b = blockIdx.x;
    const bool big = b < a.big;
    int h, j;
    if (big) {
        const int per_h = a.big / a.n_kv;
        h = b / per_h;
        j = b - h * per_h;
    } else {
        const int per_h = (a.split + a.small - 1) / a.small;
        h = (b - a.big) / per_h;
        j = b - a.big - h * per_h;
    }
    const int top = big ? rows : a.split, per = big ? 16 * kWarps / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;            // positions a block
    const int active = (P * G + 15) / 16;      // its warps holding rows
    const int t1 = ((int) a.pos0 + last) / kKeys;
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) bar_init(full + s, 1), bar_init(empty + s, active);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    // Tile i into stage i % kStages once every warp has left it. Keys past the map's cells (the chunk's end) come in as
    // zeros; keys after a row's position are written cells, masked.
    const auto stage_tile = [&](int i) {
        const int s = i % kStages, c0 = i * kKeys;
        if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
        uint8_t* st = sm + s * kStageB;
        bar_expect(full + s, kStageB);
        tma3(st, &a.kmap, 0, h, c0, full + s);
        tma3(st + kKeys * 128, &a.kmap, 64, h, c0, full + s);
        tma3(st + kKeys * HD * 2, &a.vmap, 0, h, c0, full + s);
        tma3(st + kKeys * HD * 2 + kKeys * 128, &a.vmap, 64, h, c0, full + s);
    };
    if (tid == 0)
        for (int i = 0; i < kStages && i <= t1; ++i) stage_tile(i);
    if (wp >= active) return;   // no rows: off the tensor pipe

    int rrow[2], rhead[2], rhi[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        rhi[e] = (int) a.pos0 + rrow[e];
    }
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * a.n_head + rhead[e]) * HD + d);
            qf[ks][r] = h2(v.x * a.scale, v.y * a.scale);
        }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

    for (int i = 0; i <= t1; ++i) {
        const int s = i % kStages;
        // the stage of the tile before the last one, which every warp has long left
        if (tid == 0 && i >= 2 && i + kStages - 2 <= t1) stage_tile(i + kStages - 2);
        bar_wait(full + s, (unsigned) ((i / kStages) & 1));
        const __half* Kt = reinterpret_cast<const __half*>(sm + s * kStageB);
        const __half* Vt = Kt + kKeys * HD;
        float sc[2 * KB][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {   // the two chains in turn
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, Kt + sw(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(sc[2 * kb], qf[ks], b0, b1);
                mma(sc[2 * kb + 1], qf[ks], b2, b3);
            }
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            const int key0 = i * kKeys + kb * 16;
            float p[2][2][2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v[2][2], mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) v[nt][c] = sc[2 * kb + nt][2 * e + c] * kLog2e;
                if (key0 + 15 > (int) a.pos0 + first) {   // only here can a row's last key lie
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                        for (int c = 0; c < 2; ++c)
                            if (key0 + nt * 8 + 2 * t + c > rhi[e]) v[nt][c] = -INFINITY;
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) mx = fmaxf(mx, v[nt][c]);
                mx = qmax(mx);
                const float mn = fmaxf(m[e], mx);
                const float corr = mn == -INFINITY ? 1.f : exp2f(m[e] - mn);
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : exp2f(v[nt][c] - mn);
                        sum += p[e][nt][c];
                    }
                l[e] = l[e] * corr + sum;
                m[e] = mn;
                if (__any_sync(0xffffffffu, corr != 1.f)) {   // a new largest score: rare past the first tiles
#pragma unroll
                    for (int dt = 0; dt < NT; ++dt) {
                        o[dt][2 * e] *= corr;
                        o[dt][2 * e + 1] *= corr;
                    }
                }
            }
            const unsigned pa[4] = {h2(p[0][0][0], p[0][0][1]), h2(p[1][0][0], p[1][0][1]), h2(p[0][1][0], p[0][1][1]),
                                    h2(p[1][1][0], p[1][1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // the reads of the stage before its refill
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * a.n_head + rhead[e]) * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt)
            *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv, o[dt][2 * e + 1] * inv);
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

MapArg encode(const void* base, int64_t stride, int n_kv, int64_t cells) {
    const cuuint64_t dim[3] = {HD, (cuuint64_t) n_kv, (cuuint64_t) cells}, st[2] = {HD * 2, (cuuint64_t) stride};
    const cuuint32_t box[3] = {64, 1, kKeys}, es[3] = {1, 1, 1};
    CUtensorMap m;
    if (encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<void*>(base), dim, st, box, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("nemotronh attn_prompt: a cache's tensor map failed");
    MapArg d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

// The blocks of a chunk: full ones while they fill whole waves of the card's SMs (one block an SM), then the remaining
// positions in at most one wave of smaller blocks, so the last wave's positions spread over every SM. Every row's
// arithmetic is the same in any block.
int shape(Args& a, int rows, int G) {
    int dev = 0, sms = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.n_kv, per = 16 * kWarps / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;   // whole waves, whole kv heads
    a.big = big, a.split = rows - std::min(rows, big / n_kv * per);
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

}  // namespace

// What this kernel does not take (8-bit cells, cells a tensor map cannot name, a driver without tensor maps) goes to
// attn_prompt_cells.
void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    if (p.kv_type != KvType::F16 || p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || 16 * kWarps % G || p.pos0 + rows > p.kv.cap ||
        ((uintptr_t) p.kv.k | (uintptr_t) p.kv.v | (uintptr_t) p.kv.cs | (uintptr_t) p.kv.vcs) % 16 || encode_fn() == nullptr)
        return attn_prompt_cells(p, rows, stream);
    const int64_t cb = (int64_t) p.sh.n_kv * HD * 2, cells = p.pos0 + rows;   // the cells after the chunk are not written yet
    Args a{p.q, p.pos0, 1.0f / std::sqrt((float) HD), p.sh.n_head, p.sh.n_kv, p.out, {}, {}, 0, 0, 0};
    a.kmap = encode(p.kv.k, p.kv.cs ? p.kv.cs : cb, p.sh.n_kv, cells);
    a.vmap = encode(p.kv.v, p.kv.vcs ? p.kv.vcs : cb, p.sh.n_kv, cells);
    const dim3 grid((unsigned) shape(a, rows, G));
    cudaFuncSetAttribute(attn_prompt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
    bk::launch_pdl(attn_prompt_kernel, grid, dim3(kThreads), kSmem, (cudaStream_t) stream, a, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotronh attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::nemotronh
