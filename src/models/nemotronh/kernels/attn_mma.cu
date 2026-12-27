// src/models/nemotronh/kernels/attn_mma.cu - NoPE GQA flash prompt & split-K decode attention on FP16 tensor cores
// (head_dim = 128, FP16 / per-head scaled INT8 / per-head scaled FP8 KV caches, scale = 1 / sqrt(hd), FP32 softmax).
#include "attn_split.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/nemotronh/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::nemotronh {
namespace {

namespace bk = basalt::kernels;

struct MmaArgs {
    const float* q = nullptr;
    int64_t ldq = 0;
    const int32_t* pos = nullptr;
    int64_t pos0 = 0;
    float scale = 0.08838834764831844f;   // 1 / sqrt(128)
    AttnShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
    float* out = nullptr;
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotronh ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kKeys = 16;
constexpr float kLog2e = 1.4426950408889634f;

template <int HD, int RG, int NS>
struct Cfg {
    static constexpr int DS = NS;
    static constexpr int SW = HD / DS;
    static constexpr int kThreads = RG * DS * 32;
    static constexpr int kRows = 16 * RG;
    static constexpr int kLd = HD + 8;
    static constexpr int kSLd = kKeys + 4;
    static size_t smem(int raw_stage, bool direct) {
        return (direct ? 0 : 2 * (size_t) raw_stage) + (direct ? 4 : 2) * (size_t) kKeys * kLd * 2 +
               (DS > 1 ? (size_t) RG * DS * 16 * kSLd * 4 : 0);
    }
};

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void bar_sync(int id, int threads) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads)); }
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

template <int HD, int RG, int NS, bool DEC, bool DIRECT>
__global__ void __launch_bounds__(Cfg<HD, RG, NS>::kThreads, 1) attn_mma_kernel(MmaArgs a, int rows) {
    using C = Cfg<HD, RG, NS>;
    constexpr int KS = C::SW / 16, NT = C::SW / 8;
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const AttnShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const int hb = kv_head_bytes(a.kv_type, HD);
    const int raw_stage = kKeys * hb * 2;   // V tile then K tile
    uint8_t* raw = sm;
    __half* Kt = reinterpret_cast<__half*>(sm + (DIRECT ? 0 : 2 * raw_stage));
    __half* Vt = Kt + kKeys * C::kLd;
    float* Sx = reinterpret_cast<float*>(Kt + (DIRECT ? 4 : 2) * kKeys * C::kLd);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp / C::DS, ds = warp % C::DS;
    const int g = lane >> 2, t = lane & 3;

    int h, kmin, kmax, ch = 0;
    SegKv cache;
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
    if constexpr (DEC) {
        const int r = blockIdx.y / sh.n_kv;
        h = blockIdx.y % sh.n_kv;
        if (r >= rows) return;
        const int pos = a.pos[r];
        const Split sp = split_of(pos);
        ch = blockIdx.x;
        if (ch >= sp.chunks) return;
        kmin = (int) (ch * sp.len);
        kmax = (int) min((ch + 1) * sp.len, sp.n) - 1;
        cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, r) : 0];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = g + 8 * e;
            rok[e] = rr < G;
            rrow[e] = r;
            rhead[e] = h * G + (rok[e] ? rr : 0);
            rlo[e] = kmin;
            rhi[e] = kmax;
        }
    } else {
        const int P = C::kRows / G;
        h = blockIdx.y;
        const int first = (int) (gridDim.x - 1 - blockIdx.x) * P;
        const int last = min(first + P, rows) - 1;
        kmin = 0;
        kmax = (int) a.pos0 + last;
        cache = a.kv.c[0];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = rg * 16 + g + 8 * e;
            const int row = first + rr % P;
            rok[e] = row <= last;
            rrow[e] = rok[e] ? row : last;
            rhead[e] = h * G + rr / P;
            rlo[e] = 0;
            rhi[e] = (int) a.pos0 + rrow[e];
        }
    }

    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int64_t ldq = a.ldq ? a.ldq : (int64_t) sh.n_head * HD;

    // Load scaled queries (q * 1/sqrt(hd)) as FP16 fragments (two FP16 terms in decode for full FP32 precision).
    unsigned qf[KS][4], ql[DEC ? KS : 1][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ds * C::SW + ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 raw_q = *reinterpret_cast<const float2*>(a.q + (size_t) rrow[e] * ldq + (size_t) rhead[e] * HD + d);
            const float vx = raw_q.x * a.scale, vy = raw_q.y * a.scale;
            const __half2 hi = __floats2half2_rn(vx, vy);
            qf[ks][r] = (rok[e] || !DEC) ? *reinterpret_cast<const unsigned*>(&hi) : 0u;
            if constexpr (DEC) {
                const float2 fh = __half22float2(hi);
                ql[ks][r] = rok[e] ? pack_h2(vx - fh.x, vy - fh.y) : 0u;
            }
        }

    const auto stage_raw = [&](int tile, int buf) {
        const int per_row = hb / 16;
        const int per_mat = kKeys * per_row;
        const int n = 2 * per_mat;
        for (int i = tid; i < n; i += C::kThreads) {
            const int which = i >= per_mat ? 1 : 0;   // 0 = V, 1 = K
            const int rem = which ? i - per_mat : i;
            const int j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const void* base = which ? cache.k : cache.v;
            const int64_t cs = which ? cache.cs : cache.vcs;
            const uint8_t* src = static_cast<const uint8_t*>(base) +
                                 kv_head_byte_off(cs, ok ? (int64_t) (key % (int) cache.cap) : 0, sh.n_kv, h, hb) + 16 * c;
            cp16(raw + buf * raw_stage + which * per_mat * 16 + j * hb + 16 * c, src, ok);
        }
    };

    const auto stage_tiles = [&](int tile, int buf) {
        constexpr int per_row = HD / 8;
        constexpr int n = 2 * kKeys * per_row;
        __half* kt = reinterpret_cast<__half*>(sm) + buf * 2 * kKeys * C::kLd;
        for (int i = tid; i < n; i += C::kThreads) {
            const int isv = i >= kKeys * per_row;
            const int rem = isv ? i - kKeys * per_row : i;
            const int j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const uint8_t* base = static_cast<const uint8_t*>(isv ? cache.v : cache.k);
            const int64_t cs = isv ? cache.vcs : cache.cs;
            const uint8_t* src = base + kv_head_byte_off(cs, ok ? (int64_t) (key % (int) cache.cap) : 0, sh.n_kv, h, hb) + 16 * c;
            cp16(kt + (isv ? kKeys * C::kLd : 0) + j * C::kLd + 8 * c, src, ok);
        }
    };

    const auto convert = [&](int buf) {
        const uint8_t* rv = raw + buf * raw_stage;
        const uint8_t* rk = rv + kKeys * hb;
        const bool is_i8 = a.kv_type == KvType::Int8;
        constexpr int nitems = 2 * kKeys * (HD / 8);
        for (int it = tid; it < nitems; it += C::kThreads) {
            const int isk = it >= kKeys * (HD / 8);
            const int r = isk ? it - kKeys * (HD / 8) : it;
            const int j = r / (HD / 8);
            const int d = (r - j * (HD / 8)) * 8;
            const uint8_t* row = (isk ? rk : rv) + j * hb;
            const float sc = *reinterpret_cast<const float*>(row + HD);
            __half* dst = (isk ? Kt : Vt) + j * C::kLd + d;
            __half2 o[4];
            if (is_i8) {
                const int8_t* q = reinterpret_cast<const int8_t*>(row + d);
#pragma unroll
                for (int c = 0; c < 4; ++c) o[c] = __floats2half2_rn((float) q[2 * c] * sc, (float) q[2 * c + 1] * sc);
            } else {
                const __nv_fp8_e4m3* q = reinterpret_cast<const __nv_fp8_e4m3*>(row + d);
#pragma unroll
                for (int c = 0; c < 4; ++c) o[c] = __floats2half2_rn(float(q[2 * c]) * sc, float(q[2 * c + 1]) * sc);
            }
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o);
        }
    };

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float* sx_own = C::DS > 1 ? Sx + (size_t) (rg * C::DS + ds) * 16 * C::kSLd : nullptr;
    const float* sx_grp = C::DS > 1 ? Sx + (size_t) rg * C::DS * 16 * C::kSLd : nullptr;

    if constexpr (DIRECT) stage_tiles(t0, 0);
    else stage_raw(t0, 0);
    cp_commit();
    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = (tile - t0) & 1;
        cp_wait_all();
        __syncthreads();
        if constexpr (DIRECT) {
            if (tile < t1) stage_tiles(tile + 1, buf ^ 1);
            cp_commit();
            Kt = reinterpret_cast<__half*>(sm) + buf * 2 * kKeys * C::kLd;
            Vt = Kt + kKeys * C::kLd;
        } else {
            convert(buf);
            if (tile < t1) stage_raw(tile + 1, buf ^ 1);
            cp_commit();
            __syncthreads();
        }

        float s[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, Kt + ((lane & 7) + ((lane >> 4) << 3)) * C::kLd + ds * C::SW + ks * 16 + ((lane >> 3) & 1) * 8);
            mma16816(s[0], qf[ks], b0, b1);
            mma16816(s[1], qf[ks], b2, b3);
            if constexpr (DEC) {
                mma16816(s[0], ql[ks], b0, b1);
                mma16816(s[1], ql[ks], b2, b3);
            }
        }
        if constexpr (C::DS > 1) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                *reinterpret_cast<float2*>(sx_own + g * C::kSLd + nt * 8 + 2 * t) = make_float2(s[nt][0], s[nt][1]);
                *reinterpret_cast<float2*>(sx_own + (g + 8) * C::kSLd + nt * 8 + 2 * t) = make_float2(s[nt][2], s[nt][3]);
            }
            bar_sync(1 + rg, C::DS * 32);
        }

        float p[2][2][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float x = s[nt][2 * e + c];
                    if constexpr (C::DS > 1) {
                        const int off = (g + 8 * e) * C::kSLd + nt * 8 + 2 * t + c;
                        x = sx_grp[off];
#pragma unroll
                        for (int d = 1; d < C::DS; ++d) x += sx_grp[d * 16 * C::kSLd + off];
                    }
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? x * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.0f : exp2f(m[e] - mn);
            float sum = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.0f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
        const unsigned pa[4] = {pack_h2(p[0][0][0], p[0][0][1]), pack_h2(p[1][0][0], p[1][0][1]),
                                pack_h2(p[0][1][0], p[0][1][1]), pack_h2(p[1][1][0], p[1][1][1])};
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, Vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * C::kLd + ds * C::SW + dt * 8 + (lane >> 4) * 8);
            mma16816(o[dt], pa, b0, b1);
            mma16816(o[dt + 1], pa, b2, b3);
        }
    }

#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e]) continue;
        if constexpr (DEC) {
            float* out = a.out + (((size_t) rrow[e] * sh.n_head + rhead[e]) * kMaxChunks + ch) * (HD + 2);
            if (ds == 0 && t == 0) {
                out[0] = m[e] * 0.6931471805599453f;
                out[1] = L;
            }
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                out[2 + ds * C::SW + dt * 8 + 2 * t] = o[dt][2 * e];
                out[3 + ds * C::SW + dt * 8 + 2 * t] = o[dt][2 * e + 1];
            }
        } else {
            const float inv = 1.0f / L;
            float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + ds * C::SW + 2 * t;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv, o[dt][2 * e + 1] * inv);
        }
    }
}

template <int HD, int RG, int NS, bool DEC>
void launch(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    using C = Cfg<HD, RG, NS>;
    const int hb = kv_head_bytes(a.kv_type, HD);
    const int raw_stage = kKeys * hb * 2;
    const bool direct = a.kv_type == KvType::F16;
    const size_t smem = C::smem(raw_stage, direct);
    const auto run = [&](auto kernel) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        bk::launch_pdl(kernel, grid, dim3(C::kThreads), smem, st, a, rows);
    };
    if (direct) run(attn_mma_kernel<HD, RG, NS, DEC, true>);
    else run(attn_mma_kernel<HD, RG, NS, DEC, false>);
}

void check_shape(const AttnShape& sh) {
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (sh.hd != 128 || G < 1 || (sh.n_head % sh.n_kv) != 0 || sh.n_head > kMaxHeads || G > kMaxGroup || (G & (G - 1)) != 0)
        throw std::invalid_argument("nemotronh attention: unsupported shape");
}

}  // namespace

void attn_prompt_cells(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    MmaArgs a;
    a.q = p.q;
    a.ldq = (int64_t) p.sh.n_head * p.sh.hd;
    a.pos0 = p.pos0;
    a.scale = 1.0f / std::sqrt((float) p.sh.hd);
    a.sh = p.sh;
    a.kv_type = p.kv_type;
    a.out = p.out;
    a.kv.c[0] = p.kv;
    const int G = p.sh.n_head / p.sh.n_kv;
    const int per_blk = Cfg<128, 8, 1>::kRows / G;
    const dim3 grid((unsigned) ((rows + per_blk - 1) / per_blk), (unsigned) p.sh.n_kv);
    launch<128, 8, 1, false>(a, rows, grid, (cudaStream_t) stream);
    check("attn_prompt_cells");
}

void attn_chunks(const AttnDecode& d, int rows, cudaStream_t st) {
    check_shape(d.sh);
    MmaArgs a;
    a.q = d.q;
    a.ldq = d.ldq ? d.ldq : (int64_t) d.sh.n_head * d.sh.hd;
    a.pos = d.pos;
    a.scale = 1.0f / std::sqrt((float) d.sh.hd);
    a.sh = d.sh;
    a.kv_type = d.kv_type;
    a.kv = d.kv;
    a.out = d.scratch;
    const dim3 grid((unsigned) chunk_bound(d.max_keys), (unsigned) (rows * d.sh.n_kv));
    launch<128, 1, 2, true>(a, rows, grid, st);
    check("attn_chunks");
}

}  // namespace basalt::models::nemotronh
