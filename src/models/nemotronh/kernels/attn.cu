// src/models/nemotronh/kernels/attn.cu - NoPE GQA KV cache writes (FP16, scaled INT8, scaled FP8) and split-K decode merge.
#include "basalt/models/nemotronh/kernels.hpp"

#include "attn_split.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::nemotronh {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotronh ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ const SegKv& seg_kv(const KvSegs& kv, int row) {
    return kv.c[kv.at.n > 0 ? bk::seg_of(kv.at, row) : 0];
}

// One warp per (row, kv_head, K-or-V). Supports hd == 128 (4 values per lane).
template <int D>
__global__ void __launch_bounds__(128) store_kv_kernel(KvWrite w, int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int r = blockIdx.y;
    const AttnShape sh = w.sh;
    if (r >= rows || item >= 2 * sh.n_kv) return;
    const bool is_v = item >= sh.n_kv;
    const int head = is_v ? item - sh.n_kv : item;
    const int hd = sh.hd;
    const int pos = w.pos[r];
    const SegKv& c = seg_kv(w.kv, r);
    const int64_t cell = (int64_t) pos % c.cap;
    const float* src = (is_v ? w.v + (size_t) r * w.ldv : w.k + (size_t) r * w.ldk) + (size_t) head * hd + lane * D;
    float x[D];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        x[i] = src[i];
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const int hb = kv_head_bytes(w.kv_type, hd);
    uint8_t* dst = static_cast<uint8_t*>(is_v ? c.v : c.k) +
                   kv_head_byte_off(is_v ? c.vcs : c.cs, cell, sh.n_kv, head, hb);
    if (w.kv_type == KvType::F16) {
        auto* p = reinterpret_cast<__half*>(dst) + lane * D;
#pragma unroll
        for (int i = 0; i < D; ++i) p[i] = __float2half_rn(x[i]);
    } else if (w.kv_type == KvType::Int8) {
        const float mx = warp_max(amax);
        const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        auto* p = reinterpret_cast<int8_t*>(dst) + lane * D;
#pragma unroll
        for (int i = 0; i < D; ++i) {
            const float q = fminf(fmaxf(rintf(x[i] * inv), -127.0f), 127.0f);
            p[i] = (int8_t) q;
        }
        if (lane == 0) *reinterpret_cast<float*>(dst + hd) = scale;
    } else {
        const float mx = warp_max(amax);
        const float scale = mx > 0.0f ? mx / 448.0f : 0.0f;
        const float inv = mx > 0.0f ? 448.0f / mx : 0.0f;
        auto* p = reinterpret_cast<__nv_fp8_e4m3*>(dst) + lane * D;
#pragma unroll
        for (int i = 0; i < D; ++i) p[i] = __nv_fp8_e4m3(x[i] * inv);
        if (lane == 0) *reinterpret_cast<float*>(dst + hd) = scale;
    }
}

__global__ void __launch_bounds__(128) attn_merge_kernel(AttnDecode a, int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ float wt[kMaxChunks];
    __shared__ float inv_l;
    const AttnShape sh = a.sh;
    const int hd = sh.hd;
    const int r = blockIdx.x / sh.n_head;
    const int head = blockIdx.x % sh.n_head;
    if (r >= rows) return;
    const Split sp = split_of(a.pos[r]);
    const float* part = a.scratch + ((size_t) r * sh.n_head + head) * kMaxChunks * (hd + 2);
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < sp.chunks; ++c) M = fmaxf(M, part[(size_t) c * (hd + 2)]);
        float L = 0.0f;
        for (int c = 0; c < sp.chunks; ++c) {
            wt[c] = expf(part[(size_t) c * (hd + 2)] - M);
            L += part[(size_t) c * (hd + 2) + 1] * wt[c];
        }
        inv_l = 1.0f / L;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float A = 0.0f;
        for (int c = 0; c < sp.chunks; ++c) A += part[(size_t) c * (hd + 2) + 2 + d] * wt[c];
        const size_t at = ((size_t) r * sh.n_head + head) * hd + d;
        if (a.act) static_cast<uint16_t*>(a.act)[at] = bk::bf16_from_f32(A * inv_l);
        else a.out[at] = A * inv_l;
    }
}

void check_shape(const AttnShape& sh) {
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (sh.hd != 128 || sh.n_kv < 1 || (sh.n_head % sh.n_kv) != 0 || sh.n_head > kMaxHeads ||
        G < 1 || G > kMaxGroup || (G & (G - 1)) != 0) {
        throw std::invalid_argument("nemotronh attention: unsupported shape");
    }
}

}  // namespace

void attn_store_kv(const KvWrite& w, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(w.sh);
    const int items = 2 * w.sh.n_kv;
    const dim3 grid((unsigned) ((items + 3) / 4), (unsigned) rows);
    bk::launch_pdl(store_kv_kernel<4>, grid, dim3(128), 0, (cudaStream_t) stream, w, rows);
    check("attn_store_kv");
}

size_t attn_scratch_floats(int rows, int n_head, int hd) {
    return (size_t) rows * (size_t) n_head * kMaxChunks * (size_t) (hd + 2);
}

void attn_decode(const AttnDecode& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(a.sh);
    const cudaStream_t st = (cudaStream_t) stream;
    attn_chunks(a, rows, st);
    bk::launch_pdl(attn_merge_kernel, dim3((unsigned) (rows * a.sh.n_head)), dim3(128), 0, st, a, rows);
    check("attn_merge");
}

}  // namespace basalt::models::nemotronh
