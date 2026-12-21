// src/models/nemotronh/kernels/glue.cu - Nemotron-H glue kernels: BF16 embedding lookup, fused RMSNorm + BF16/q8_1 pack,
// uncapped relu2, MoE + shared-expert residual combine, and off-card expert doorbell ring/merge.
#include "basalt/models/nemotronh/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::nemotronh {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotronh ") + what + ": " + cudaGetErrorString(e));
}

template <int T = kThreads>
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

__global__ void __launch_bounds__(kThreads) embed_kernel(const uint16_t* table, const int32_t* __restrict__ tokens,
                                                         int width, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    for (int i = threadIdx.x; i < width; i += kThreads)
        out[(size_t) r * width + i] = __uint_as_float((uint32_t) row[i] << 16);
}

// One block per row: computes RMSNorm(x, w, eps) once and emits fp32 `xn`, bf16 `act`, and q8_1 `xq` (any subset).
__global__ void __launch_bounds__(kThreads) moe_norm_pack_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float eps, int width,
    float* __restrict__ xn, uint16_t* __restrict__ act, bk::Q81Fm* __restrict__ xq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.x;
    const float* row = x + (size_t) r * width;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < width; i += kThreads) ss += row[i] * row[i];
    const float inv = 1.0f / sqrtf(block_sum<kThreads>(ss) / (float) width + eps);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nb = width / 32;
    for (int b = warp; b < nb; b += kThreads / 32) {
        const int col = b * 32 + lane;
        const float v = row[col] * inv * w[col];
        const size_t at = (size_t) r * width + col;
        if (xn) xn[at] = v;
        if (act) act[at] = bk::bf16_from_f32(v);
        if (xq) bk::q8_1_store_fm(v, xq, (size_t) r * nb + b, lane);
    }
}

__global__ void __launch_bounds__(kThreads) relu2_f32_kernel(const float* __restrict__ x, int64_t n, float* __restrict__ y) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    for (int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x; i < n; i += (int64_t) gridDim.x * kThreads) {
        const float v = fmaxf(x[i], 0.0f);
        y[i] = v * v;
    }
}

__global__ void __launch_bounds__(kThreads) relu2_pack_kernel(const float* __restrict__ x, int64_t width, uint16_t* __restrict__ act) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (c >= width) return;
    const float v = fmaxf(x[(size_t) r * width + c], 0.0f);
    act[(size_t) r * width + c] = bk::bf16_from_f32(v * v);
}

__global__ void __launch_bounds__(kThreads) moe_combine_add_kernel(
    float* __restrict__ x, const float* __restrict__ shared, const float* __restrict__ experts,
    const float* __restrict__ weights, int k, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= width) return;
    float sum = shared ? shared[(size_t) r * width + c] : 0.0f;
    if (experts) {
        const float* wr = weights + (size_t) r * k;
        for (int s = 0; s < k; ++s) sum = fmaf(wr[s], experts[((size_t) r * k + s) * width + c], sum);
    }
    x[(size_t) r * width + c] += sum;
}

__global__ void __launch_bounds__(kThreads) moe_ring_kernel(
    const int32_t* __restrict__ ids, int rows, int k, const unsigned long long* __restrict__ tab,
    const float* __restrict__ xn, int width, int layer, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ uint32_t off_rows, stopped;
    const int n = rows * k;
    if (threadIdx.x == 0) off_rows = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e]) atomicOr(&off_rows, 1u << (i / k));
    }
    __syncthreads();
    const uint32_t m = off_rows;
    if (!m) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = bk::doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kThreads) ids_m[i] = ids[i];
    for (int r = 0; r < rows; ++r)
        if ((m >> r) & 1u)
            for (int c = threadIdx.x; c < width; c += kThreads) x_m[(size_t) r * width + c] = xn[(size_t) r * width + c];
    if (threadIdx.x == 0) bk::doorbell_store_relaxed(&bell->ticket, ticket);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, 1u | ((uint32_t) layer << 8) | ((uint32_t) rows << 16));
}

__global__ void __launch_bounds__(kThreads) moe_merge_kernel(
    const int32_t* __restrict__ ids, const unsigned long long* __restrict__ tab, const float* host_rows,
    float* __restrict__ out, int width, MoeBell* bell, const uint32_t* seq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int p = blockIdx.x, e = ids[p];
    if (e < 0 || tab[e]) return;
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) taken = bk::doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    __syncthreads();
    if (!taken) return;
    float* o = out + (size_t) p * width;
    for (int c = threadIdx.x; c < width; c += kThreads) o[c] = __ldcv(host_rows + (size_t) p * width + c);
}

}  // namespace

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(embed_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, table, tokens, width, out);
    check("embed_rows");
}

void moe_norm_pack(const float* x, const float* w, float eps, int rows, int width, float* xn, void* act, void* xq,
                   void* stream) {
    if (rows <= 0) return;
    if (width % 32 != 0) throw std::invalid_argument("nemotronh moe_norm_pack: width must be a multiple of 32");
    bk::launch_pdl(moe_norm_pack_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream,
                   x, w, eps, width, xn, static_cast<uint16_t*>(act), static_cast<bk::Q81Fm*>(xq));
    check("moe_norm_pack");
}

void relu2_f32(const float* x, int64_t n, float* y, void* stream) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + kThreads - 1) / kThreads);
    bk::launch_pdl(relu2_f32_kernel, dim3(blocks < 4096u ? blocks : 4096u), dim3(kThreads), 0, (cudaStream_t) stream, x, n, y);
    check("relu2_f32");
}

void relu2_pack(const float* x, int rows, int64_t width, void* act, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((width + kThreads - 1) / kThreads), (unsigned) rows);
    bk::launch_pdl(relu2_pack_kernel, grid, dim3(kThreads), 0, (cudaStream_t) stream, x, width, static_cast<uint16_t*>(act));
    check("relu2_pack");
}

void moe_combine_add(float* x, const float* shared, const float* experts, const float* weights, int rows, int k,
                     int width, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((width + kThreads - 1) / kThreads), (unsigned) rows);
    bk::launch_pdl(moe_combine_add_kernel, grid, dim3(kThreads), 0, (cudaStream_t) stream, x, shared, experts, weights, k, width);
    check("moe_combine_add");
}

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* xn, int width,
              int layer, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kRows || rows * k > kMoePairs || layer < 0 || layer > 0xff)
        throw std::invalid_argument("nemotronh moe_ring: rows, pairs or layer out of bounds");
    bk::launch_pdl(moe_ring_kernel, dim3(1), dim3(kThreads), 0, (cudaStream_t) stream,
                   ids, rows, k, tab, xn, width, layer, x_m, ids_m, bell, seq);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows * k > kMoePairs) throw std::invalid_argument("nemotronh moe_merge: pairs out of bounds");
    bk::launch_pdl(moe_merge_kernel, dim3((unsigned) (rows * k)), dim3(kThreads), 0, (cudaStream_t) stream,
                   ids, tab, host_rows, out, width, bell, seq);
    check("moe_merge");
}

}  // namespace basalt::models::nemotronh
