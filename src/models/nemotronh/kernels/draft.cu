// src/models/nemotronh/kernels/draft.cu - the drafter's hand-off kernels: a window's target rows kept by position (tap_rows),
// kept rows side by side for the drafter's context products (tap_gather), and a commit's positions (position_rows).
#include "basalt/models/nemotronh/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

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

__global__ void __launch_bounds__(kThreads) tap_rows_kernel(const float* __restrict__ x, int width, const int32_t* __restrict__ pos,
                                                            uint16_t* store, int64_t ld, int64_t col, int slots,
                                                            const MambaSeg* __restrict__ segs, int nseg) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.x;
    if (nseg > 0) {   // a batch window's row: its session's own store
        int k = 0;
        while (k + 1 < nseg && r >= segs[k + 1].row0) ++k;
        store = segs[k].taps;
    }
    if (store == nullptr) return;
    uint16_t* out = store + (size_t) (pos[r] % slots) * (size_t) ld + (size_t) col;
    const float* row = x + (size_t) r * width;
    for (int c = threadIdx.x; c < width; c += kThreads) out[c] = bk::bf16_from_f32(row[c]);
    const int left = (int) (ld - col) - width;
    if (left < width)
        for (int c = threadIdx.x; c < left; c += kThreads) out[width + c] = 0;
}

__global__ void __launch_bounds__(kThreads) pack_padded_kernel(const float* __restrict__ x, int cols, int K, uint16_t* __restrict__ act) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const float* row = x + (size_t) blockIdx.x * cols;
    uint16_t* out = act + (size_t) blockIdx.x * K;
    for (int c = threadIdx.x; c < K; c += kThreads) out[c] = c < cols ? bk::bf16_from_f32(row[c]) : (uint16_t) 0;
}

__global__ void __launch_bounds__(kThreads) tap_gather_kernel(const uint16_t* __restrict__ store, int64_t ld, int slots,
                                                              const int32_t* __restrict__ first, uint16_t* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (c >= ld) return;
    out[(size_t) r * (size_t) ld + (size_t) c] = store[(size_t) ((*first + r) % slots) * (size_t) ld + (size_t) c];
}

// (dyn_conv2's arithmetic: src/kernels/cuda/dense_ops_attn_prep.cuh)
__global__ void __launch_bounds__(kThreads) dyn_conv2_padded_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                                                    int64_t ld_dyn, const float* __restrict__ base,
                                                                    uint16_t* __restrict__ act, int H, int K, int group) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int t = blockIdx.y, c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= K) return;
    uint16_t* out = act + (size_t) t * K + c;
    if (c >= H) {
        *out = 0;
        return;
    }
    const float* dr = dyn + t * ld_dyn;
    const float* row = x + (size_t) t * H;
    float acc = (base[c] + dr[c / group]) * row[c];
    if (t > 0) acc += (base[H + c] + dr[H / group + c / group]) * row[c - H];
    *out = bk::bf16_from_f32(acc);
}

__global__ void __launch_bounds__(kThreads) position_rows_kernel(int32_t pos0, int n, int32_t* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < 3 * n; i += gridDim.x * kThreads) out[i] = pos0 + i / 3;
}

}  // namespace

void tap_rows(const float* x, int rows, int width, const int32_t* pos, uint16_t* store, int64_t ld, int64_t col, int slots,
              const MambaSeg* segs, int nseg, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(tap_rows_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, width, pos, store, ld, col,
                   slots, segs, nseg);
    check("tap_rows");
}

void tap_gather(const uint16_t* store, int64_t ld, int slots, const int32_t* first, int n, uint16_t* out, void* stream) {
    if (n <= 0) return;
    const dim3 grid((unsigned) ((ld + kThreads - 1) / kThreads), (unsigned) n);
    bk::launch_pdl(tap_gather_kernel, grid, dim3(kThreads), 0, (cudaStream_t) stream, store, ld, slots, first, out);
    check("tap_gather");
}

void pack_padded(const float* x, int rows, int cols, int K, void* act, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(pack_padded_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, cols, K,
                   static_cast<uint16_t*>(act));
    check("pack_padded");
}

void dyn_conv2_padded(const float* x, const float* dyn, int64_t ld_dyn, const float* base, void* act, int T, int H, int K, int group,
                      void* stream) {
    if (T <= 0) return;
    bk::launch_pdl(dyn_conv2_padded_kernel, dim3((unsigned) ((K + kThreads - 1) / kThreads), (unsigned) T), dim3(kThreads), 0,
                   (cudaStream_t) stream, x, dyn, ld_dyn, base, static_cast<uint16_t*>(act), H, K, group);
    check("dyn_conv2_padded");
}

void position_rows(int32_t pos0, int n, int32_t* out, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(position_rows_kernel, dim3((unsigned) ((3 * n + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                   (cudaStream_t) stream, pos0, n, out);
    check("position_rows");
}

}  // namespace basalt::models::nemotronh
