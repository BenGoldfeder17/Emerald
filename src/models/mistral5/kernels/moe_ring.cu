// src/models/mistral5/kernels/moe_ring.cu - the experts off the card: the ring that hands a window's rows to the host and the merge
// that takes the host's rows back (basalt/models/mistral5/kernels.hpp).
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/doorbell.cuh"

#include "peer_flags.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kRingThreads = 256;
constexpr int kWarmBlocks = 64;   // a merge's L2-warming blocks
constexpr int kStagedThreads = 512;

__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ x, int width, int layer, float* x_m,
                                                                int32_t* ids_m, MoeBell* bell, uint32_t* seq, uint32_t mode,
                                                                const uint8_t* __restrict__ has) {
    namespace bk = basalt::kernels;
    __shared__ uint32_t off_rows[kBatchCap / 32], any, stopped;
    const int n = rows * k;
    if (threadIdx.x < kBatchCap / 32) off_rows[threadIdx.x] = 0;
    if (threadIdx.x == 0) any = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e] && !(has && has[e])) {   // (the peer card's pairs, where `has` says so, do not ring)
            atomicOr(&off_rows[i / k / 32], 1u << (i / k % 32));
            any = 1;
        }
    }
    __syncthreads();
    if (!any) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = bk::doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        ids_m[i] = has && e >= 0 && has[e] ? -1 : e;   // the peer card's pairs are not the host's
    }
    for (int r = 0; r < rows; ++r)
        if (off_rows[r / 32] >> (r % 32) & 1)
            for (int c = threadIdx.x; c < width; c += kRingThreads) x_m[(size_t) r * width + c] = x[(size_t) r * width + c];
    if (threadIdx.x == 0) bk::doorbell_store_relaxed(&bell->ticket, ticket);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, mode | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kRingThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                 const unsigned long long* __restrict__ tab,
                                                                 const float* host_rows, float* __restrict__ out, int width,
                                                                 MoeBell* bell, const uint32_t* seq, int n,
                                                                 const char* warm, size_t warm_bytes, PeerLink link,
                                                                 const unsigned long long* staged) {
    namespace bk = basalt::kernels;
    const int p = blockIdx.x;
    if (p >= n) {   // a warming block: the next weights into L2 while a pair waits on the host
        int off = 0;
        for (int i = threadIdx.x; i < n; i += kRingThreads) off |= ids[i] >= 0 && !tab[ids[i]] && !(link.has && link.has[ids[i]]);
        if (!__syncthreads_or(off)) return;
        const size_t lines = warm_bytes / 128, per = (lines + gridDim.x - n - 1) / (gridDim.x - n);
        const size_t l0 = (size_t) (p - n) * per, l1 = l0 + per < lines ? l0 + per : lines;
        for (size_t l = l0 + threadIdx.x; l < l1; l += kRingThreads) asm volatile("prefetch.global.L2 [%0];" ::"l"(warm + l * 128));
        return;
    }
    const int e = ids[p];
    if (e < 0 || tab[e]) return;
    const bool peer = link.has != nullptr && link.has[e];   // the peer card's pair: its flag was waited for (peer_wait)
    __shared__ uint32_t taken;
    if (threadIdx.x == 0)
        taken = peer ? load_flag(link.done) >= load_flag(link.sent) : bk::doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    __syncthreads();
    if (!taken) return;
    if (staged && !peer && __ldcv(staged + e)) return;   // the card computes it after this kernel (moe_staged)
    const float* src = peer ? link.rows : host_rows;
    float* o = out + (size_t) p * width;
    for (int c = threadIdx.x; c < width; c += kRingThreads) o[c] = __ldcv(src + (size_t) p * width + c);
}

// One block, a thread an expert. A layer without a pair off the card did not ring: the host's table is another layer's.
__global__ void __launch_bounds__(kStagedThreads) moe_staged_kernel(const int32_t* __restrict__ ids, int n, int n_expert,
                                                                    const unsigned long long* __restrict__ tab,
                                                                    const unsigned long long* staged,
                                                                    unsigned long long* __restrict__ out) {
    int off = 0;
    for (int i = threadIdx.x; i < n; i += kStagedThreads) off |= ids[i] >= 0 && !tab[ids[i]];
    off = __syncthreads_or(off);
    for (int e = threadIdx.x; e < n_expert; e += kStagedThreads) out[e] = off && !tab[e] ? __ldcv(staged + e) : 0ull;
}

// One block. `more` is the answer to this layer's last visit once a pair of it is off the card (it rang then).
__global__ void __launch_bounds__(kStagedThreads) moe_more_kernel(const int32_t* __restrict__ ids, int n, int n_expert,
                                                                  const unsigned long long* __restrict__ tab,
                                                                  const unsigned long long* staged, MoeBell* bell, uint32_t* seq,
                                                                  uint32_t word, unsigned long long* __restrict__ out) {
    __shared__ uint32_t go;
    int off = 0;
    for (int i = threadIdx.x; i < n; i += kStagedThreads) off |= ids[i] >= 0 && !tab[ids[i]];
    off = __syncthreads_or(off);
    if (threadIdx.x == 0) {
        go = off && bk::doorbell_load_acquire(&bell->more) && !bk::doorbell_load_acquire(&bell->abort);
        if (go) {
            uint32_t ticket = *seq + 1;
            if (!ticket) ticket = 1;
            *seq = ticket;
            bk::doorbell_store_relaxed(&bell->ticket, ticket);
            bk::doorbell_store_release(&bell->ring, word);
            go = bk::doorbell_spin(&bell->done, ticket, &bell->abort, 8);
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += kStagedThreads) out[e] = go && !tab[e] ? __ldcv(staged + e) : 0ull;
}

}  // namespace

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, bool peer_only, const uint8_t* peer_has) {
    if (rows <= 0) return;
    if (rows > kBatchCap || rows * k > 16 * kBatchCap || layer < 0 || layer > 0xff)
        throw std::runtime_error("mistral5 moe_ring: rows, pairs or layer");
    moe_ring_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, tab, x, width, layer, x_m, ids_m, bell, seq,
                                                                   peer_only ? 3u : 1u, peer_only ? nullptr : peer_has);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const void* warm, size_t warm_bytes,
               const PeerLink& link, const unsigned long long* staged) {
    if (rows <= 0) return;
    // The return buffer is shared by the layers: wait once on this stream even for a layer without peer picks, so the next
    // layer's copy cannot overwrite it while an earlier one is still in flight.
    if (link.has) peer_wait(link, stream, warm, warm_bytes);
    const int n = rows * k, warmers = warm && warm_bytes ? kWarmBlocks : 0;
    moe_merge_kernel<<<(unsigned) (n + warmers), kRingThreads, 0, (cudaStream_t) stream>>>(
        ids, tab, host_rows, out, width, bell, seq, n, static_cast<const char*>(warm), warm_bytes, link, staged);
    check("moe_merge");
}

void moe_staged(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* tab,
                const unsigned long long* staged, unsigned long long* out, void* stream) {
    if (rows <= 0) return;
    moe_staged_kernel<<<1, kStagedThreads, 0, (cudaStream_t) stream>>>(ids, rows * k, n_expert, tab, staged, out);
    check("moe_staged");
}

void moe_more(const int32_t* ids, int rows, int k, int n_expert, int layer, const unsigned long long* tab,
              const unsigned long long* staged, MoeBell* bell, uint32_t* seq, unsigned long long* out, void* stream) {
    if (rows <= 0) return;
    moe_more_kernel<<<1, kStagedThreads, 0, (cudaStream_t) stream>>>(
        ids, rows * k, n_expert, tab, staged, bell, seq, 5u | (uint32_t) layer << 8 | (uint32_t) rows << 16, out);
    check("moe_more");
}

}  // namespace basalt::models::mistral5
