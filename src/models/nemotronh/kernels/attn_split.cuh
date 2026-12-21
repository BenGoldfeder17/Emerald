// src/models/nemotronh/kernels/attn_split.cuh - split-K parameters for Nemotron-H NoPE GQA decode attention.
#pragma once

#include "basalt/models/nemotronh/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemotronh {

constexpr int kMaxChunks = 64;
constexpr int kMinChunk = 16;

struct Split {
    int64_t n;
    int64_t len;
    int chunks;
};

__host__ __device__ __forceinline__ int64_t chunk_len(int64_t n) {
    const int64_t len = (n + kMaxChunks - 1) / kMaxChunks;
    return len < kMinChunk ? kMinChunk : (len + 31) / 32 * 32;
}

inline int64_t chunk_bound(int64_t n) {
    const int64_t b = (n + kMinChunk - 1) / kMinChunk;
    return b < kMaxChunks ? b : kMaxChunks;
}

__device__ __forceinline__ Split split_of(int pos) {
    Split s;
    s.n = (int64_t) pos + 1;
    s.len = chunk_len(s.n);
    s.chunks = (int) ((s.n + s.len - 1) / s.len);
    return s;
}

void attn_chunks(const AttnDecode& a, int rows, cudaStream_t st);

}  // namespace basalt::models::nemotronh
