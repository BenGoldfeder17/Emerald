// src/models/qwen4exp/kernels/i8p_row.cuh - a warp's exact logits of one row of the int8 head's bit planes, for the head's
// kernels (i8p_head.cu) and its screened one (i8p_screen.cu): the same bits in both.
#pragma once

#include "basalt/kernels/i8p.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kCols = 8;            // the widest window the warp-a-row kernels take

// prefill/i8_gemm's epilogue (i8_value): the int32 sum, then the token's scale, then the row's
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }

// lane L's blocks of a row (L and L + 32): bits 2..7, and with Low bits 0..1
template <bool Low, bool Stream>
__device__ __forceinline__ void load_row(const uint8_t* __restrict__ row, int lane, i8p::Block (&b)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int blk = lane + 32 * i;
        const uint4* n = reinterpret_cast<const uint4*>(row + i8p::nib_at(blk));
        const uint2* t = reinterpret_cast<const uint2*>(row + i8p::top_at(blk));
        const uint2* l = reinterpret_cast<const uint2*>(row + i8p::low_at(blk));
        if constexpr (Stream) {
            b[i].nib = __ldcs(n);
            b[i].top = __ldcs(t);
            if constexpr (Low) b[i].low = __ldcs(l);
        } else {
            b[i].nib = __ldg(n);
            b[i].top = __ldg(t);
            if constexpr (Low) b[i].low = __ldg(l);
        }
    }
}

// the window's codes in shared memory, [column][half of a block][block]: lane L's reads of a block are contiguous.
// x is the launch before's output: plain loads (no __ldg), after the wait.
template <int NC>
__device__ __forceinline__ void load_x(const int8_t* x, int4 (&sx)[kCols][2][i8p::kBlocks]) {
    for (int i = threadIdx.x; i < NC * 2 * i8p::kBlocks; i += blockDim.x) {
        const int j = i / (2 * i8p::kBlocks), h = (i / i8p::kBlocks) % 2, b = i % i8p::kBlocks;
        sx[j][h][b] = *reinterpret_cast<const int4*>(x + (size_t) j * i8p::kIn + 32 * b + 16 * h);
    }
}

// a block's eight words against the column's 32 codes of that block
__device__ __forceinline__ int dot_block(const uint32_t (&w)[8], int4 a, int4 e, int s) {
    s = __dp4a((int) w[0], a.x, s);
    s = __dp4a((int) w[1], a.y, s);
    s = __dp4a((int) w[2], a.z, s);
    s = __dp4a((int) w[3], a.w, s);
    s = __dp4a((int) w[4], e.x, s);
    s = __dp4a((int) w[5], e.y, s);
    s = __dp4a((int) w[6], e.z, s);
    return __dp4a((int) w[7], e.w, s);
}

// The row's exact sums for NC columns, summed over the warp: every lane ends with all of them.
template <int NC>
__device__ __forceinline__ void row_sums(const i8p::Block (&b)[2], const int4 (&sx)[kCols][2][i8p::kBlocks], int lane,
                                         int (&s)[NC]) {
    uint32_t q[2][8];
    i8p::codes(b[0], q[0]);
    i8p::codes(b[1], q[1]);
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        int v = dot_block(q[0], sx[j][0][lane], sx[j][1][lane], 0);
        v = dot_block(q[1], sx[j][0][lane + 32], sx[j][1][lane + 32], v);
        s[j] = __reduce_add_sync(0xffffffffu, v);
    }
}

}  // namespace
}  // namespace basalt::kernels
