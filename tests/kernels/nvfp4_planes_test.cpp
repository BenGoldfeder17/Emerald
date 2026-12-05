// tests/kernels/nvfp4_planes_test.cpp - kernels::nvfp4p::from_blocks: every value's E2M1 code and UE4M3 scale of a random
// ggml NVFP4 matrix land where nvfp4_planes.hpp says, and dequantize to the same floats as artifact/dequant.hpp's blocks.
// Exit 77 without a GPU.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace p = basalt::kernels::nvfp4p;

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const int64_t rows = 256, K = 640;
    std::mt19937 rng(4);
    std::vector<uint8_t> blk(p::bytes(rows, K));
    for (auto& b : blk) b = (uint8_t) rng();
    for (size_t i = 0; i < blk.size(); i += 36)
        for (int s = 0; s < 4; ++s) blk[i + s] = (uint8_t) (rng() % 0x7F);
    void *d_b, *d_p;
    cudaMalloc(&d_b, blk.size());
    cudaMalloc(&d_p, blk.size());
    cudaMemcpy(d_b, blk.data(), blk.size(), cudaMemcpyHostToDevice);
    p::from_blocks(d_b, rows, K, d_p, nullptr);
    std::vector<uint8_t> pl(blk.size());
    cudaMemcpy(pl.data(), d_p, pl.size(), cudaMemcpyDeviceToHost);
    static const float e2m1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    int bad = 0;
    std::vector<float> ref(64);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < K / 64; ++b) {
            basalt::dequantize_nvfp4(&blk[(size_t) (r * (K / 64) + b) * 36], ref.data());
            for (int v = 0; v < 64; ++v) {
                const int64_t k = b * 64 + v;
                const uint8_t byte = pl[(size_t) (r * (K / 2) + k / 2)];
                const int code = (k & 1) ? byte >> 4 : byte & 15;
                const uint8_t sc = pl[p::scale_offset(rows, K) + (size_t) p::scale_index(r, k / 16, K)];
                const float got = e2m1[code] * basalt::ue4m3_to_fp32_half(sc) * 2.0f;
                bad += got != ref[(size_t) v] && !(got == 0.0f && ref[(size_t) v] == 0.0f);
            }
        }
    // and back: the blocks bit for bit
    void* d_b2;
    cudaMalloc(&d_b2, blk.size());
    p::to_blocks(d_p, rows, K, d_b2, nullptr);
    std::vector<uint8_t> back(blk.size());
    cudaMemcpy(back.data(), d_b2, back.size(), cudaMemcpyDeviceToHost);
    const bool round = back == blk;
    // from_bf16: quantize a known BF16 matrix, decode back, verify bounded E2M1 error and finite scale
    std::vector<uint16_t> h_bf16((size_t) rows * (size_t) K);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& h : h_bf16) {
        const float v = dist(rng);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        h = (uint16_t) (u >> 16);
    }
    void* d_bf16 = nullptr;
    float* d_scale = nullptr;
    cudaMalloc(&d_bf16, h_bf16.size() * 2);
    cudaMalloc(&d_scale, sizeof(float));
    cudaMemcpy(d_bf16, h_bf16.data(), h_bf16.size() * 2, cudaMemcpyHostToDevice);
    p::from_bf16(d_bf16, rows, K, d_p, d_scale, nullptr);
    float gs = 0.0f;
    cudaMemcpy(&gs, d_scale, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(pl.data(), d_p, pl.size(), cudaMemcpyDeviceToHost);
    double sum_sq = 0.0, ref_sq = 0.0;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < K; ++k) {
            uint32_t u = (uint32_t) h_bf16[(size_t) (r * K + k)] << 16;
            float orig = 0.0f;
            std::memcpy(&orig, &u, 4);
            const uint8_t byte = pl[(size_t) (r * (K / 2) + k / 2)];
            const int code = (k & 1) ? byte >> 4 : byte & 15;
            const uint8_t sc = pl[p::scale_offset(rows, K) + (size_t) p::scale_index(r, k / 16, K)];
            const float got = e2m1[code] * basalt::ue4m3_to_fp32_half(sc) * 2.0f * gs;
            const double d = (double) got - (double) orig;
            sum_sq += d * d;
            ref_sq += (double) orig * (double) orig;
        }
    const double rel_rmse = std::sqrt(sum_sq / ref_sq);
    const bool bf16_ok = std::isfinite(gs) && gs > 0.0f && rel_rmse < 0.12;
    cudaFree(d_bf16);
    cudaFree(d_scale);
    cudaFree(d_b);
    cudaFree(d_p);
    cudaFree(d_b2);
    const bool ok = bad == 0 && round && bf16_ok && cudaGetLastError() == cudaSuccess;
    std::printf("nvfp4 planes from ggml blocks: %s (%d values differ); back to blocks: %s; from_bf16 rel_rmse=%.4f %s\n",
                bad == 0 ? "same values" : "WRONG  FAIL", bad, round ? "bitwise" : "DIFFER  FAIL", rel_rmse,
                bf16_ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
