// tests/kernels/nvfp4_planes_test.cpp - kernels::nvfp4p::from_blocks: every value's E2M1 code and UE4M3 scale of a random
// ggml NVFP4 matrix land where nvfp4_planes.hpp says, and dequantize to the same floats as artifact/dequant.hpp's blocks.
// Exit 77 without a GPU.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
    // from_bf16: random BF16 matrix rounded to NVFP4 planes, compared against CPU dequantization
    std::vector<uint16_t> bf((size_t) (rows * K));
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    double amax_ref = 0.0;
    for (auto& h : bf) {
        const float v = dist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        h = (uint16_t) (u >> 16);
        uint32_t u2 = (uint32_t) h << 16;
        float fv = 0.0f;
        std::memcpy(&fv, &u2, 4);
        amax_ref = std::max(amax_ref, (double) std::fabs(fv));
    }
    void *d_bf = nullptr, *d_pbf = nullptr;
    float* d_sc = nullptr;
    cudaMalloc(&d_bf, bf.size() * 2);
    cudaMalloc(&d_pbf, p::bytes(rows, K));
    cudaMalloc(&d_sc, sizeof(float));
    cudaMemcpy(d_bf, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice);
    p::from_bf16(d_bf, rows, K, d_pbf, d_sc, nullptr);
    std::vector<uint8_t> pl_bf(p::bytes(rows, K));
    float gs = 0.0f;
    cudaMemcpy(pl_bf.data(), d_pbf, pl_bf.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(&gs, d_sc, sizeof(float), cudaMemcpyDeviceToHost);
    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < K; ++k) {
            uint32_t u2 = (uint32_t) bf[(size_t) (r * K + k)] << 16;
            float fv = 0.0f;
            std::memcpy(&fv, &u2, 4);
            const uint8_t byte = pl_bf[(size_t) (r * (K / 2) + k / 2)];
            const int code = (k & 1) ? byte >> 4 : byte & 15;
            const uint8_t sc = pl_bf[p::scale_offset(rows, K) + (size_t) p::scale_index(r, k / 16, K)];
            const float got = e2m1[code] * basalt::ue4m3_to_fp32_half(sc) * 2.0f * gs;
            const double e = std::fabs((double) got - (double) fv);
            max_abs = std::max(max_abs, e);
            sum_sq_err += e * e;
            sum_sq_ref += (double) fv * (double) fv;
        }
    const double rel_rms = std::sqrt(sum_sq_err / sum_sq_ref);
    // Exact check: BF16 values chosen from the E2M1 grid with fixed scale 1.0 must round-trip with 0 error.
    std::vector<uint16_t> bf_exact((size_t) (rows * K));
    for (size_t i = 0; i < bf_exact.size(); ++i) {
        const float v = (i & 15u) == 0 ? 6.0f : e2m1[rng() & 15u];   // every 16-group has max 6 -> gs = 1/448, sb = 448 (exact!)
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        bf_exact[i] = (uint16_t) (u >> 16);
    }
    cudaMemcpy(d_bf, bf_exact.data(), bf_exact.size() * 2, cudaMemcpyHostToDevice);
    p::from_bf16(d_bf, rows, K, d_pbf, d_sc, nullptr);
    cudaMemcpy(pl_bf.data(), d_pbf, pl_bf.size(), cudaMemcpyDeviceToHost);
    float gs_ex = 0.0f;
    cudaMemcpy(&gs_ex, d_sc, sizeof(float), cudaMemcpyDeviceToHost);
    int bad_bf = 0;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < K; ++k) {
            uint32_t u2 = (uint32_t) bf_exact[(size_t) (r * K + k)] << 16;
            float fv = 0.0f;
            std::memcpy(&fv, &u2, 4);
            const uint8_t byte = pl_bf[(size_t) (r * (K / 2) + k / 2)];
            const int code = (k & 1) ? byte >> 4 : byte & 15;
            const uint8_t sc = pl_bf[p::scale_offset(rows, K) + (size_t) p::scale_index(r, k / 16, K)];
            const float got = e2m1[code] * basalt::ue4m3_to_fp32_half(sc) * 2.0f * gs_ex;
            if (std::fabs(got - fv) > 1e-5f) ++bad_bf;
        }
    const bool bf_ok = bad_bf == 0 && gs > 0.0f && std::fabs((double) gs - amax_ref / (6.0 * 448.0)) < 1e-6 &&
                       rel_rms < 0.12 && max_abs <= 0.51;
    cudaFree(d_bf);
    cudaFree(d_pbf);
    cudaFree(d_sc);
    cudaFree(d_b);
    cudaFree(d_p);
    cudaFree(d_b2);
    const bool ok = bad == 0 && round && bf_ok && cudaGetLastError() == cudaSuccess;
    std::printf("nvfp4 planes from ggml blocks: %s (%d values differ); back to blocks: %s; from_bf16: %s (max_abs %.4f, rel_rms %.4f)\n",
                bad == 0 ? "same values" : "WRONG  FAIL", bad, round ? "bitwise" : "DIFFER  FAIL",
                bf_ok ? "ok" : "FAIL", max_abs, rel_rms);
    return ok ? 0 : 1;
}
