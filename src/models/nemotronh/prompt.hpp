// src/models/nemotronh/prompt.hpp - Nemotron-H prompt path: chunks of up to kChunk rows over FP8 dense/shared
// projections (prefill/fp8_gemm), register-resident FP32 Mamba-2 scan, flash NoPE GQA attention, and NVFP4 gateless
// relu2 routed experts (prefill/moe_fp4).
#pragma once

#include "basalt/models/nemotronh/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

class NemotronHModel;
struct Geometry;

class PromptPath {
public:
    ~PromptPath();
    bool init(const NemotronHModel& m, std::string& err);
    bool begin(cudaStream_t st, std::string& err);
    void end();

    static uint64_t bytes(const Geometry& g);

    /// Runs `rows` (<= kChunk) tokens at positions `pos0..pos0+rows-1`, advancing attention caches and Mamba-2 states in place.
    /// `keep`: the rows of the drafter's tapped layers stay for kept().
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches,
               float* ssm_state, float* conv_state, bool keep, cudaStream_t st);
    /// The last chunk's kept rows from position `pos` on, side by side to the chunk's end (bf16, the tapped layers' of a row together).
    const uint16_t* kept(int64_t pos) const;

private:
    struct Carve;
    void layout(Carve& c, const Geometry& g);
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    void issue(int m_idx);

    const NemotronHModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;
    cudaEvent_t staged_ = nullptr;
    int32_t* io_ = nullptr;

    float *x_ = nullptr, *xn_ = nullptr, *mlp_ = nullptr;
    float *proj_ = nullptr;          // Mamba-2 [C][in_cols] / shared or dense MLP [C][ff] / Attn Q [C][qd]
    float *xbc_ = nullptr;           // Mamba-2 conv output [C][conv_dim]
    float *mamba_y_ = nullptr;       // Mamba-2 scan output [C][d_inner] / Attn out [C][qd]
    float *dt_ = nullptr;            // Mamba-2 dt_raw [C][n_heads]
    float *steps_ = nullptr;         // Mamba-2 scan's steps [C][n_heads][2]
    float *k_ = nullptr, *v_ = nullptr;
    void* act_ = nullptr;            // FP8 activations

    // MoE buffers
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t *ids_ = nullptr, *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr;
    int32_t *tile_off_ = nullptr, *blk_off_ = nullptr;
    void* sort_scr_ = nullptr;
    void *a4x_ = nullptr, *a4h_ = nullptr;
    float *gsx_ = nullptr, *gsh_ = nullptr;
    float *h_ = nullptr, *ex_ = nullptr;
    uint16_t* taps_ = nullptr;       // [C][taps E] the drafter's rows, position p in row p % C
    unsigned long long* tabs_ = nullptr;

    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    bool began_ = false;
    cudaStream_t compute_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {};
};

}  // namespace basalt::models::nemotronh
