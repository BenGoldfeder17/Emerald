// src/models/nemotronh/model.hpp - loaded Nemotron-H (Cascade-3) pack: hybrid Mamba-2, NoPE GQA Attention, MoE (NVFP4
// gateless relu2 routed experts via ExpertTier + FP8 shared expert), and optional dense MLP layers.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/nemotronh/kernels.hpp"
#include "models/nemotronh/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

constexpr int64_t kDefaultContext = 8192;
constexpr int kChunk = 2048;

/// FP8 E4M3 matrix [rows][K] + device FP32 scale (per-matrix, or per-row for lm_head).
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
};

struct LayerWeights {
    LayerKind kind = LayerKind::Mamba;
    int kind_idx = 0;                        ///< ordinal within Mamba / Attn / Moe / Mlp layers
    const float* norm = nullptr;             ///< [E] pre-norm weight

    // Mamba-2
    Mat mamba_in;                            ///< [d_inner + conv_dim, E] FP8
    const uint16_t* mamba_dt = nullptr;      ///< [n_heads, E] BF16
    Mat mamba_out;                           ///< [E, d_inner] FP8
    const float* conv_w = nullptr;           ///< [conv_dim, conv_kernel] F32
    const float* conv_b = nullptr;           ///< [conv_dim] F32 (nullable)
    const float* ssm_a = nullptr;            ///< [n_heads] F32 (-exp(A_log))
    const float* dt_bias = nullptr;          ///< [n_heads] F32
    const float* ssm_d = nullptr;            ///< [n_heads] F32
    const float* ssm_norm = nullptr;         ///< [d_inner] F32

    // Attention (NoPE GQA)
    Mat q, k, v, o;

    // MoE
    const float* router = nullptr;           ///< [n_expert, E] F32
    const float* router_bias = nullptr;      ///< [n_expert] F32
    Mat shared_up, shared_down;
    int gu_type = 0, d_type = 0;
    size_t blob_bytes = 0;

    // Dense MLP ('-')
    Mat mlp_up, mlp_down;
};

struct ExpertRoom {
    uint64_t one_each = 0, slot = 0;
};

class PromptPath;
class TierExperts;
struct DraftWeights;

/// Dry-run memory plan (--gpu-plan).
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class NemotronHModel final : public model::LoadedModel {
public:
    NemotronHModel();
    ~NemotronHModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const uint16_t* embedding() const { return embd_dev_; }
    const Mat& head() const { return head_; }
    const float* output_norm() const { return output_norm_; }
    /// The pack holds a drafter and it is loaded (drafter.hpp; --spec 2 or more). Without it geo().draft is empty.
    bool has_drafter() const { return draft_ != nullptr; }
    const DraftWeights& drafter() const { return *draft_; }

    KvType kv_type() const { return kv_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    std::weak_ptr<void>& shared() { return shared_; }

    core::ExpertTier* tier() const { return tier_.get(); }
    TierExperts* experts() const { return experts_.get(); }
    int stage_experts() const { return stage_experts_; }
    uint64_t stage_slot() const { return stage_slot_; }
    bool experts_off() const;
    int rec_rows() const;
    int window_rows() const;

    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    uint64_t embedding_bytes() const { return (uint64_t) pack_.geo.n_vocab * (uint64_t) pack_.geo.n_embd * 2; }
    bool embedding_in_ram() const { return embd_host_ != nullptr; }

    core::SharedKvPool& kv_pool() { return kv_pool_; }
    cudaStream_t clear_stream() const { return clear_stream_; }
    void set_least(uint64_t bytes) { least_ = bytes; }
    uint64_t position_bytes() const;

private:
    ExpertRoom expert_room() const;
    bool open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads, std::string& err);
    uint64_t pool_room() const;
    float* small_f32(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    uint16_t* small_bf16(const std::string& name, uint64_t elems, core::LoadPlan& reads, int file, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err,
             bool per_row = false);
    void* device_buf(uint64_t bytes);
    bool load_drafter(core::LoadPlan& reads, int file, std::string& err);   // drafter_load.cpp

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<void*> dev_;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    Mat head_;
    float* output_norm_ = nullptr;
    std::unique_ptr<DraftWeights> draft_;
    uint64_t weight_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;

    std::unique_ptr<core::ExpertTier> tier_;
    std::unique_ptr<TierExperts> experts_;
    float* tier_rows_ = nullptr;
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;

    int64_t kv_floor_ = 0;
    core::SharedKvPool kv_pool_;
    cudaStream_t clear_stream_ = nullptr;
    uint64_t least_ = 0, pool_spare_ = 0, floor_extra_ = 0;
    core::KvFloorShape floor_shape_;
};

std::unique_ptr<model::ModelSession> make_session(NemotronHModel& model, std::string& err);

constexpr uint64_t kSessionGraphs = 48ull << 20;
uint64_t pool_fixed_bytes(const Geometry& g, int rec_rows = kLoneRows);
std::vector<uint64_t> pool_cell_sizes(const Geometry& g, KvType kv);
uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv, int rec_rows = kLoneRows);
uint64_t shared_bytes(const Geometry& g, int sessions);
uint64_t attach_bytes(const Geometry& g, int sessions);
core::KvFloorShape kv_floor_shape(const Geometry& g, const std::vector<ExpertLayer>& experts, KvType kv, int64_t context, int sessions,
                                  uint64_t gran);

}  // namespace basalt::models::nemotronh
