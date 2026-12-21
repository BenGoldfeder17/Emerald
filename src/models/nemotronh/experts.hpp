// src/models/nemotronh/experts.hpp - Nemotron-H routed experts via core::ExpertTier (device tables + off-card doorbell).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/models/nemotronh/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::models::nemotronh {

class NemotronHModel;

/// Manages the per-MoE-layer device expert tables and optional host CPU fallback via mapped doorbell.
/// Layer index `m` is the MoE layer ordinal in [0, geo().n_moe).
class TierExperts {
public:
    ~TierExperts();
    static std::unique_ptr<TierExperts> make(const NemotronHModel& m, core::ExpertTier& tier, float* rows, std::string& err);

    bool off_card() const;
    const unsigned long long* tab(int m) const;

    bool begin_window(cudaStream_t stream, std::string& err);
    void ring(int m, int rows, const float* xn, const int32_t* ids, cudaStream_t stream);
    void merge(int m, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    void issue_copies();
    void end_window(int rows, cudaStream_t stream);
    bool prompt_begin(cudaStream_t stream, std::string& err);
    bool failed(std::string& err) const;

private:
    struct Impl;
    TierExperts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::nemotronh
