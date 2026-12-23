// src/models/mistral5/expert_stage.cpp - see expert_stage.hpp.
#include "models/mistral5/expert_stage.hpp"

#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <cstring>

namespace basalt::models::mistral5 {

ExpertStage::~ExpertStage() {
    crew_.stop();
    if (tab_) cudaFreeHost(tab_);
}

std::unique_ptr<ExpertStage> ExpertStage::make(int n_expert, uint64_t slot_bytes, int slots, int helpers) {
    std::unique_ptr<ExpertStage> s(new ExpertStage());
    s->stride_ = (slot_bytes + 255) / 256 * 256;
    s->slots_ = slots;
    const size_t tab_bytes = (size_t) n_expert * sizeof(unsigned long long);
    if (!s->mem_.allocate(s->stride_ * (uint64_t) slots, /*pin=*/true, /*huge=*/true, /*all_devices=*/false) ||
        !s->mem_.allocation_pinned() ||
        cudaHostAlloc((void**) &s->tab_, tab_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &s->tab_dev_, s->tab_, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::memset(s->tab_, 0, tab_bytes);
    s->held_.reserve((size_t) slots);
    s->copies_.reserve((size_t) slots);
    s->crew_.start(helpers);
    return s;
}

void ExpertStage::begin() {
    for (const int e : held_) tab_[e] = 0;
    held_.clear();
    copies_.clear();
}

bool ExpertStage::add(int e, const uint8_t* blob, uint64_t bytes) {
    if ((int) held_.size() >= slots_ || bytes > stride_ || blob == nullptr) return false;
    copies_.push_back({mem_.data() + held_.size() * stride_, blob, bytes});
    held_.push_back(e);
    return true;
}

void ExpertStage::commit() {
    if (copies_.empty()) return;
    at_.clear(), bytes_.clear();
    for (const core::CopyCrew::Copy& c : copies_) {
        at_.push_back(c.src);
        bytes_.push_back(c.bytes);
    }
    platform::advise_willneed(at_.data(), bytes_.data(), at_.size());   // the drive reads them side by side
    crew_.run(copies_);
    for (size_t i = 0; i < held_.size(); ++i) tab_[held_[i]] = (unsigned long long) (uintptr_t) copies_[i].dst;
    copied_ += (int64_t) held_.size();
}

}  // namespace basalt::models::mistral5
