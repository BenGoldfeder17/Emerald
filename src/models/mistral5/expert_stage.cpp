// src/models/mistral5/expert_stage.cpp - see expert_stage.hpp.
#include "models/mistral5/expert_stage.hpp"

#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
    s->want_.reserve((size_t) n_expert);
    s->held_.reserve((size_t) slots);
    s->copies_.reserve((size_t) slots);
    s->at_.reserve((size_t) slots);
    s->bytes_.reserve((size_t) slots);   // so that fill, on the doorbell's thread, never allocates
    s->crew_.start(helpers);
    return s;
}

void ExpertStage::begin() {
    want_.clear();
    next_ = 0;
}

bool ExpertStage::add(int e, const uint8_t* blob, uint64_t bytes) {
    if (bytes > stride_ || blob == nullptr) return false;
    want_.push_back({e, blob, bytes});
    return true;
}

bool ExpertStage::fill() {
    for (const int e : held_) tab_[e] = 0;
    held_.clear(), copies_.clear();
    refills_ += next_ > 0;
    for (const size_t end = std::min(want_.size(), next_ + (size_t) slots_); next_ < end; ++next_) {
        const Want& w = want_[next_];
        copies_.push_back({mem_.data() + held_.size() * stride_, w.blob, w.bytes});
        held_.push_back(w.e);
    }
    if (copies_.empty()) return false;
    at_.clear(), bytes_.clear();
    for (const core::CopyCrew::Copy& c : copies_) {
        at_.push_back(c.src);
        bytes_.push_back(c.bytes);
    }
    platform::advise_willneed(at_.data(), bytes_.data(), at_.size());   // the drive reads them side by side
    crew_.run(copies_);
    for (size_t i = 0; i < held_.size(); ++i) tab_[held_[i]] = (unsigned long long) (uintptr_t) copies_[i].dst;
    copied_ += (int64_t) held_.size();
    return next_ < want_.size();
}

}  // namespace basalt::models::mistral5
