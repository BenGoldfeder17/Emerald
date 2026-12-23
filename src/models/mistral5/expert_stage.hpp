// src/models/mistral5/expert_stage.hpp - the places where a decode window's experts that only the file holds pass through.
//
// On an integrated GPU the card's kernels read the machine's RAM as they read their own memory. A layer's visit of the
// doorbell then copies the experts it needs from the mapped pack into these page-locked places, and the card computes them
// from there: the CPU copies and computes nothing. The places are one layer's at a time: the next layer rings
// after the kernels that read them.
#pragma once

#include "basalt/core/copy_crew.hpp"
#include "basalt/core/ram_load.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::models::mistral5 {

class ExpertStage {
public:
    static constexpr int kSlots = 64;     ///< distinct experts a visit can copy; the CPU pool computes any beyond them
    static constexpr int kHelpers = 5;    ///< copying threads beside the doorbell's

    ~ExpertStage();
    /// Places for `slots` blobs of `slot_bytes` each; null when the RAM cannot be page-locked for the card.
    static std::unique_ptr<ExpertStage> make(int n_expert, uint64_t slot_bytes, int slots, int helpers);

    /// A visit: begin() empties the table, add() gives expert e a place (false: every place is taken), commit() copies and
    /// fills the table. The caller answers the bell after commit().
    void begin();
    bool add(int e, const uint8_t* blob, uint64_t bytes);
    void commit();

    /// Mapped [n_expert], as the card reads it: where an expert of the visit lies, 0 for the others.
    const unsigned long long* table() const { return tab_dev_; }
    int slots() const { return slots_; }
    int64_t copied() const { return copied_; }

private:
    ExpertStage() = default;
    core::RamAllocation mem_;
    core::CopyCrew crew_;
    uint64_t stride_ = 0;
    int slots_ = 0;
    unsigned long long* tab_ = nullptr;
    unsigned long long* tab_dev_ = nullptr;
    std::vector<int> held_;                      // the visit's experts, by place
    std::vector<core::CopyCrew::Copy> copies_;
    std::vector<const void*> at_;                // the prefetch's ranges
    std::vector<uint64_t> bytes_;
    int64_t copied_ = 0;
};

}  // namespace basalt::models::mistral5
