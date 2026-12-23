// src/models/mistral5/expert_stage.hpp - the places where a decode window's experts that only the file holds pass through.
//
// On an integrated GPU the card's kernels read the machine's RAM as they read their own memory. A layer's visit of the
// doorbell then copies the experts it needs from the mapped pack into these page-locked places, and the card computes them
// from there: the CPU copies and computes nothing. The places are one visit's at a time: the next layer rings after the
// kernels that read them, and so does a layer that needs more experts than there are places, for the rest of them
// (moe_more). So no expert's rows ever have the CPU's rounding, whatever a window asks for.
#pragma once

#include "basalt/core/copy_crew.hpp"
#include "basalt/core/ram_load.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::models::mistral5 {

class ExpertStage {
public:
    static constexpr int kSlots = 64, kMostSlots = 160;   ///< places at least, and at most without a RAM budget
    static constexpr int kHelpers = 5;    ///< copying threads beside the doorbell's

    /// The places for windows of `pairs` (row, slot) pairs within a RAM budget (0: none): one a pair where an eighth of the
    /// budget holds them. Every further visit a window could need costs its launches, needed or not (0.15 ms a layer on the N1X).
    static constexpr int places(uint64_t budget, uint64_t slot_bytes, int pairs, int n_expert) {
        const uint64_t room = budget && slot_bytes ? budget / 8 / slot_bytes : (uint64_t) kMostSlots;
        const int most = pairs < n_expert ? pairs : n_expert;
        const int n = room < (uint64_t) most ? (int) room : most;
        return n > kSlots ? n : kSlots;
    }

    ~ExpertStage();
    /// Places for `slots` blobs of `slot_bytes` each; null when the RAM cannot be page-locked for the card.
    static std::unique_ptr<ExpertStage> make(int n_expert, uint64_t slot_bytes, int slots, int helpers);

    /// A layer: begin() forgets the experts of the one before, add() asks for expert e (once each; false: a blob no place takes).
    /// Then a fill() a visit: it empties the table, copies the next `slots()` experts asked for and writes where they lie
    /// into the table. True: more of them wait for another. The caller answers the bell after fill().
    void begin();
    bool add(int e, const uint8_t* blob, uint64_t bytes);
    bool fill();

    /// Mapped [n_expert], as the card reads it: where an expert of the visit lies, 0 for the others.
    const unsigned long long* table() const { return tab_dev_; }
    int slots() const { return slots_; }
    int64_t copied() const { return copied_; }
    int64_t refills() const { return refills_; }   ///< visits beyond a layer's first

private:
    ExpertStage() = default;
    core::RamAllocation mem_;
    core::CopyCrew crew_;
    uint64_t stride_ = 0;
    int slots_ = 0;
    unsigned long long* tab_ = nullptr;
    unsigned long long* tab_dev_ = nullptr;
    struct Want {
        int e;
        const uint8_t* blob;
        uint64_t bytes;
    };
    std::vector<Want> want_;                     // the layer's experts, those before next_ copied
    size_t next_ = 0;
    std::vector<int> held_;                      // the visit's experts, by place
    std::vector<core::CopyCrew::Copy> copies_;
    std::vector<const void*> at_;                // the prefetch's ranges
    std::vector<uint64_t> bytes_;
    int64_t copied_ = 0, refills_ = 0;
};

}  // namespace basalt::models::mistral5
