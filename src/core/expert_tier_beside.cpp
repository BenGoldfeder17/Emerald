// src/core/expert_tier_beside.cpp - the slots beside the main card's homes where they are mapped in segments: they hold copies in
// the room the caches and the next prompt will take, and give back as much of it as is asked for (ExpertTierSpec::beside_segment).
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

// Which layers have slots beside the base arena, before any opens: with elastic slots those that do not hold every expert already.
void ExpertTier::set_ext_layers() {
    if (ext_per_layer_ > 0) return;
    std::vector<char> full((size_t) n_layers_, 0);
    for (int l = 0; l < n_layers_; ++l) full[(size_t) l] = base_n(l) >= n_expert_;
    beside_ = core::policy::BesideSlots::plan(core::policy::beside_in_part(s_.beside_segment, homes_.main, !peers_.empty(), s_.diag_tier_frozen,
                                                                           any_per_expert(), direct_vram_ssd_, core::vmm::supported()), full);
}

static uint64_t commit_room(const ExpertTierSpec& s) { return s.commit_room ? s.commit_room() : platform::commit_with_growth(); }

uint64_t ExpertTier::ext_row_bytes() const {
    uint64_t n = 0;
    for (const int l : beside_.layers) n += (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
    return n;
}

// The whole rows inside what is mapped, with the bytes a kernel's last loads read past the last slot.
int64_t ExpertTier::beside_mapped_rows() const {
    const int64_t bytes = ext_.mapped_bytes() - (int64_t) core::ExpertCache::kReadPast;
    return bytes > 0 ? ext_.slots_within(bytes) / ext_step() : 0;
}

int64_t ExpertTier::beside_fits(uint64_t free_bytes) const {
    if (!elastic() || beside_.layers.empty()) return 0;
    const uint64_t least = free_floor_ + s_.beside_segment;   // (the last segment ends past the last slot)
    return core::policy::beside_rows(free_bytes, least + s_.beside_keep, least, commit_room(s_), ext_row_bytes(), ext_per_layer_, ext_least_,
                                     ext_per_layer_ > 0 ? std::min(ext_n_, ext_most_) : ext_n_);
}

// The rows the card has room for in part, whatever the commit charge is now (beside_fits asks it at each opening). The caches' cells and
// the prompt's room are theirs, which the slots of a tier that closes them whole (ext_least_) leave free. `modules`: what the kernels not
// loaded yet will take.
int64_t ExpertTier::beside_plan(uint64_t free_bytes, uint64_t modules) {
    const uint64_t row = ext_row_bytes();
    ext_least_ = core::policy::grow_slots(free_bytes, reserve_ + modules, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
    // (the last segment ends past the last slot)
    const uint64_t keep = free_floor_ + reserve_elastic_ + s_.beside_segment + s_.beside_keep + modules;
    return core::policy::grow_slots(free_bytes, keep, 0, row, per_layer_, n_expert_, cap_per_layer_);
}

uint64_t ExpertTier::beside_owed(uint64_t free_bytes) const {
    return elastic() && ext_per_layer_ > 0 ? core::policy::beside_owed(free_bytes, free_floor_, s_.beside_keep, commit_room(s_), ext_row_bytes(), ext_per_layer_, ext_least_)
                                          : 0;
}

// Maps the rows that are free again, zeroed and empty. False when none came.
bool ExpertTier::extend_beside() {
    if (ext_per_layer_ >= ext_most_ || beside_.layers.empty()) return false;
    const double t0 = platform::now_us();
    settle();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::settle_allocations(why) || !core::device_memory(-1, free_b, total_b, why)) {
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier: cannot read the free memory for its slots beside the homes: %s", why.c_str());
        return false;
    }
    const int64_t width = ext_step(), had = ext_per_layer_;
    const int64_t want = had + beside_fits(free_b);
    if (want <= had) return false;
    const int64_t seg = ext_.segment_bytes(), need = ext_.bytes_of(want * width) + (int64_t) core::ExpertCache::kReadPast;
    std::string err;
    const bool ok = ext_.grow(want == ext_most_ ? INT64_MAX : (need + seg - 1) / seg * seg, err);
    const int64_t rows = std::min(want, beside_mapped_rows());
    if (!ok) basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of %lld slots per layer beside its homes: %s", (long long) rows, (long long) want, err.c_str());
    if (rows <= had) return false;
    // zeroed as at the start: an empty slot must hold finite values, for what a kernel reads past the slot before it
    const int64_t from = ext_.bytes_of(had * width), to = ext_.bytes_of(rows * width) + (int64_t) core::ExpertCache::kReadPast;
    if (cudaMemsetAsync(ext_.device_slot(0) + from, 0, (size_t) (to - from), copy_stream_) != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier: its slots beside the homes cannot be cleared and stay closed");
        return false;
    }
    ext_per_layer_ = rows;
    owner_.resize((size_t) slot_total(), -1);
    busy_.resize((size_t) slot_total(), 0);
    opened_ = rows - had;
    opened_t0_ = t0;
    return true;
}

// Leaves the first `rows` rows: each layer's experts worth most move there, the others leave the card.
void ExpertTier::trim_beside(int64_t rows) {
    rows = std::max<int64_t>(rows, 0);
    if (rows >= ext_per_layer_) return;
    const double t0 = platform::now_us();
    settle();
    const int64_t n = ext_per_layer_, width = ext_step();
    std::vector<int32_t> own((size_t) n);
    std::vector<std::pair<int64_t, int64_t>> move;
    for (const int l : beside_.layers) {
        const size_t base = (size_t) l * n_expert_;
        for (int64_t k = 0; k < n; ++k) own[(size_t) k] = owner_[(size_t) ext_slot(l, k)];
        core::policy::slots_to_keep(own.data(), n, rows, &ram_idx_[base], looks_.empty() ? nullptr : &looks_[base], &stamp_[base], move);
        for (const auto& [from, to] : move) {
            const int64_t src = ext_slot(l, from), dst = ext_slot(l, to);
            const int32_t e = owner_[(size_t) src], out = owner_[(size_t) dst];
            if (cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr((int32_t) dst)), slot_ptr((int32_t) src), blob_bytes_at(l, e),
                                cudaMemcpyDeviceToDevice, copy_stream_) != cudaSuccess) {
                (void) cudaGetLastError();   // it leaves the card with its slot
                continue;
            }
            if (out >= 0) res_[base + (size_t) out] = -1;
            owner_[(size_t) dst] = e;
            res_[base + (size_t) e] = (int32_t) dst;
            owner_[(size_t) src] = -1;
        }
        recall(l, ext_slot(l, rows), n - rows, width);
        for (int64_t k = rows; k < n; ++k)
            if (const int32_t o = owner_[(size_t) ext_slot(l, k)]; o >= 0) res_[base + (size_t) o] = -1;
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier trim sync: %s", cudaGetErrorString(ce));
        tier_failed_ = true;
    }
    ext_per_layer_ = rows;
    owner_.resize((size_t) slot_total());
    busy_.resize((size_t) slot_total());
    std::string err;
    const int64_t keep = rows > 0 ? ext_.bytes_of(rows * width) + (int64_t) core::ExpertCache::kReadPast : 0;
    if (!ext_.shrink(keep, err)) basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not give back its slots beside the homes: %s", err.c_str());
    basalt::log::info(s_.area.c_str(), "VRAM expert tier keeps %lld of %lld slots a layer beside its homes (%.0f ms)", (long long) rows, (long long) n,
                      (platform::now_us() - t0) / 1e3);
}

void ExpertTier::take_places(int layer, const int32_t* count, std::vector<Taken>& out) {
    out.clear();
    if (cover_ <= 0 || !s_.lone_copies || s_.diag_tier_frozen) return;
    const size_t base = (size_t) layer * n_expert_;
    std::vector<std::pair<int, int>> in_out;
    core::policy::places_to_take(&ram_idx_[base], &res_[base], &stamp_[base], count, n_expert_, in_out);
    for (const auto& [in, gone] : in_out) {
        ram_idx_[base + (size_t) in] = ram_idx_[base + (size_t) gone];
        ram_idx_[base + (size_t) gone] = -1;
        out.push_back({in, ram_ptr(layer, in)});
    }
    std::vector<int> held;
    for (int e = 0; e < n_expert_; ++e)
        if (count[e] > 0 && pinned(layer, e)) held.push_back(e);
    std::stable_sort(held.begin(), held.end(), [&](int a, int b) { return count[a] < count[b]; });
    for (const int e : held) stamp_[base + (size_t) e] = ++tick_;
}

void ExpertTier::void_place(int layer, int expert) {
    int32_t& place = ram_idx_[(size_t) layer * n_expert_ + (size_t) expert];
    if (place < 0) return;
    if (vacant_ram_.empty()) vacant_ram_.resize((size_t) n_layers_);
    vacant_ram_[(size_t) layer].push_back(place);
    place = -1;
}

bool ExpertTier::yield_beside(uint64_t bytes, uint64_t per_slot) {
    if (!elastic() || ext_per_layer_ == 0) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    const uint64_t want = bytes + free_floor_ + s_.beside_keep;
    if (free_b >= want) return true;
    trim_beside(ext_per_layer_ - core::policy::rows_to_close(want - free_b, ext_row_bytes(), per_slot, (uint64_t) ext_.segment_bytes(), ext_per_layer_));
    if (!core::settle_allocations(why)) basalt::log::warn(s_.area.c_str(), "VRAM expert tier: %s", why.c_str());
    return true;
}

bool ExpertTier::give_beside(uint64_t bytes) {
    if (!elastic() || ext_per_layer_ == 0) return false;
    trim_beside(ext_per_layer_ - core::policy::rows_to_close(bytes, ext_row_bytes(), 0, 0, ext_per_layer_));
    std::string why;
    if (!core::settle_allocations(why)) basalt::log::warn(s_.area.c_str(), "VRAM expert tier: %s", why.c_str());
    return true;
}

int64_t ExpertTier::check_places(std::string& err) {
    if (!await_reads(err)) return -1;
    int64_t n = 0, wrong = 0;
    for (int l = 0; l < n_layers_; ++l)
        for (int e = 0; e < n_expert_; ++e) {
            if (!pinned(l, e) || !file_.data()) continue;
            const bool same = std::memcmp(ram_ptr(l, e), file_.data() + blob_off_at(l, e), (size_t) blob_bytes_at(l, e)) == 0;
            if (!same && ++wrong == 1) err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " is not the pack's";
            ++n;
        }
    return wrong ? -1 : n;
}

}  // namespace basalt::core
