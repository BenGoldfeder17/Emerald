// src/models/qwen4exp/serve/kept.cpp - the running states a prompt read keeps on its way for the tail checkpoints
// (--prompt-cache-tail, --prompt-cache-every): their points, their device memory and what a checkpoint takes from them.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/lent_memory.hpp"
#include "engine.hpp"
#include "tail_points.hpp"

namespace basalt::models::qwen4exp::serve {

// One card reads the prompt here: across cards each stage passes a point at a time of its own.
bool Engine::keeps_states() const { return stages.empty() && !peer.valid() && xpeers.empty() && !split_ready; }

// The points the request's read keeps.
void Engine::kept_plan(int b, const basalt::model::PrefillRequest& r) {
    static_assert(basalt::prefill::kKeptRowGrid == basalt::model::ModelSession::kKeepShort);
    kept_drop();
    if (r.tail_turn <= 0 || !keeps_states()) return;
    kept_wanted_ = tail_points(r.tail_from, r.tail_turn, r.tail_keep, o.prompt_cache_every);
    kept_wanted_.insert(kept_wanted_.end(), r.keep, r.keep + r.n_keep);   // and those the server asks for (a changed message)
    std::sort(kept_wanted_.begin(), kept_wanted_.end());
    kept_wanted_.erase(std::unique(kept_wanted_.begin(), kept_wanted_.end()), kept_wanted_.end());
    kept_from_ = r.tail_from;
    kept_slot_ = b;
    // no state inside a picture's rows: it could be continued only with the rest of them
    if (!mrope_host.empty())
        std::erase_if(kept_wanted_, [&](int64_t p) {
            return std::any_of(vis_slot[(size_t) b].imgs.begin(), vis_slot[(size_t) b].imgs.end(),
                               [&](const VisImg& im) { return p > im.start && p - basalt::prefill::kKeptRowGrid < im.start + im.n; });
        });
}

// The memory for the points in [a, a + n), once the read's own buffers are laid out: only what the card has free above the reserve
// and the headroom, so no read takes a shorter chunk or lends an expert's slot for them. Without it the read keeps none.
void Engine::kept_take(int64_t a, int64_t n) {
    std::vector<basalt::prefill::KeptState> want;
    for (const int64_t p : kept_wanted_)
        if (p >= a && p < a + n && p > kept_from_) want.push_back({.at = p});
    if (want.empty()) return;
    std::vector<basalt::core::DeviceRegion> regions;
    std::string err;
    if (!stage_regions(0, kept_slot_, regions, err)) return;
    const size_t bytes = basalt::core::RunningState::sum(regions);
    if (bytes == 0) return;
    const basalt::core::OnDevice on(home_dev());
    size_t free_b = 0, total_b = 0;
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) + kOwnHeadroom;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    // the deepest points first, when there is no room for all
    const uint64_t room = free_b > floor ? (free_b - floor) / bytes : 0;
    if (room < want.size()) want.erase(want.begin(), want.end() - (std::ptrdiff_t) room);
    if (want.empty()) return;
    // (what the n-gram table holds of the card counts as free above)
    if (!basalt::core::take_device_memory(want.size() * bytes, [&] { return cudaMalloc(&kept_mem_, want.size() * bytes) == cudaSuccess; })) {
        (void) cudaGetLastError();
        kept_mem_ = nullptr;
        return;
    }
    for (size_t i = 0; i < want.size(); ++i) want[i].to = static_cast<uint8_t*>(kept_mem_) + i * bytes;
    kept_bytes_ = bytes;
    sp.keep_states(std::move(want), kept_from_);
}

void Engine::kept_drop() {
    kept_wanted_.clear();
    sp.keep_states({}, 0);
    if (kept_mem_ == nullptr) return;
    const basalt::core::OnDevice on(home_dev());
    (void) cudaDeviceSynchronize();   // a checkpoint's copy out of it may still run
    (void) cudaFree(kept_mem_);
    kept_mem_ = nullptr;
}

std::vector<int64_t> Engine::kept_at(int b) const {
    std::vector<int64_t> out;
    if (kept_mem_ == nullptr || kept_slot_ != b) return out;
    for (const basalt::prefill::KeptState& k : sp.kept_states())
        if (k.pos > 0) out.push_back(k.pos);
    return out;
}

// the state kept at `pos`, as slot_running_state gives the one at the read's end: the same head, and the regions' bytes in one piece
bool Engine::slot_kept_state(int b, int64_t pos, basalt::core::RunningState& s, std::string& e) {
    for (const basalt::prefill::KeptState& k : sp.kept_states()) {
        if (kept_mem_ == nullptr || kept_slot_ != b || k.pos != pos) continue;
        running_head(b, pos, k.ple_prev, s.head);
        s.regions = {{k.to, kept_bytes_}};
        s.stream = nullptr;
        return true;
    }
    e = "no state kept at that position";
    return false;
}

}  // namespace basalt::models::qwen4exp::serve
