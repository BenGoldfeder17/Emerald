// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/cell_copy.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
}

// The rows of slots beside the homes that hold `bytes` go back to the card, between two windows.
bool Session::close_beside(uint64_t bytes, std::string& err) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    if (!m_.tier()->give_beside(bytes)) return true;
    m_.tier()->settle();
    return m_.experts()->prompt_begin(stream_, err) && cudaStreamSynchronize(stream_) == cudaSuccess;
}

// What those slots owe the machine: another program took memory of the card, whose own is all an integrated GPU has before it takes
// Windows' RAM, or the commit charge is short. Looked at four times a second.
bool Session::yield_room(std::string& err) {
    core::ExpertTier* const tier = m_.tier();
    const auto now = std::chrono::steady_clock::now();
    prompt_->room_used = now;
    if (!tier || !tier->elastic() || !tier->has_ext() || prompt_->aside || prompt_->began()) return true;
    if (now - prompt_->room_seen < std::chrono::milliseconds(250)) return true;
    prompt_->room_seen = now;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    const uint64_t owed = tier->beside_owed(free_b);
    return owed == 0 || close_beside(owed, err);
}

// The same without a request. After a minute all the rows close that can (ExpertTier::beside_past): what a program started then takes at
// once would come out of Windows' RAM before any look at it. The next request opens them again (kv_room_take).
bool Session::yield_idle() {
    constexpr auto kIdle = std::chrono::seconds(60);
    core::ExpertTier* const tier = m_.tier();
    if (m_.tp2() || !tier || !tier->elastic() || prompt_->aside) return false;
    const core::OnDevice on(m_.device());
    std::string err;
    if (prompt_->began() && !prompt_end(err)) {   // a read whose client went away left its buffers
        basalt::log::warn("basalt mistral5", "the prompt path of a stopped read: %s", err.c_str());
        return false;
    }
    if (tier->beside_past() == 0) return false;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const uint64_t owed = std::chrono::steady_clock::now() - prompt_->room_used >= kIdle ? tier->beside_past() : tier->beside_owed(free_b);
    if (owed > 0 && !close_beside(owed, err)) {
        basalt::log::warn("basalt mistral5", "the slots beside the homes stay as they are: %s", err.c_str());
        return false;
    }
    return tier->beside_past() > 0;
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err, bool last) {
    if (m_.tp2()) return ensure_tp2(positions, refused, err);
    refused = false;
    if (!yield_room(err)) return false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    core::SharedKvPool& pool = m_.kv_pool();
    {
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room (kv_ensure): the tier's grown slots close, those that can in part no more than the cells need, and
    // stay closed (KvEnsureState::needs_restore), then copies-only tiers lend part or all of their copies, which take back what the
    // cells leave (restore_tier); when expert homes keep nothing lendable, the only conversation on the card eats into the soft
    // prompt reserve down to free_floor() rather than being refused. Beside others it is refused first, so that the server moves
    // the idle ones out; once none is left (`last`) a running reply takes the reserve beside others too.
    struct Card {
        Session& s;
        core::SharedKvPool& pool;
        core::ExpertTier& tier;
        int64_t positions;
        std::string& err;
        std::string why = {};   // the last back's
        uint64_t free_floor() const { return tier.free_floor(); }
        uint64_t prompt_room() const { return s.m_.prompt_room(); }
        bool aside() const { return s.prompt_->aside; }
        uint64_t aside_floor() const { return s.aside_floor(); }
        uint64_t copies() const { return s.m_.experts()->copy_bytes(); }
        bool in_part() const { return tier.elastic(); }
        uint64_t beside() const { return tier.elastic() ? tier.ext_bytes() : 0; }
        bool frozen() const { return tier.frozen(); }
        bool has_homes() const { return tier.main_card_homes() > 0; }
        bool partial_lend() const { return tier.partial_lend(); }
        bool back(uint64_t keep_free) {
            bool short_pool = false;
            why.clear();
            if (!s.pk_.back(positions, pool, s.stream_, short_pool, why, keep_free)) return false;
            s.backed_ = positions;
            return true;
        }
        KvShortage shortage() const {   // `broken`: a map failed for another reason than room
            const std::lock_guard<std::mutex> lk(pool.mu);
            return {s.pk_.growth(positions) > pool.pool.free(), !s.pk_.usable(), pool.pool.taken() > s.pk_.device_backing()};
        }
        bool tables() { return s.m_.experts()->prompt_begin(s.stream_, err) && cudaStreamSynchronize(s.stream_) == cudaSuccess; }
        bool release_copies() { return tables(); }
        bool close_prompt() { return s.prompt_end(err) && cudaStreamSynchronize(s.stream_) == cudaSuccess; }
        bool yield() { return tier.yield_beside(s.pk_.growth(positions), 0); }
        void shrink() { tier.shrink(); }
        bool lend(uint64_t beside) { return tier.lend(s.pk_.growth(positions) + beside); }
        void lend_all(bool lent) {
            std::string r;
            if (lent && !tier.reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier.lend_all();
        }
        bool settle() {
            tier.settle();   // the slots given up are unmapped once their experts' copies landed
            return tables();
        }
        bool restore() { return s.prompt_->restore_tier(s.stream_, err, -1, /*grow=*/false); }
    } card{*this, pool, *m_.tier(), positions, err};
    switch (kv_ensure(card, last)) {
        case KvEnsured::Backed: return true;
        case KvEnsured::Failed: return false;
        case KvEnsured::PoolShort: refused = true; [[fallthrough]];
        case KvEnsured::Broken:
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + card.why;
            return false;
        case KvEnsured::CardShort: break;
    }
    refused = true;
    size_t fr = 0, tot = 0;
    if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
    err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
          " MiB, " + std::to_string(fr >> 20) + " MiB free): " + card.why +
          "; a smaller --max-context leaves more for the expert tier";
    return false;
}

model::Result Session::ensured(int64_t positions, bool last) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err, last)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

// (the tensor pair keeps no prompt reserve apart from its store's: nothing more to give than kv_back tried)
model::Result Session::kv_back_last(int64_t positions) {
    if (m_.tp2()) return {model::Status::Refused, {}};
    return ensured(positions, /*last=*/true);
}

uint64_t Session::aside_floor() const { return m_.tier()->free_floor() / 2; }

uint64_t Session::kv_room_wanted(int64_t positions) {
    if (!m_.tp2() && prompt_->aside) {   // a window inside another session's read: only its cells' need, down to the aside floor
        const uint64_t need = positions > backed_ ? pk_.growth(positions) : 0;
        if (need == 0) return 0;
        core::SharedKvPool& pool = m_.kv_pool();
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            if (need > pool.pool.free()) return need - pool.pool.free();
        }
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;   // (ensure says what is wrong)
        }
        const uint64_t want = need + aside_floor();
        return want > free_b ? want - free_b : 0;
    }
    if (m_.tp2() ? tp_prompt_->began() : prompt_->began()) return 0;
    if (m_.tp2()) {
        TpExpertStore* const ex = m_.tp_experts();
        if (!ex) return 0;
        const auto net_grow = [](uint64_t g, uint64_t held) { return g > held ? g - held : 0; };
        size_t fr[2] = {}, tot[2] = {};
        bool ok[2] = {};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice on(m_.device(0));
                ok[0] = core::gpu_mem_info(&fr[0], &tot[0]) == cudaSuccess;
                if (!ok[0]) cudaGetLastError();
            },
            [&] {
                ok[1] = core::gpu_mem_info(&fr[1], &tot[1]) == cudaSuccess;
                if (!ok[1]) cudaGetLastError();
            });
        if (!ok[0] || !ok[1]) return 0;
        // Held reservoir floor pages serve growth without allocating new device VRAM.
        const uint64_t grow0 = positions > backed_ ? net_grow(pk_.growth(positions), m_.kv_pool(0).reservoir.free_bytes()) : 0;
        const uint64_t grow1 = positions > backed_ ? net_grow(r1_.pk.growth(positions), m_.kv_pool(1).reservoir.free_bytes()) : 0;
        const uint64_t after0 = fr[0] > grow0 ? fr[0] - grow0 : 0;
        const uint64_t after1 = fr[1] > grow1 ? fr[1] - grow1 : 0;
        if (const uint64_t closed = ex->closed_wanted(after0, after1); closed > 0) return closed;
        if (!ex->frozen()) {
            const uint64_t fl = ex->free_floor();
            uint64_t need = 0;
            if (grow0 > 0 && fr[0] < fl + grow0) need = std::max(need, fl + grow0 - fr[0]);
            if (grow1 > 0 && fr[1] < fl + grow1) need = std::max(need, fl + grow1 - fr[1]);
            if (need > 0) return need;
        }
        return 0;
    }
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    free_b += m_.experts()->copy_bytes() + (t->elastic() ? t->ext_bytes() : 0);   // (those give way to cells: kv_ensure)
    const uint64_t after = free_b > grow ? free_b - grow : 0;
    if (const uint64_t closed = t->closed_wanted(after); closed > 0) return closed;
    if (!t->frozen() && grow > 0 && free_b < t->free_floor() + grow) return t->free_floor() + grow - free_b;
    return 0;
}

void Session::kv_trim(int64_t positions) {
    if (m_.tp2()) {
        kv_trim_tp2(positions);
        return;
    }
    positions = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, positions);
    if (m_.vram_loan()) {
        if (positions == 0) stale_ = false;
        return;   // keep the backing promised to this slot for the duration of the loan
    }
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

bool Session::evict_graphs(int64_t keep_keys) {
    const core::OnDevice on(m_.device());
    bool removed = false;
    if (keep_keys < 0) {
        removed = !graphs_.empty() || !ds_.graphs.empty();
        graphs_.clear();
        ds_.graphs.clear();
        nocapture_.clear();
        ds_nocapture_.clear();
    } else {
        for (auto it = graphs_.begin(); it != graphs_.end();) {
            if (single_window_graph_keys(it->first) != keep_keys) {
                it = graphs_.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        for (auto it = ds_.graphs.begin(); it != ds_.graphs.end();) {
            if (draft_graph_keys(it->first) != keep_keys) {
                it = ds_.graphs.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        if (removed) {
            nocapture_.clear();
            ds_nocapture_.clear();
        }
    }
    if (removed) (void) cudaDeviceGraphMemTrim(m_.device());
    return removed;
}

void Session::kv_room_take() {
    if (m_.tp2() ? tp_prompt_->began() : prompt_->began()) return;
    if (m_.tp2()) {
        TpExpertStore* const ex = m_.tp_experts();
        if (!ex || ex->closed_wanted(0, 0) == 0) return;
        size_t fr[2] = {}, tot[2] = {};
        bool ok[2] = {};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice on(m_.device(0));
                ok[0] = core::gpu_mem_info(&fr[0], &tot[0]) == cudaSuccess;
                if (!ok[0]) cudaGetLastError();
            },
            [&] {
                ok[1] = core::gpu_mem_info(&fr[1], &tot[1]) == cudaSuccess;
                if (!ok[1]) cudaGetLastError();
            });
        if (!ok[0] || !ok[1] || (fr[0] <= ex->free_floor() && fr[1] <= ex->free_floor())) return;
        m_.tp_worker().run_pair(
            [&] { const core::OnDevice on(m_.device(0)); cudaDeviceSynchronize(); },
            [&] { cudaDeviceSynchronize(); });
        const uint64_t before = ex->gpu_bytes(-1);
        std::string r, e;
        if (!ex->reclaim(m_.tp_worker(), r, true)) {
            basalt::log::warn("basalt mistral5", "the tensor pair's expert copies stay closed: %s", r.c_str());
        } else if (ex->gpu_bytes(-1) != before) {
            if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), e))
                basalt::log::warn("basalt mistral5", "the tensor pair's expert tables after a reclaim: %s", e.c_str());
            else
                m_.tp_worker().run_pair(
                    [&] { const core::OnDevice on(m_.device(0)); cudaStreamSynchronize(stream_); },
                    [&] { cudaStreamSynchronize(r1_.stream); });
        }
        return;
    }
    core::ExpertTier* const t = m_.tier();
    if (!t || !m_.experts() || (!t->elastic() && t->closed_wanted(0) == 0)) return;
    const core::OnDevice on(m_.device());
    if (t->elastic()) {   // the cells took a few rows of slots, and a conversation that left gives them back: not for one or two
        constexpr int64_t kWorthwhile = 4;
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
        if (t->beside_fits(free_b) < kWorthwhile) return;
    } else if (t->main_card_homes() > 0) {   // grown slots open only where they fit beside the prompt's reserve: the next growth would close them again
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        const uint64_t room = m_.prompt_room();
        if (t->closed_wanted(free_b > room ? free_b - room : 0) > 0) return;
    }
    cudaDeviceSynchronize();
    std::string e;
    if (!prompt_->restore_tier(stream_, e)) basalt::log::warn("basalt mistral5", "VRAM expert tier stays closed: %s", e.c_str());
}

std::string Session::kv_pool_line() const {
    char line[200];
    if (m_.tp2()) {
        const core::KvPool& p0 = m_.kv_pool(0).pool;
        const core::KvPool& p1 = m_.kv_pool(1).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f/%.0f of %.0f/%.0f MiB free, this slot backs %.0f/%.0f MiB",
                      (double) p0.free() / 1048576.0, (double) p1.free() / 1048576.0,
                      (double) p0.budget() / 1048576.0, (double) p1.budget() / 1048576.0,
                      (double) pk_.backing() / 1048576.0, (double) r1_.pk.backing() / 1048576.0);
        return line;
    }
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pk_.empty()) return -1;
    if (positions > m_.context()) return 0;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    const int first = pk_.fits_after(positions, m_.kv_pool(), other->pk_);
    if (!m_.tp2() || first == 0) return first;
    if (r1_.pk.empty()) return -1;
    return kv_pair_fits_after(first, r1_.pk.fits_after(positions, m_.kv_pool(1), other->r1_.pk));
}

// The cells and the state are all on the main card (a peer card holds experts only; a tensor pair holds the same cells on
// each card), so the INFO cards= line and basalt_gpu_memory_part_bytes{part="kv"} carry what the slot maps: an idle slot's
// cached conversation too, which basalt_kv_cache_used_tokens leaves out.
std::vector<Session::CardKv> Session::kv_by_card() const {
    if (m_.tp2()) return {{m_.device(0), pk_.backing()}, {m_.device(1), r1_.pk.backing()}};
    return {{m_.device(), pk_.backing()}};
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    if (m_.tp2()) {
        std::vector<CardKv> out;
        if (const uint64_t h0 = m_.kv_pool(0).reservoir.free_bytes(); h0 > 0) out.push_back({m_.device(0), h0});
        if (const uint64_t h1 = m_.kv_pool(1).reservoir.free_bytes(); h1 > 0) out.push_back({m_.device(1), h1});
        return out;
    }
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    const size_t one = gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
    return m_.tp2() ? 4 + 2 * one : one;   // a tensor pair: its 4-byte head, then each card's half of the heads
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    running_view(st);
    return {};
}

void Session::keep_state(uint8_t* to) {
    cudaMemcpyAsync(to, gs_, gs_bytes(), cudaMemcpyDeviceToDevice, stream_);
    cudaMemcpyAsync(to + gs_bytes(), gconv_, gconv_bytes(), cudaMemcpyDeviceToDevice, stream_);
    if (m_.mtp())
        cudaMemcpyAsync(to + gs_bytes() + gconv_bytes(), h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
}

void Session::keep_here(int i, int64_t pos) {
    if (uint8_t* to = prompt_->keep_buf(i, running_bytes())) {
        keep_state(to);
        prompt_->kept(i).pos = pos;
    }
}

std::vector<int64_t> Session::tail_kept() const {
    std::vector<int64_t> out;
    if (stale_ || m_.tp2() || prompt_->kept_by != this) return out;
    for (int i = 0; i < PromptPath::kKept; ++i)
        if (const int64_t p = prompt_->kept(i).pos; p > 0) out.push_back(p);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

model::Result Session::tail_state(int64_t pos, core::RunningState& st) {
    for (int i = 0; !m_.tp2() && i < PromptPath::kKept; ++i) {
        const PromptPath::Kept& k = prompt_->kept(i);
        if (prompt_->kept_by != this || k.pos != pos || !k.at) continue;
        st.regions.push_back({k.at, gs_bytes()});
        st.regions.push_back({k.at + gs_bytes(), gconv_bytes()});
        if (m_.mtp()) st.regions.push_back({k.at + gs_bytes() + gconv_bytes(), (size_t) g_.n_embd * 4});
        st.stream = stream_;
        return {};
    }
    return {model::Status::Error, "mistral5: no state kept at that position"};
}

// The caller has settled the window or completed a whole prompt pass on this stream.
void Session::running_view(core::RunningState& st) const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, conv});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    if (m_.tp2()) {
        st.head = {'T', 'P', '2', 1};
        st.peer_regions.push_back({r1_.gs, gs_floats_ * 4});
        st.peer_regions.push_back({r1_.gconv, conv});
        if (m_.mtp()) st.peer_regions.push_back({r1_.h_last, (size_t) g_.n_embd * 4});
        st.peer_stream = r1_.stream;
        st.peer_device = m_.device(1);
    }
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    if (pos > cells_valid_) return {model::Status::Error, "mistral5: restored checkpoint past valid cells"};
    if (m_.tp2() && (!head || head[0] != 'T' || head[1] != 'P' || head[2] != '2' || head[3] != 1))
        return {model::Status::Error, "mistral5: the checkpoint is not a tensor pair's running state"};
    cells_valid_ = pos;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    head_full_ = true;
    stale_ = false;
    return {};
}

// An FP8 row and an int8 row have the same bytes: nothing in a conversation's file tells which its cells hold. int8 is
// named in the store's identity; a file without words counts as fp8 (kv_identity_words).
bool Session::disk_identity_extra(std::string& out) const {
    out = kv_identity_words(m_.kv_fmt());
    return true;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    core::ConversationKv k;
    k.format = kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    k.k.resize_for_overwrite((size_t) positions * (size_t) cs_);
    if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, cells_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (kv.size() != 1 || kv[0].format != kCellFormat || kv[0].cells < positions || kv[0].head_dim != cs_ ||
        kv[0].k.size() < (size_t) positions * (size_t) cs_)
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (m_.tp2()) {
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!ok1) return {model::Status::Error, "mistral5: the second card's stream failed"};
    }
    cells_valid_ = 0;
    // a tensor pair keeps the same cells on both cards
    if (!kv[0].k.visit(0, (size_t) positions * (size_t) cs_, [&](const uint8_t* p, size_t n, size_t at) {
            if (core::device_copy(cells_ + at, p, n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
            if (!m_.tp2()) return true;
            bool ok1 = false;
            m_.tp_worker().run([&] { ok1 = core::device_copy(r1_.cells + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess; });
            return ok1;
        }))
        return {model::Status::Error, "mistral5: writing the cells back failed"};
    cells_valid_ = positions;
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (m_.tp2()) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || positions < 0 || positions > m_.context() ||
        src->stale_ || positions > src->cells_valid_ || positions > src->backed_ ||
        cs_ == 0 || cs_ != src->cs_ || !cells_ || !src->cells_ || !pk_.usable() || !src->pk_.usable())
        return false;
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::NotImplemented, "mistral5: incompatible positional caches"};
    const auto& src = static_cast<const Session&>(from);
    const core::OnDevice on(m_.device());
    std::string err;
    core::CellCopyPlan plan;
    plan.add_stream(m_.device(), stream_);
    plan.add_stream(m_.device(), side_);
    plan.add_stream(m_.device(), src.stream_);
    plan.add_stream(m_.device(), src.side_);
    if (positions > 0)
        plan.contiguous(cells_, src.cells_, (size_t) positions * (size_t) cs_, m_.device(), stream_, src.stream_);
    if (!plan.valid(err) || !plan.drain(err)) {
        cells_valid_ = 0;
        return {model::Status::Error, "mistral5: " + err};
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    cells_valid_ = 0;
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "mistral5: " + err};
    }
    cells_valid_ = positions;
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::mistral5
