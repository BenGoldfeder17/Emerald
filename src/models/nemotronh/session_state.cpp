// src/models/nemotronh/session_state.cpp - Nemotron-H conversation checkpoints (Mamba-2 ssm + conv states), attention KV
// cell save/restore, KV pool backing/trimming, and expert residency counters.
#include "models/nemotronh/session_internal.hpp"

namespace basalt::models::nemotronh {

size_t Session::running_bytes() const { return ssm_bytes_ + conv_bytes_; }

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "nemotronh: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_) return stale();
        if (!settle(pos, err)) return {model::Status::Error, "nemotronh: " + err};
    } else if (model::Result b = kv_back(std::max<int64_t>(pos, 1)); !b.ok()) {
        return b;
    }
    if (g_.n_mamba > 0) {
        st.regions.push_back({ssm_, ssm_bytes_});
        st.regions.push_back({conv_state_, conv_bytes_});
    }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0) return {model::Status::Error, "nemotronh: a negative restored position"};
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    win_pos_ = pos;
    win_rows_ = 0;
    head_rows_ = 0;
    stale_ = false;
    if (ds_) ds_->rewind(pos);   // (the rings are not part of a checkpoint: what they still hold of this conversation stays)
    return {};
}

int Session::cell_format() const {
    return m_.kv_type() == KvType::Int8 ? 0x4e08 : m_.kv_type() == KvType::F8 ? 0x4e88 : 0x4e16;
}

size_t Session::cell_bytes() const {
    return (size_t) g_.attn.n_kv * (size_t) kv_head_bytes(m_.kv_type(), g_.attn.hd);
}

size_t Session::cells_bytes(int64_t positions) const {
    return (size_t) g_.n_attn * 2 * (size_t) positions * cell_bytes();
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "nemotronh: positions past the context"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "nemotronh: stream sync failed"};
    kv.clear();
    const size_t row = cell_bytes();
    const size_t run = (size_t) positions * row;
    for (int i = 0; i < g_.n_attn; ++i) {
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = g_.attn.n_kv;
        k.head_dim = g_.attn.hd;
        const int64_t cs = caches_[(size_t) i].cs;
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        k.v.resize_for_overwrite(run);
        if (!down(caches_[(size_t) i].k, k.k) || !down(caches_[(size_t) i].v, k.v))
            return {model::Status::Error, "nemotronh: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "nemotronh: positions past the context"};
    if (model::Result b = kv_back(std::max<int64_t>(positions, 1)); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "nemotronh: stream sync failed"};
    const size_t row = cell_bytes();
    const size_t run = (size_t) positions * row;
    if (ds_) ds_->other_cells = true;
    if ((int) kv.size() != g_.n_attn) return {model::Status::Error, "nemotronh: parked conversation has wrong layer count"};
    for (int i = 0; i < g_.n_attn; ++i) {
        const core::ConversationKv& src = kv[(size_t) i];
        if (src.format != cell_format() || src.cells < positions || src.heads != g_.attn.n_kv ||
            src.head_dim != g_.attn.hd || src.k.size() < run || src.v.size() < run)
            return {model::Status::Error, "nemotronh: parked conversation has incompatible caches"};
        const int64_t cs = caches_[(size_t) i].cs;
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        if (!up(caches_[(size_t) i].k, src.k) || !up(caches_[(size_t) i].v, src.v))
            return {model::Status::Error, "nemotronh: writing a cache back failed"};
    }
    return {};
}

model::Result Session::kv_back(int64_t positions) {
    if (pooled_.empty()) return {};
    bool refused = false;
    std::string err;
    if (pooled_.back(std::min<int64_t>(positions, m_.context()), m_.kv_pool(), m_.clear_stream(), refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "nemotronh: " + err};
}

void Session::kv_trim(int64_t positions) {
    if (pooled_.empty()) return;
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        graphs_.clear();
        direct_.clear();
        nocapture_.clear();
        if (ds_) {
            ds_->clear_graphs();
            ds_->reset(0);
        }
        win_pos_ = 0;
        win_rows_ = 0;
        stale_ = false;
    }
    pooled_.trim(positions, m_.kv_pool());
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty()) return {};
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) m_.kv_pool().pool.free() / 1048576.0, (double) m_.kv_pool().pool.budget() / 1048576.0,
                  (long long) pooled_.backed(), (double) pooled_.backing() / 1048576.0);
    return line;
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    if (!pooled_.empty()) return {{m_.device(), pooled_.backing()}};
    return {{m_.device(), cells_bytes(m_.context()) + running_bytes()}};
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

}  // namespace basalt::models::nemotronh
