// src/models/nemotronh/session_decode.cpp - Nemotron-H single & batched decode windows, sampling, and metadata queries.
#include "models/nemotronh/session_internal.hpp"

namespace basalt::models::nemotronh {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "nemotronh: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "nemotronh: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;

    std::string err;
    window_cold_ = false;
    capture_ms_ = 0.0;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += rec_rows_) {
        if (!settle(r.pos + t0, err)) return {model::Status::Error, "nemotronh: " + err};
        const int n = std::min(rec_rows_, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "nemotronh: " + err};
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        win_pos_ = r.pos + t0;
        win_rows_ = n;
        if (!want) {
            if (TierExperts* ex = m_.experts(); ex && ex->off_card() && !last && core::window_sync::host_sync(stream_) != cudaSuccess)
                return {model::Status::Error, "nemotronh: the window failed"};
            continue;
        }
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p || core::window_sync::host_sync(stream_, lazy_win_[(size_t) n]) != cudaSuccess)
            return {model::Status::Error, "nemotronh: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * (size_t) g_.n_vocab,
                              (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "nemotronh: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the window failed"};
    return {};
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    window_cold_ = false;   // (the last lone window's: a batch window has neither)
    capture_ms_ = 0.0;
    if (stale_ && r.pos > 0) {
        err = stale().message;
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    if (!settle(r.pos, err)) return false;
    tap_begin(r.pos, r.n_tokens);
    return check(err);
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (TierExperts* ex = m_.experts(); ex && !ex->begin_window(v.stream, err)) return false;
    int slot = 0;
    key.push_back((uint64_t) stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data(), slot));
    batch_max_seg_rows_ = 0;
    if (g_.n_mamba > 0) {
        MambaSeg* ms = sh_->mseg_h + (size_t) slot * bk::kWindowSegsMax;
        for (int i = 0; i < v.n; ++i) {
            const Session& s = *static_cast<const Session*>(v.ss[i]);
            const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
            ms[i] = {s.conv_state_, s.rec_in_, s.rec_conv_, s.rec_dt_, s.ssm_, s.ssm_win_, sg.row0, sg.rows, s.ds_ ? s.ds_->taps : nullptr};
            batch_max_seg_rows_ = std::max(batch_max_seg_rows_, sg.rows);
        }
        if (cudaMemcpyAsync(sh_->mseg, ms, (size_t) v.n * sizeof(MambaSeg), cudaMemcpyHostToDevice, v.stream) != cudaSuccess) {
            err = "staging batch Mamba-2 segments failed";
            return false;
        }
    }
    return check(err);
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    view_ = &v;
    try {
        body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog);
    } catch (const std::exception& e) {
        view_ = nullptr;
        err = e.what();
        return false;
    }
    view_ = nullptr;
    return check(err);
}

void Session::batch_take(const model::BatchView& v, int i) {
    if (TierExperts* ex = m_.experts(); ex && i == 0) {
        ex->issue_copies();
        ex->end_window(v.w.rows, v.stream);
    }
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    win_pos_ = r.pos;
    win_rows_ = r.n_tokens;
    lookups_ += (int64_t) sg.rows * g_.n_used * g_.n_moe;
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * (size_t) V,
                    (size_t) h * (size_t) V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits)
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * (size_t) V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw(v.reqs[i], 0, v.head[i], err, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "nemotronh: " + e};
    return {};
}

model::Result Session::resample_row(int row, int attempt, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "nemotronh: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, attempt, sampling_, allow_mask, bias, false, pick_ + kLoneRows + kRows, &t, e))
        return {model::Status::Error, "nemotronh: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "nemotronh: the session keeps the last window's logits only"};
    for (int k = 0; k < n; k += kRows) {
        const int m = std::min(kRows, n - k);
        float* d_out = lp_ + bk::row_logprobs_scratch_floats(m, g_.n_vocab);
        if (draws_.logprobs(head_rows(), row0 + k, m, picks + k, top, lp_, d_out, pick_ + kLoneRows,
                            out + (size_t) k * bk::kLogprobStride) != core::HeadDraws::Logprobs::ok)
            return {model::Status::Error, "nemotronh: the log probabilities failed"};
    }
    return {};
}

std::string Session::info_words() const {
    const std::string kv = m_.kv_type() == KvType::Int8 ? "kv=int8" : m_.kv_type() == KvType::F8 ? "kv=fp8" : "kv=fp16";
    core::ExpertTier* t = m_.tier();
    return t ? "expert_slots=" + std::to_string(t->gpu_slots()) + " expert_slots_primary=" + std::to_string(t->slots()) +
                   " ram_experts_mib=" + std::to_string(t->ram_bytes() >> 20) + " " + kv + " " + program::spill_words(t->spill())
             : kv + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes() + (m_.embedding_in_ram() ? 0 : m_.embedding_bytes())) +
                   " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.embedding_in_ram() ? m_.embedding_bytes() : 0) +
                   " " + program::spill_words({});
}

bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (m_.tier() != nullptr || bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    core::ExpertTier* const t = m_.tier();
    if (!t) return false;
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> counts;
    t->expert_pairs(pair_home, counts);
    total = (int64_t) pair_home.size();
    core::expert_map_build(pair_home, counts, homes, routed);
    return true;
}

model::Result Session::set_low_memory(bool, int64_t&) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the session stream failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "nemotronh: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * (size_t) g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) !=
        cudaSuccess)
        return {model::Status::Error, "nemotronh: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

}  // namespace basalt::models::nemotronh
