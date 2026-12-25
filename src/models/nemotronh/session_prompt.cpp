// src/models/nemotronh/session_prompt.cpp - Nemotron-H prompt prefill in chunks up to kChunk rows.
#include "models/nemotronh/session_internal.hpp"

namespace basalt::models::nemotronh {

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.n_tokens <= 0) return {};
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "nemotronh: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;

    std::string err;
    if (!settle(r.pos, err)) return {model::Status::Error, "nemotronh: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;

    int windows = 0;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / kChunk + 1) * kChunk - at);
        if (!settle(at, err)) return {model::Status::Error, "nemotronh: " + err};
        if (n > kRows) {
            if (!sh_->prompt.begin(stream_, err)) return {model::Status::Error, "nemotronh: " + err};
            struct End {
                PromptPath& p;
                ~End() { p.end(); }
            } end{sh_->prompt};
            // the drafter reads its window's rows only: a chunk that ends a window before the read's end keeps none
            const int64_t after = r.rows_after < 0 ? 0 : (int64_t) (r.n_tokens - t0 - n) + r.rows_after;
            const bool keep = drafts() && after < g_.draft.window;
            try {
                sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ssm_, conv_state_, keep, stream_);
                if (keep) draft_prompt(at, n);
                else if (ds_) ds_->reset(at + n);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("nemotronh: the prompt: ") + e.what()};
            }
            if (!check(err) || core::stream_sync(stream_, lazy_prompt_[(size_t) ((n + 127) / 128)], std::max(50.0, 2.0 * n)) != cudaSuccess)
                return {model::Status::Error, "nemotronh: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at + n;
            win_rows_ = 0;
            head_rows_ = 0;
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "nemotronh: " + err};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the prompt failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::nemotronh
