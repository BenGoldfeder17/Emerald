// src/models/museglimmer/session_prompt.cpp - a Muse Glimmer session's prompt: the chunks of the canonical grid.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/vision/video.hpp"

#include <chrono>
#include <thread>

namespace basalt::models::museglimmer {

namespace {
constexpr auto kUnparkWait = std::chrono::seconds(5);
}

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// chunk of which the whole prompt reaches past the first decode window of rows runs the prompt path, one it ends within
// them decode windows, so a prompt's rows take the same arithmetic in one call or in calls cut anywhere (the server's
// checkpoints), as long as the caller says what follows its rows (total_tokens, rows_after). A piece read beside batch
// windows (r.beside, on a worker thread) runs on the prompt path's stream, paced, or (a decode window's rows) on the side
// scratch launched direct: it shares no scratch, stream or graph with the windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (stale_ && r.pos > 0) return stale();
    if (sh_->images_lost.load(std::memory_order_acquire)) return prompt_lost();
    keep_before(r.pos);
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    if (ds_) ds_->rewind(r.pos);   // even an interrupted read supersedes the last offer
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside && cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: the session stream failed"};   // after the session's own work
    // where the prompt ends, the rows later calls read included
    const int64_t prompt_end = r.pos + std::max<int64_t>(r.total_tokens, r.n_tokens + std::max<int64_t>(r.rows_after, 0));
    const bool pipeline = !r.beside && !r.between && split_ahead(m_.pack(), m_.cut(), m_.has_drafter());
    bool staged = false;
    int windows = 0;
    for (int t0 = 0; t0 < r.n_tokens;) {
        // Drain a chunk already started on the first card, but never start another after a stop.
        const bool stop = r.stop && r.stop();
        if (stop && !staged) break;
        const int64_t at = r.pos + t0;
        const int64_t chunk_end = (at / kChunk + 1) * kChunk;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, chunk_end - at);
        if ((std::min(prompt_end, chunk_end) - 1) % kChunk >= kRows) {   // the prompt path
            const int left = r.n_tokens - t0 - n;
            const int next = pipeline && !stop && left > kRows ? std::min(kChunk, left) : 0;
            try {
                if (m_.cut().split()) split_prompt(r.tokens + t0, nullptr, n, at, staged, next);
                else sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside, -1, adapter_);
                staged = next > 0;
                if (ds_) sh_->prompt.draft_commit(*ds_, n, at, ps, staged);
            } catch (const std::exception& e) {
                if (pipeline) {
                    cudaStreamSynchronize(ps);
                    split_sync();
                }
                return {model::Status::Error, std::string("museglimmer: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
            // (a chunk takes up to seconds: its wait may teach and sleep that long, but at most 2 ms a row, so one stalled
            // sample cannot make the next chunks of its size sleep for seconds)
            if (core::stream_sync(ps, lazy_prompt_.of(n, r.beside), std::max(50.0, 2.0 * n)) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            head_rows_ = 0;     // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "museglimmer: a chunk beside the windows of a start without them"};
            {
                struct RestoreScratch {
                    Shared*& ptr;
                    Shared* saved;
                    ~RestoreScratch() { ptr = saved; }
                } restore{x_, x_};
                x_ = sh_->side.get();
                stage(r.tokens + t0, n, at, nullptr);
                body(n, 0, logits_);
                draft_commit(x_->draft.dacc, n, at, stream_);
            }
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "museglimmer: " + err};
            draft_commit(x_->draft.dacc, n, at, stream_);
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            r.progress(t0);
        }
        if (stop) break;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
    if (ds_) {   // a new turn's prompt starts fresh at full tree width
        ds_->tree_acc_ema = 6.0f;
        ds_->tree_windows = 0;
    }
    if (m_.kv_host_vmm()) sh_->prompt.free_kv_prefetch();
    stale_ = false;
    return {};
}

// ---- [vision] pictures (vision/encoder.hpp): each <|patch|> run's rows are the projector's, read in place of the tokens'
// embeddings after their norm, at plain sequential positions and under the causal mask, as a prompt's chunks are.
// The encoder's buffers go back and are borrowed anew as often as other sessions decode between two pictures (images_done): what
// the lender does is decided when it is asked.
model::Result Session::lend_encoder() {
    if (sh_->images_lost.load(std::memory_order_acquire)) return prompt_lost();
    vision::ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "museglimmer: started without --vision"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed"};
    // ENC runs between calls, each of which syncs its stream: nothing reads the prompt path's buffers until they come back
    Shared* sh = sh_.get();
    enc.set_lender({[this, sh](uint64_t want, std::string& e) {
                        const uint64_t spare = m_.card_spare();
                        if (m_.kv_host_vmm() && m_.kv_alias_prompt() && alone()) clear_graphs();
                        sh->prompt.park();
                        size_t free_b = 0, total_b = 0;
                        core::gpu_mem_info(&free_b, &total_b);
                        if (free_b >= want + spare) return true;
                        std::string ue;
                        if (!sh->prompt.unpark(ue)) {
                            sh->images_lost.store(true, std::memory_order_release);
                            basalt::log::error("basalt museglimmer", "the prompt path's buffers: %s", ue.c_str());
                        }
                        e = "no device memory for the image encoder (" + std::to_string((unsigned long long) (want >> 20)) +
                            " MiB beside the card's " + std::to_string((unsigned long long) (spare >> 20)) + " MiB spare; " +
                            std::to_string((unsigned long long) (free_b >> 20)) + " MiB free with the prompt path's buffers lent)";
                        return false;
                    },
                    [sh] {
                        // the card had their room a moment ago; what another program took meanwhile may come back
                        std::string e;
                        for (const auto until = std::chrono::steady_clock::now() + kUnparkWait; !sh->prompt.unpark(e);) {
                            if (std::chrono::steady_clock::now() >= until) {
                                sh->images_lost.store(true, std::memory_order_release);   // no prompt and no window may run without them
                                basalt::log::error("basalt museglimmer",
                                                   "the prompt path's buffers lent to the image encoder cannot come back: %s", e.c_str());
                                return;
                            }
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        }
                    }});
    return {};
}

model::Result Session::prompt_lost() const {
    return {model::Status::Error, "museglimmer: the prompt path's buffers did not come back from the image encoder"};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    std::string err;
    grid = {};
    if (!m_.encoder().encode(data, bytes, rows, n_rows, grid.w, grid.h, err)) return {model::Status::Error, "museglimmer: " + err};
    return {};
}

// A video as MuseGlimmerVideoProcessor reads it: frames sampled at `fps` (at most max_frames, an even count), each resized
// to the video plan as it is decoded, each pair encoded as one group; a group's time is its first frame's.
model::Result Session::encode_video(const std::string& path, double fps, int max_frames,
                                    const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                    model::ImageGrid& grid, std::vector<double>& times, const std::function<bool(int64_t)>& tick) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    vision::ImageEncoder& enc = m_.encoder();
    const vision::Geometry& vg = enc.geometry();
    basalt::vision::VideoOptions vo;
    const int most = std::min(max_frames, vg.video_max_frames);
    const double rate = vision::sample_rate(fps, vg);
    const int cell = vg.video_cell();
    vo.sample = [&](int64_t total, double src_fps) { return vision::sample_frames(total, src_fps, rate, most); };
    vo.canvas = [&](int w, int h) {
        const vision::ImagePlan p = vision::plan_video(w, h, vg);
        return basalt::vision::Size{p.w(cell), p.h(cell)};
    };
    vo.resize = [](basalt::vision::Image f, basalt::vision::Size to) {
        vision::Rgb r = vision::resize_lanczos({f.w, f.h, std::move(f.rgb)}, to.w, to.h, vision::Lanczos::Pillow);
        return basalt::vision::Image{r.w, r.h, std::move(r.px)};
    };
    vo.max_held_pixels = 1ll << 30;   // twice what 600 frames of the plan's largest size hold
    vo.tick = tick;
    basalt::vision::Video v;
    std::string err;
    if (!basalt::vision::read_video(path, vo, v, err)) return {model::Status::Error, "museglimmer: " + err};
    const int n = (int) v.indices.size();
    groups = (n + 1) / 2;
    int per = 0;
    if (!enc.encode_frames(v.frames, n, v.canvas.w, v.canvas.h, group, per, err)) return {model::Status::Error, "museglimmer: " + err};
    grid = {v.canvas.w / cell, v.canvas.h / cell};
    times.clear();
    for (int g = 0; g < groups; ++g) times.push_back((double) v.indices[(size_t) (2 * g)] / (v.fps > 0 ? v.fps : 24.0));
    return {};
}

void Session::images_done() { m_.encoder().release(); }

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    keep_before(pos);
    if (n_rows < 1) return {model::Status::Error, "museglimmer: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    m_.encoder().release();   // the prompt path's buffers back, should a request read rows without images_done
    if (sh_->images_lost.load(std::memory_order_acquire)) return prompt_lost();
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    draft_reset(pos + n_rows);   // pictures have no draft projection, even when replacing text
    std::string err;
    const int E = g_.n_embd;
    for (int t0 = 0; t0 < n_rows;) {   // pieces of the canonical grid, as prefill_chunk reads a prompt
        const int64_t at = pos + t0;
        const int n = (int) std::min<int64_t>(n_rows - t0, (at / kChunk + 1) * kChunk - at);
        try {
            if (m_.cut().split()) split_prompt(nullptr, rows + (size_t) t0 * E, n, at);
            else sh_->prompt.picture(rows + (size_t) t0 * E, n, at, caches_, stream_, -1, adapter_);
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("museglimmer: the picture: ") + e.what()};
        }
        if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.image_token);
        t0 += n;
    }
    head_rows_ = 0;   // no logits for these rows
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::museglimmer
