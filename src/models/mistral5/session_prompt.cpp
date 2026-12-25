// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/refused.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::mistral5 {

namespace {
constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass

struct LiveTick {
    const model::PrefillCallbacks* callbacks;
    int rows;
};

void CUDART_CB report_live(void* arg) {
    const auto& tick = *static_cast<const LiveTick*>(arg);
    tick.callbacks->live(tick.rows);
}
}

// Up to `rows` rows at pos0 through the prompt path (tokens, picture rows in the places of `images`), as many as a pass of
// its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows. The states at `keep_at` are taken inside the chunks
// that hold them: only the DeltaProduct scans part there (Session::gdp), every product runs over the chunk's rows as it
// would without it, so the read's bits are the same and no expert is copied in again.
bool Session::prefill_step(const int32_t* tokens, const std::vector<model::PrefillImageSpan>& images, int& rows, int64_t ahead,
                           int64_t pos0, bool& windows, std::string& err, const Kept& keep_at,
                           const model::PrefillCallbacks& callbacks, int base) {
    static_assert(kKept == PromptPath::kKept && kKept == 2 + kMaxKeep, "kept state count mismatch");
    const int E = g_.n_embd;
    const bool tail = rows <= chunk_from();
    if (!windows && !tail && !prompt_->begin(stream_, rows, ahead, windows, err)) return false;
    if (windows || tail) {
        rows = std::min(kRows, rows);
        for (const int64_t p : keep_at)   // a window ends where a state is kept
            if (p > pos0) rows = (int) std::min<int64_t>(rows, p - pos0);
        const float* embeds = nullptr;    // and at a picture's edges: its rows are all text or all picture
        for (const model::PrefillImageSpan& s : images) {
            if (pos0 < s.pos) {
                rows = (int) std::min<int64_t>(rows, s.pos - pos0);
            } else if (pos0 < s.pos + s.n_rows) {
                rows = (int) std::min<int64_t>(rows, s.pos + s.n_rows - pos0);
                embeds = s.rows + (size_t) (pos0 - s.pos) * E;
            }
        }
        if (embeds && cudaMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(embeds ? nullptr : tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err);
    }
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int R = prompt_->chunk_rows();
    int S = pass_chunks(rows, R, prompt_->pass_cap(), prompt_->tail_stream_rows(), kRows);   // (a window-sized tail uses the window kernels)
    if (spilled()) {   // where the card had no room for all of them, the passes the rest takes are of one size: a lone last chunk would
                       // cost a whole reading of the experts too
        const int chunks = (rows + R - 1) / R, passes = (chunks + prompt_->pass_cap() - 1) / prompt_->pass_cap();
        S = pass_chunks(rows, R, std::max(1, (chunks + passes - 1) / passes), 0, kRows);
    }
    rows = std::min(rows, S * R);
    // the answer comes behind the read's last pass; one before it would only move experts under the path the next one goes on with
    // (`ahead` 0: what follows is not known)
    prompt_->keep_experts = !turn_ && m_.tier() && m_.tier()->elastic() && ahead > 0 && ahead - rows <= chunk_from();
    Work& w = prompt_->work();
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    struct Point {
        int64_t pos;
        int place, chunk, row;   // after `row` rows of chunk `chunk`
        uint8_t* to;
    };
    std::vector<Point> points;   // the states this pass keeps, by position
    for (int j = 0; j < kKept; ++j) {
        const int64_t p = keep_at[(size_t) j];
        if (p <= pos0 || p > pos0 + rows) continue;
        uint8_t* const to = prompt_->keep_buf(j, running_bytes());
        if (!to) continue;
        const int s = (int) ((p - 1 - pos0) / R);
        points.push_back({p, j, s, (int) (p - at(s)), to});
    }
    std::sort(points.begin(), points.end(), [](const Point& a, const Point& b) { return a.pos < b.pos; });
    points.erase(std::unique(points.begin(), points.end(), [](const Point& a, const Point& b) { return a.pos == b.pos; }), points.end());
    const auto keep_in = [&](int s) {   // chunk s's states, in the order of their rows
        keep_n_ = 0;
        for (const Point& p : points)
            if (p.chunk == s) keep_rows_[keep_n_] = p.row, keep_to_[keep_n_++] = p.to;
    };
    struct KeepScope {
        int& n;
        ~KeepScope() { n = 0; }
    } keep_scope{keep_n_};
    try {
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            prompt_->stage(tokens + (size_t) s * R, n_of(s), at(s), stream_);
            embed_streams(m_.embedding(), w.io, n_of(s), E, w.streams, stream_);
            for (const model::PrefillImageSpan& im : images) {   // the encoder's rows in the places of the picture's tokens
                const int64_t lo = std::max(im.pos, at(s)), hi = std::min(im.pos + im.n_rows, at(s) + n_of(s));
                if (lo >= hi) continue;
                float* const x = w.hn + (size_t) (lo - at(s)) * E;
                cudaMemcpyAsync(x, im.rows + (size_t) (lo - im.pos) * E, (size_t) (hi - lo) * E * 4, cudaMemcpyHostToDevice, stream_);
                replicate_streams(x, (int) (hi - lo), E, w.streams + (size_t) (lo - at(s)) * kStreams * E, stream_);
            }
        }
        prompt_->start(S, stream_);
        // The next block starts after every chunk of the previous block. Count it once,
        // when the stream gets there, rather than when the host enqueues the work.
        const size_t blocks = m_.blocks().size();
        std::vector<LiveTick> ticks(callbacks.live ? blocks : 0);
        struct Drain {
            cudaStream_t stream;
            bool queued = false;
            ~Drain() { if (queued) cudaStreamSynchronize(stream); }
        } drain{stream_};   // the callbacks borrow ticks, including on an error path
        const auto progress = [&](size_t bi) {
            if (ticks.empty() || !bi || bi % kStopEvery) return;
            ticks[bi] = {&callbacks, base + (int) ((int64_t) rows * bi / blocks)};
            if (cudaLaunchHostFunc(stream_, report_live, &ticks[bi]) != cudaSuccess)
                throw std::runtime_error("cannot enqueue prompt progress");
            drain.queued = true;
        };
        // One chunk goes through the blocks in one call, except where the pass is long enough to be stopped, or to let other
        // sessions' windows in: with experts on the SSD.
        const bool whole = S == 1 && !turn_ && !spilled();
        if (whole) {
            keep_in(0);
            body(w, rows, 0, keys_of(pos0 + rows - 1), false, -1, 0, pos0 + rows, progress);
        }
        bool stopped = false;
        for (int bi = 0; !whole && bi < (int) m_.blocks().size(); ++bi) {
            progress((size_t) bi);
            // The host runs well ahead of the card, so a stop is looked for every few blocks after the card has caught up
            // (it is idle for the time the next launches take). A stopped pass leaves the session stale, as a stop between
            // passes does: nothing continues from it.
            if (stop_ && *stop_ && bi > 0 && bi % kStopEvery == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            for (int s = 0; s < S; ++s) {
                prompt_->use(s);
                prompt_->hold(s + 1 < S);
                keep_in(s);
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi, 0, at(s) + n_of(s));
                // (a pass that reads its experts by use has let them write while the SSD read, and does so again a layer on)
                if (cut_ || (!prompt_->reads_by_use() && !let_others())) {
                    stopped = true;
                    break;
                }
            }
            if (stopped) break;
        }
        prompt_->hold(false);
        if (!prompt_->settle_experts(err)) return false;
        if (prompt_->keep_experts && core::exp_flag("m5_check_places") > 0) {
            std::string why;
            const int64_t n = m_.tier()->check_places(why);
            if (n < 0) basalt::log::error("basalt mistral5", "RAM places after a read of %d rows: %s", rows, why.c_str());
            else basalt::log::info("basalt mistral5", "RAM places after a read of %d rows: %lld hold the pack's bytes", rows, (long long) n);
        }
        if (stopped) {
            cudaStreamSynchronize(stream_);
            prompt_->use(0);
            rows = 0;
            return true;
        }
        for (int s = 0; s < S; ++s) {
            if (s > 0 && !let_others()) return rows = 0, true;
            prompt_->use(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            const int32_t* tk = tokens + (size_t) s * R;
            if (!whole) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
            }
            for (const Point& p : points) {
                if (s != p.chunk) continue;
                if (m_.mtp())
                    cudaMemcpyAsync(p.to + gs_bytes() + gconv_bytes(), w.hn + (size_t) (p.row - 1) * E, (size_t) E * 4,
                                    cudaMemcpyDeviceToDevice, stream_);
                prompt_->kept(p.place).pos = p.pos;
            }
            if (!m_.mtp()) continue;
            const std::vector<int32_t> next(tk, tk + n);
            if (p0 > 0 && mtp_next_ == p0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        prompt_->use(0);
    } catch (const std::exception& e) {
        prompt_->hold(false);
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode; not for the windows inside a read (let_others).
bool Session::prompt_end(std::string& err) {
    if (m_.tp2()) return tp_prompt_->end(err);
    return prompt_->aside || prompt_->end(stream_, err);
}

bool Session::steps_aside() const {
    const core::ExpertTier* t = m_.tier();
    return t && t->main_card_homes() > 0 && t->peers().empty();
}

// The windows of the sessions that write, between two pieces of this read. They have scratch and states of their own, so an open pass
// keeps its buffers, its streams and the staging of the layer in hand, and goes on where it was; the experts stay in their places
// as long as the path is open (TierExperts::hold), because the pass's tables name them. Only copies beside the homes were lent to the pass.
bool Session::let_others() {
    if (cut_) return false;
    if (!turn_ || cudaStreamSynchronize(stream_) != cudaSuccess) return true;   // (an error shows at the read's own checks)
    if (!prompt_->began()) return !(cut_ = (*turn_)(false) == model::OthersTurn::Failed);
    struct Aside {
        PromptPath& p;
        explicit Aside(PromptPath& path) : p(path) { p.aside = true; }
        ~Aside() { p.aside = false; }
    } aside(*prompt_);
    return !(cut_ = (*turn_)(false) == model::OthersTurn::Failed);
}

// The rows from which a read runs as a chunk rather than windows (prompt_plan.hpp).
int Session::chunk_from() const {
    static_assert(window_read_rows(false, false) == 2 * kRows);
    return window_read_rows(m_.experts_off(), spilled());
}

bool Session::spilled() const { return m_.tier() && m_.tier()->spill().experts > 0; }

int Session::sweep_rows() const {
    int& rows = prompt_->sweep_rows;
    if (prompt_->began()) return rows;   // the parts of one read alike: a wider one would open the path again
    rows = kSweepRows;
    const core::ExpertTier* tier = m_.tier();
    size_t free_b = 0, total_b = 0;
    if (!tier || tier->main_card_homes() == 0) return rows;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return rows;
    }
    const uint64_t have = free_b + tier->ext_bytes();
    while (rows > PromptPath::kHomeChunk && have < tier->free_floor() + prompt_->sweep_room(rows)) rows -= PromptPath::kHomeChunk;
    return rows;
}

// The bytes the expert copies a lend closed need to open again, before a read that runs as chunks: the server's idle
// conversations leave VRAM for them first (pool_yield_read). Otherwise the conversations a burst of requests left
// beside the card keep its room, and every later prompt reads in windows. 0 while a read holds the copies.
// With experts on the SSD also what a read of several chunks lacks to run them all in one pass: an idle conversation holds 200 MiB
// and more, and with three of them a read of 62,000 rows took four readings of the experts where two do.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (m_.tp2()) return 0;   // the tensor pair's prompt borrows from its expert store as it begins
    if (tokens <= chunk_from() || prompt_->began()) return 0;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const core::ExpertTier& tier = *m_.tier();
    const uint64_t closed = tier.closed_wanted(free_b);
    if (!spilled() || tier.main_card_homes() == 0 || tokens <= PromptPath::kHomeChunk) return closed;
    const uint64_t want = tier.free_floor() + prompt_->sweep_room(tokens), have = free_b + tier.ext_bytes();
    return std::max(closed, want > have ? want - have : 0);
}

// A prompt piece, text with the pictures in it: passes of chunks (PromptPath::begin sizes them to the piece and the card's room), a
// short tail in windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    cells_valid_ = std::min(cells_valid_, r.pos);
    if (m_.tp2()) {
        if (r.n_images > 0) return {model::Status::NotImplemented, "mistral5: --gpu-mode tensor reads no picture rows"};
        if (!prefill_tp2(r, err)) return {model::Status::Error, "mistral5: " + err};
        return {};
    }
    struct CallScope {
        const std::function<bool()>*& stop;
        const std::function<model::OthersTurn(bool)>*& turn;
        std::function<void()>& meanwhile;
        ~CallScope() { stop = nullptr, turn = nullptr, meanwhile = {}; }
    } call_scope{stop_, turn_, prompt_->meanwhile};
    stop_ = r.stop ? &r.stop : nullptr;
    turn_ = r.others_turn && steps_aside() ? &r.others_turn : nullptr;
    cut_ = false;
    if (turn_) prompt_->meanwhile = [this] { (void) let_others(); };
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    // the pictures' rows count as the model's own picture token
    const std::vector<model::PrefillImageSpan> images(r.images, r.images + r.n_images);
    std::vector<int32_t> ids(r.tokens, r.tokens + r.n_tokens);
    int64_t text = r.pos;
    const auto draft_ids = [&](int64_t to) {   // the text's tokens the draft vocabulary lacks
        if (to > text) m_.draft_ctx(r.tokens + (text - r.pos), to - text, -1, stream_);
    };
    for (const model::PrefillImageSpan& s : images) {
        draft_ids(s.pos);
        text = s.pos + s.n_rows;
        std::fill_n(ids.begin() + (s.pos - r.pos), s.n_rows, g_.img_token);
    }
    draft_ids(r.pos + r.n_tokens);
    int done = 0;
    bool windows = false;
    Kept keep_at;   // the tail points, then the server's
    keep_at.fill(-1);
    const std::array<int64_t, 2> tails = tail_points(r.tail_turn, r.tail_from, r.tail_keep, chunk_from());
    std::copy(tails.begin(), tails.end(), keep_at.begin());
    std::copy_n(r.keep, std::min(r.n_keep, kMaxKeep), keep_at.begin() + tails.size());
    prompt_->drop_kept();   // those of the part before are in their checkpoints
    prompt_->kept_by = this;
    const auto keep_edge = [&](int64_t at) {   // between two windows
        for (int j = 0; j < kKept; ++j)
            if (keep_at[(size_t) j] == at && prompt_->kept(j).pos != at) keep_here(j, at);
    };
    // the rows up to the read's next stop, which its parts take on one open path (beside other slots their windows close it)
    const int64_t ahead = r.others || r.rows_after < 0 ? 0 : r.n_tokens + r.rows_after;
    // a short last piece past the window tail rides in the read's last pass as one more chunk (PromptPath::ride); with experts on the
    // SSD the pass's own chunks are short, and take it
    const int last = r.n_tokens % PromptPath::kMaxChunk;
    prompt_->ride(!spilled() && r.n_tokens > last && last > chunk_from() && last <= PromptPath::kTailRides ? last : 0);
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = r.n_tokens - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int tail = left % PromptPath::kMaxChunk;
        const int bulk = left > tail && tail <= chunk_from() ? left - tail : left;
        // the short last piece rides in the last pass, so it is not spread as a chunk of its own
        const int rem = bulk % PromptPath::kMaxChunk;
        const int ride = bulk > rem && rem > 0 && rem <= prompt_->tail_ride() ? rem : 0;
        const int chunks = (bulk - ride + PromptPath::kMaxChunk - 1) / PromptPath::kMaxChunk;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        // with experts on the SSD all that is left: a pass takes what its chunks hold, a sweep's rows, and windows a short rest
        int n = spilled() ? left : std::min(bulk, (chunks + passes_left - 1) / passes_left * PromptPath::kMaxChunk + (passes_left == 1 ? ride : 0));
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (t0 > 0 && !let_others()) break;
        const bool as_windows = windows || n <= chunk_from();
        if (as_windows && t0 > 0) keep_edge(at);
        if (!prefill_step(ids.data() + t0, images, n, ahead - t0, at, windows, err, keep_at, r, t0))
            return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        hist_.insert(hist_.end(), ids.begin() + t0, ids.begin() + t0 + n);
        t0 += n;
        done = t0;
        // A full pass has settled the recurrent state and left the last row for the next MTP input.
        // Windows still owe rows, and the final boundary already has the caller's own checkpoint.
        if (r.checkpoint && !windows && n > kRows && t0 < r.n_tokens && win_rows_ == 0 &&
            win_pos_ == r.pos + t0 && (!m_.mtp() || mtp_next_ == win_pos_ - 1)) {
            core::RunningState st;
            running_view(st);
            if (!r.checkpoint(win_pos_, st, err)) return {model::Status::Error, "mistral5: " + err};
        }
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    if (done == r.n_tokens && win_rows_ > 0 && std::find(keep_at.begin(), keep_at.end(), r.pos + done) != keep_at.end()) {
        if (!settle(r.pos + done, err)) return {model::Status::Error, "mistral5: " + err};
        keep_edge(r.pos + done);
    }
    head_rows_ = 0;
    if (core::stream_sync(stream_, lazy_prompt_, 5000.0) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) {
        stale_ = false;
        cells_valid_ = r.pos + done;
    }
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    // the encoder's buffers: what the card has free above the tier's floor, else slots the tier lends (copies) or
    // grown ext slots it shrinks (homes) for the encode and restores after it (idea from #3055 by fortun8te)
    std::string err;
    core::ExpertTier* tier = m_.tier();
    const uint64_t room = enc.region_bytes();
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    if (!enc.ready(err)) return {model::Status::Error, "mistral5: " + err};   // the weights are read before slots are lent
    // During an external loan the reserved bytes may already be in use. Pay for the
    // encoder from the remaining copies and return only the segments it closed.
    const int64_t boundary = tier && m_.vram_loan() ? tier->mapped_base() : -1;
    const bool borrow = tier && (boundary >= 0 || free_b < tier->free_floor() + room);
    if (borrow) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (tier->partial_lend()) {
            if (!(boundary >= 0 ? tier->lend_bytes(room) : tier->lend(room)))
                return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                                  " MiB)"};
        } else if (tier->elastic()) {
            (void) tier->lend(room);   // (as many slots beside the homes as it takes; too few: refused below)
        } else if (tier->main_card_homes() > 0) {
            tier->shrink();
        } else {
            tier->lend_all();
        }
        tier->settle();
        const auto status = core::gpu_mem_info(&free_b, &total_b);
        const uint64_t required = room + (boundary >= 0 ? 0 : tier->free_floor());
        if (status != cudaSuccess || free_b < required) {
            if (status != cudaSuccess) (void) cudaGetLastError();
            if (!prompt_->restore_tier(stream_, err, boundary)) return {model::Status::Error, "mistral5: " + err};
            if (status != cudaSuccess) return {model::Status::Error, "mistral5: cannot query free memory for the image encoder"};
            return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                              " MiB, " + std::to_string(free_b >> 20) + " MiB free)"};
        }
    }
    grid = {};
    bool encoded = false;   // (the slots come back whichever way the encode ends)
    if (!platform::with_host_memory([&] { encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, grid.w, grid.h, err); }))
        err = "the host refused an allocation for the picture";
    if (borrow) {
        std::string rerr;
        if (!prompt_->restore_tier(stream_, rerr, boundary)) return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    return {};
}

// A picture's rows read by themselves (the server reads them with the text around them: prefill_mixed_images).
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                          const model::PrefillCallbacks& cb) {
    if (m_.tp2()) return {model::Status::NotImplemented, "mistral5: --gpu-mode tensor reads no picture rows"};
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    const std::vector<int32_t> ids((size_t) n_rows, g_.img_token);
    const model::PrefillImageSpan span{pos, rows, n_rows, grid};
    model::PrefillRequest r;
    static_cast<model::PrefillCallbacks&>(r) = cb;
    r.tokens = ids.data();
    r.n_tokens = n_rows;
    r.pos = pos;
    r.images = &span;
    r.n_images = 1;
    return prefill_chunk(r);
}

}  // namespace basalt::models::mistral5
