// src/program/serve/session_request.cpp - a session server request's decode: a window's drafts, its run, the accepts and
// the commit, and the request flow's hooks.
#include "session_runtime.hpp"

namespace basalt::program::serve {

void SessionRequest::decode_state_begin() {
    draws_ = (uint64_t) reply_drawn();
    forced_ = 0;
    n_draft_ = 0;
    n_own_ = 0;
    hybrid_drafts_ = false;
    lookup_trust_ = {};
    series_watch_ = {};
    drafter_before_ = drafter_after_ = false;
    // the first window takes a draft for each row after its first (fill_drafts), also for the prompt rows of a tail it reads
    drafts_.assign((size_t) std::max<int64_t>(max_window(), n - fold_p0), 0);
    conf_.assign((size_t) max_window(), 0.0f);
    sbuf_.assign((size_t) std::max(max_window(), max_lookup_window()), 0);
    if (rt_.sfx && (!in_slot || solo_req)) {
        rt_.sfx->sync(ids32.data(), ids32.size());
        rt_.sfx->set_aux(req_aux);   // this request's second source, or none
    }
}

void SessionRequest::decode_stats_begin() {
    if (basalt::core::DecodeHostTiming::current != nullptr)
        adapt0_ = rt_.session().decode_adapt_stats();
    // the request begins: the baseline its expert counts are read against
    counts0_ = rt_.session().expert_counts();
    draft_log_ = basalt::core::diagnostics().draft_log.empty() ? nullptr : rt_.draft_log();
    if (draft_log_ != nullptr) {
        std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
        std::fflush(draft_log_);
    }
}

int SessionRequest::draft_window() {
    if (n_draft_ > 0 && conf_[0] > 1.5f)
        return (int) std::max<int64_t>(1, std::min<int64_t>(n_draft_ + 1, most_rows()));
    int T;
    if (!draws()) T = rt_.policy->window(conf_.data(), n_draft_);
    else if ((T = rt_.policy->window_drawn(conf_.data(), n_own_)) == n_own_ + 1)   // (behind the draws a lookup's rows, which are plain draws)
        T = std::max(T, rt_.policy->window(conf_.data(), n_draft_));
    // (a row count the session holds a graph for: the drafts past it wait for the next window)
    return rt_.session().window_rows_fit((int) std::max<int64_t>(1, std::min<int64_t>(T, most_rows())));
}

// the context's end, or a position the session changes state at (window_limit)
int64_t SessionRequest::most_rows() const {
    const int limit = rt_.session().window_limit(p);
    const int64_t room = runtime_.o.max_context - p;
    return limit > 0 ? std::min<int64_t>(room, limit) : room;
}

// a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
// expects more tokens per ms from it
void SessionRequest::lookup_window(int& T, bool& from_sfx, int& sfx_match) {
    copied_ = 1;
    copied_kept_ = copy_lead_ = 0;
    if (!rt_.sfx || first_window || (ppl != nullptr && req_ppl_force == 0)) return;
    const int64_t room = most_rows();
    const int neural = (int) std::min<int64_t>(max_window(), room);
    // (a model whose wider window is a lone slot's own answers Refused when that path is gone, and only the slots' rounds ask again
    // with a narrower one: here its copies keep max_window())
    const bool wide = rt_.session().widest_window() <= rt_.session().max_window();
    const int64_t available = std::min<int64_t>(room, max_new - produced_n);   // no copy past the reply's end
    const int most = (int) std::min<int64_t>({available, (int64_t) basalt::spec::DraftPolicy::kMaxT,
        (int64_t) basalt::spec::SuffixDrafter::lookup_rows(neural, wide ? std::max(neural, max_lookup_window()) : neural, available,
                                                          req_sp.greedy, ppl != nullptr || (gguard && gguard->on()))});
    if (most < 2) return;
    const bool is_tree = n_draft_ > 0 && conf_[0] > 1.5f;
    const bool drawn = draws();
    const int n_dr = drawn ? std::min(n_draft_, n_own_) : n_draft_;   // (whether a lookup went on behind drawn drafts hangs on what was drawn)
    basalt::spec::CopyChoice choice({drafts_.data(), conf_.data(), n_dr, is_tree, drawn, true});
    const int series_most = runtime_.series_room(rt_.session(), most, lookup_trust_);
    const auto weigh = [&](const basalt::spec::CopiedDrafts& c, int32_t first) -> basalt::spec::DraftPolicy::Pick {
        const auto ask = choice.ask(c, first);
        if (ask == basalt::spec::CopyChoice::Ask::no) return {};
        const float* const chance = choice.chances(ask);
        const int k = c.series() ? std::min(c.k, series_most - 1) : c.k;
        const basalt::spec::DraftPolicy::Pick pk = is_tree ? rt_.policy->choose(T, k, c.match, lookup_trust_)
                                                           : rt_.policy->choose_window(chance, n_dr, k, c.match, lookup_trust_);
        choice.note(c, ask, pk.lookup);
        return pk;
    };
    const bool fields = req_sp.greedy && !(gguard && gguard->on()) && runtime_.req_imgs.empty() && req_logprobs < 0 && !script_guard.on && !req_bias_present;
    const basalt::spec::CopiedWindow c = runtime_.copied_window(*rt_.sfx, series_watch_, lookup_trust_, produced_n, most, sbuf_.data(),
        [&](int match) { return runtime_.lone_lookup_room(rt_.session(), most, match); }, weigh, fields);
    sfx_match = c.drafts.match;
    if (c.pick.lookup) {
        T = rt_.session().window_rows_fit(c.pick.t);
        from_sfx = true;
        copied_ = c.drafts.source();
        copy_lead_ = choice.lead(c.drafts);
    }
}

void SessionRequest::fill_drafts(int T, bool from_sfx) {
    for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf_[(size_t) i - 1] : drafts_[(size_t) i - 1];
    own_drafts_ = !from_sfx;
    grammar_mutated_ = false;
    judge_drafts(from_sfx, T - 1, false);
}

// which of the drafter's draws the window's rows are judged on, `fed` of its source's drafts in it (basalt/spec/drawn_rows.hpp)
void SessionRequest::judge_drafts(bool from_sfx, int fed, bool cut) {
    judged_ = basalt::spec::window_draws(drafts_.data(), from_sfx ? copy_lead_ : draws() && !is_tree_draft() ? n_own_ : 0, fed, cut);
}

int SessionRequest::grammar_extend_limit(int n_in, bool from_sfx, int sfx_match) const {
    int lim = 0;
    double joint = 1.0;
    for (; lim < n_in; ++lim) {
        joint *= from_sfx ? rt_.policy->lookup_rate(sfx_match, lookup_trust_) : rt_.policy->chance_rate(conf_[(size_t) lim]);
        if (joint < 0.60) break;
    }
    return lim;
}

void SessionRequest::note_grammar_draft(bool pruned, bool added, int kept, bool from_sfx) {
    copied_kept_ = from_sfx ? kept : 0;
    judge_drafts(from_sfx, kept, pruned);
    if (added) own_drafts_ = false;
    if (pruned || added) grammar_mutated_ = true;
}

// the window's positions backed from the KV pool; a pool that stays short ends the reply on kv_stop
int SessionRequest::before_window(int T, int64_t at) {
    const int b = rt_.active_slot();
    const int64_t want = std::min<int64_t>(at + T, runtime_.o.max_context);
    const basalt::model::Result r = rt_.pool_back(b, want, b != 0, false, /*last_resort=*/true);
    if (r.ok()) return 0;
    if (r.status != basalt::model::Status::Refused) {
        runtime_.err = r.message;
        return 2;
    }
    kv_stop = "the KV pool has no room for this conversation to reach " + std::to_string(want) + " positions (" + r.message + ")";
    return 1;
}

int32_t* SessionRequest::history_stage() {
    // A greedy lookup can feed more rows than a neural window. Each input row needs its own penalty history.
    history_.resize(window.size() * hist_n);
    return history_.data();
}

bool SessionRequest::run_window(int T, int e0, int&) {
    if (!round_.ok()) {   // the round before the window failed: the window does not run
        refused_ = round_.status == basalt::model::Status::Refused;
        error_ = round_.message;
        return false;
    }
    basalt::model::DecodeRequest d;
    d.tokens = window.data();
    d.n_tokens = T;
    d.pos = p;
    const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) &&
                           !script_guard.on && ppl == nullptr;
    d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
    d.drawn_lead = e0 == 0 && ppl == nullptr ? judged_.lead : 0;
    d.refused_draft = e0 == 0 && ppl == nullptr ? judged_.refused : -1;
    if (tail_only) d.next_token = &outv[(size_t) e0];
    else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
    d.sampling = &req_sp;
    d.history = hist_n > 0 ? history_.data() : nullptr;
    d.history_len = hist_n;
    forced_ = e0;
    req_sp.counter = window_counter(draws_, e0);
    tree_acc_ = -1;
    if (T > 1 && e0 == 0 && own_drafts_ && !grammar_mutated_ && ppl == nullptr) d.tree_accepted = &tree_acc_;
    const basalt::model::Result r = rt_.session().decode_window(d);
    if (r.ok() && tree_acc_ >= 0)
        for (int i = 1; i <= tree_acc_; ++i) window[(size_t) i] = outv[(size_t) i - 1];
    refused_ = r.status == basalt::model::Status::Refused;
    if (refused_) basalt::log::warn("basalt serve", "%s", r.message.c_str());
    if (!r.ok()) error_ = r.message;
    return r.ok();
}

// `n_neural`: the window's leading drafts that came from the drafter (0: a lookup window; fewer than T - 1 after a grammar)
int SessionRequest::accept_drafts(int T, int n_neural) {
    if (tree_acc_ >= 0) return tree_acc_;
    if (drift_guard.active() && runtime_.drift_vocab && T > 1) {
        return drift_guard.accept_window(
            runtime_.drift_vocab.get(), window.data(), outv.data(), T,
            [&](int row, int32_t draft_id, int top, float* lp) {
                return rt_.session().row_logprobs(row, 1, &draft_id, top, lp).ok();
            },
            std::min(n_neural, n_own_));   // (not the lookup rows the drafter's drafts were extended with)
    }
    int a = 0;
    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
    return a;
}

bool SessionRequest::resample_row(int row, int attempt, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok, std::string& e) {
    const basalt::model::Result r = rt_.session().resample_row(row, attempt, allow_mask, bias, tok);
    if (!r.ok()) e = r.message;
    return r.ok();
}

bool SessionRequest::after_accept(int, int&, int, bool, bool, bool, bool, bool& hold) {
    hold = false;
    return true;
}

void SessionRequest::note_draft_probs(bool from_sfx, int n_neural) {
    if (from_sfx || n_neural <= 0) window_conf_.clear();
    else window_conf_.assign(conf_.begin(), conf_.begin() + std::min(n_neural, n_draft_));
}

// each row's pick is the draw of its own index, whatever the width of the window
bool SessionRequest::commit(int keep, std::string& e, int phase) {
    if (phase != 2) return true;
    draws_ += (uint64_t) (keep - forced_);
    basalt::model::ModelSession* s = &rt_.session();
    const basalt::model::Result r = s->decode_kept(&s, &keep, 1);
    if (!r.ok()) e = r.message;
    return r.ok();
}

void SessionRequest::window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point tw2) {
    const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
    if (basalt::core::DecodeHostTiming::current != nullptr) {
        timing_rows_ += T;
        timing_verify_ += msd(tw0, tw1);
        timing_commit_ += msd(tw1, tw2);
        timing_commit_draft_emit_ += msd(tw1, Clock::now());
    }
    if (draft_log_ == nullptr) return;
    // (2 = a lookup window read from the second source; read here, before the next round proposes again)
    std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? copied_ : 0,
                 msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
    for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
    std::fputc('\n', draft_log_);
}

void SessionRequest::observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0) {
    if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
    const basalt::model::ModelSession& s = rt_.session();
    const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - round0).count() - s.window_capture_ms();
    if (!from_grammar) rt_.policy->observe_round(drafter_before_ && !from_sfx, drafter_after_, T, a + 1, ms);
    if (!from_grammar) {
        if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms, lookup_trust_);
        else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
    } else {
        rt_.policy->observe_cost(T, ms);
        if (from_sfx && copied_kept_ > 0)   // the drafts the grammar left in front were the copy's or the series'
            rt_.policy->observe_copied(sfx_match, copied_kept_, std::min(a, copied_kept_), lookup_trust_);
        if (!from_sfx && n_neural > 0 && (int) window_conf_.size() >= n_neural)
            rt_.policy->observe_chances(window_conf_.data(), n_neural + 1, std::min(a, n_neural));
    }
}

Flow SessionRequest::decode() {
    using Host = basalt::core::DecodeHostTiming;
    const Host::Scope scope(basalt::core::diagnostics().decode_timing ? &host_timing_ : nullptr);
    const Flow flow = decode_loop(*this);
    rt_.finish_park_prefault(true);
    return flow;
}

Flow SessionRequest::make_room() {
    const int64_t kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
    runtime_.park_keep = slot_source;
    rt_.park_idle_for(rt_.active_slot(), kv_need);
    return Flow::proceed;
}

bool SessionRequest::release_room() {
    if (rt_.session().trim_kv(n + 4096) > 0) rt_.kv_ceiling_note();
    // a pooled session's cells past this request's prompt and first window go back to the pool, and the experts
    // take the room they leave
    rt_.session().kv_trim(std::min<int64_t>(n + rt_.session().max_window(), runtime_.o.max_context));
    rt_.session().kv_room_take();
    return true;
}

bool SessionRequest::capture_neutral_snap(int64_t to, ConvCheckpoint& out) {
    if (to < 1) return false;
    runtime_.ckd_finish();
    out = {};
    out.ids.assign(ids32.begin(), ids32.begin() + to);
    out.imgs = runtime_.imgs_below(runtime_.req_imgs, to);
    const basalt::model::Result r = rt_.save_running_now(out.state_a, to);
    if (!r.ok()) {
        runtime_.note_state_refused("a decode-only prompt snapshot", r.message);
        out = {};
        return false;
    }
    return true;
}

bool SessionRequest::checkpoint_mount(const ConvCheckpoint& c) {
    basalt::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
    if (r.ok()) r = rt_.session().set_history(c.ids.data(), (int64_t) c.ids.size());
    if (!r.ok()) runtime_.err = r.message;
    return r.ok();
}

Flow SessionRequest::set_sampling() {
    hist_n = req_sp.penalty_last_n;
    const basalt::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
    if (!r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::next;
    }
    return Flow::proceed;
}

void SessionRequest::slot_init(BSlot& sl) {
    if (!batch_first && n_draft_ > 0) {
        sl.n_dr = std::min(n_draft_, (int) std::size(sl.dr));
        sl.n_dr_own = std::min(n_own_, sl.n_dr);
        std::copy_n(drafts_.data(), sl.n_dr, sl.dr);
        std::copy_n(conf_.data(), sl.n_dr, sl.dprob);
    }
    // The slot's lookup history is the conversation followed by the first token.
    if (!rt_.lookup_on()) return;
    if (!sl.sfx)
        sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                               (size_t) runtime_.o.max_context + 4096,
                                                               rt_.lookup_fill_cap());
    sl.sbuf = std::move(sbuf_);
    const auto* prepared = runtime_.admit_slot == 0 && rt_.o.batch == 1 && rt_.sfx ? &*rt_.sfx : nullptr;
    sl.sfx->sync_and_append(runtime_.live.data(), runtime_.live.size(), x, prepared);
    sl.sfx->set_aux(req_aux);   // this request's second source, or none
}

/// The incoming conversation's first `positions` cells, its running state there and its history into the session. Refused:
/// the KV pool has no room for them, which says nothing about the image; an error: this build cannot mount it.
basalt::model::Result SessionRequest::mount_incoming(int64_t positions, const basalt::core::CheckpointBytes& state) {
    // a conversation stored by a build whose running state had another layout is read again, not mounted
    basalt::model::Result r = rt_.running_state_fits(positions, state.size());
    for (const ConvCheckpoint& c : incoming->checkpoints)
        if (r.ok() && (int64_t) c.ids.size() <= positions) r = rt_.running_state_fits((int64_t) c.ids.size(), c.state_a.size());
    if (r.ok())
        r = incoming_kv ? rt_.session().restore_cells_read(incoming->kv, *incoming_kv, positions)
                        : rt_.session().restore_cells(incoming->kv, positions);
    if (r.ok()) r = rt_.restore_running_from(state, positions);
    if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
    return r;
}

/// The incoming conversation into the session. The pool backed this request's own prompt at its admission, and the
/// conversation may be longer than that: where the pool has no room for all of it and the prompt leaves it at a checkpoint,
/// the cells up to there come back alone (incoming_cut). What the pool still refuses goes back to the cache, whole.
Flow SessionRequest::restore_image() {
    const int64_t positions = (int64_t) incoming->live.ids.size();
    basalt::model::Result r;
    if (!basalt::platform::with_host_memory([&] {
            r = mount_incoming(positions, incoming->live.state_a);
            if (r.status != basalt::model::Status::Refused || in_live || incoming_kv) return;
            for (const ConvCheckpoint& c : incoming->checkpoints) {
                if ((int64_t) c.ids.size() != in_tokens) continue;
                if (!mount_incoming(in_tokens, c.state_a).ok()) return;   // (the first refusal stands)
                basalt::log::info("basalt serve", "conversation cache: no room for all %lld tokens of a parked conversation (%s); "
                                  "the %lld this prompt continues from came back", (long long) positions, r.message.c_str(),
                                  (long long) in_tokens);
                incoming_cut = true;
                r = {};
                return;
            }
        }))
        r = {basalt::model::Status::Error, Runtime::kHostRefused};
    rt_.conversations->limit_reuse(0);   // a restore replaced this session's former positional state
    if (!r.ok()) {
        // (one whose K/V a disk read left in its files is in RAM only in part, and its files stay)
        bool keep = r.status == basalt::model::Status::Refused && !incoming_kv;
        // (nothing of the image moved into the session: a loan goes back also after an error of the restore, unless this build
        // cannot mount it at all)
        const auto mounts = [&] {
            bool sized = rt_.running_state_fits(positions, incoming->live.state_a.size()).status != basalt::model::Status::Error;
            for (const ConvCheckpoint& c : incoming->checkpoints)
                sized = sized && rt_.running_state_fits((int64_t) c.ids.size(), c.state_a.size()).status != basalt::model::Status::Error;
            return sized;
        };
        if (incoming_lent && !incoming_kv && mounts()) {
            keep = basalt::platform::with_host_memory([&] { return_incoming(); });
        } else if (keep && !basalt::platform::with_host_memory([&] { keep = rt_.keep_image(std::move(*incoming)) != Runtime::Kept::No; })) {
            r.message += std::string("; ") + Runtime::kHostRefused;
            keep = false;
        }
        incoming_lent = false;
        basalt::log::warn("basalt serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt "
                          "from the start%s", r.message.c_str(), keep ? ", the conversation stays parked" : "");
        drop_incoming();
        if (keep) rt_.report_conversations();
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        resume = 0;
        from_live = false;
    }
    return Flow::proceed;
}

void SessionRequest::retain_image() {
    if (rt_.session().reuses_restored_cells()) {
        // Physically restored buffers take priority over the optional fresh-allocation reserve.
        if (rt_.o.conversation_cache_prefault_mib > 0) rt_.shed_park_pool();
        rt_.conversations->retain(std::move(incoming->kv), (int64_t) runtime_.live.size(), {}, &rt_.session());
    }
}

Flow SessionRequest::prompt_end() {
    rt_.session().admissions_follow(runtime_.admit_hold);
    rt_.session().end_prompt();
    rt_.session().admissions_follow(false);
    return Flow::proceed;
}

SessionRequest::DoneCounts SessionRequest::done_counts() {
    const basalt::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
    DoneCounts dc;
    dc.hits = c.hits - counts0_.hits;
    dc.lookups = c.lookups - counts0_.lookups;
    dc.offloaded = c.offloaded - counts0_.offloaded;
    dc.file_blobs = c.files - counts0_.files;
    return dc;
}

void SessionRequest::progress_line(const char* tag, int64_t at_pos) {
    // A line is emitted only after work has landed (a chunk or an image), so it counts as progress for the
    // stall watchdog: a run of adjacent pictures beats here even when the model reports no progress itself.
    basalt::core::progress_beat();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
    basalt::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                           ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
}

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

}  // namespace basalt::program::serve
