// src/program/serve/slot_window.cpp - a batch slot's window: its begin, finish, accept, emit and end, and the slot's end and drop.
#include "slot_window.hpp"
#include "batch_plan.hpp"
#include "logprobs.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/protocol.hpp"

#include <cstdlib>
#include <iterator>

namespace basalt::program::serve {

// The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes, as its drafter's
// own length rule keeps, or in a confident window as many as the limit).
void Runtime::slot_window_begin(int b, SlotWin& w, int limit) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    w.reading = !sl.pend.empty();
    w.headless = w.reading && s.prompt_fold_headless();
    if (w.reading) {   // forced rows as the solo request reads them (SessionRequest::read_windows): the anchor and the next ones
        const int fold_rows = s.prompt_fold_rows() > 0 ? s.prompt_fold_rows() : s.max_window();
        w.T = s.window_rows_fit(folded_prompt_rows(sl.p, (int64_t) sl.pend.size(), sl.pend_check, fold_rows));
        w.from_sfx = false;
        w.from_grammar = false;
        w.n_neural = 0;
        w.n_own = 0;
        w.match = 0;
        w.win.assign((size_t) w.T, 0);
        w.out.assign((size_t) w.T, -1);
        w.win[0] = sl.x;
        std::copy(sl.pend.begin(), sl.pend.begin() + (w.T - 1), w.win.begin() + 1);
        w.history.clear();
        w.d = {};
        w.d.tokens = w.win.data();
        w.d.n_tokens = w.T;
        w.d.pos = sl.p;
        w.d.next_token = w.headless ? nullptr : &w.out[(size_t) w.T - 1];   // a forced row's pick is never used
        return;
    }
    basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
    const int own_limit = s.window_limit(sl.p);
    const int room = (int) std::min<int64_t>({slot_context(b) - sl.p, (int64_t) limit, own_limit > 0 ? (int64_t) own_limit : INT64_MAX});
    const int most = std::min({slot_most(s), room, (int) std::size(sl.dr) + 1});
    const int own = s.own_window(sl.dprob, sl.n_dr);
    const bool is_tree = sl.n_dr > 0 && sl.dprob[0] > 1.5f;
    const bool drawn = sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f && s.draws_drafts();   // the drafter drew its drafts
    const auto policy_window = [&] {
        if (!drawn) return bpolicy->window(sl.dprob, sl.n_dr);
        const int n_own = std::min(sl.n_dr, sl.n_dr_own);
        int t = bpolicy->window_drawn(sl.dprob, n_own);
        if (t == n_own + 1) t = std::max(t, bpolicy->window(sl.dprob, sl.n_dr));
        return t;
    };
    w.T = std::max(1, std::min(is_tree || w.cost_planned ? sl.n_dr + 1 : own > 0 ? own : w.confident ? sl.n_dr + 1 : policy_window(), most));
    if (!is_tree) w.T = s.window_rows_fit(w.T);   // (a row count the session holds a graph for; the rest wait a window)
    w.from_sfx = false;
    w.source = 0;
    w.from_grammar = false;
    w.n_neural = 0;
    w.match = 0;
    w.copied_kept = 0;
    int judged = drawn && !is_tree ? sl.n_dr_own : 0;   // the drafter's draws a row of the window keeps by their proposal
    // copied drafts (copied_drafts.hpp), as in the solo loop; a lone slot's sure ones may take the window from the drafter's
    const int available = (int) std::min<int64_t>(room, sl.max_new - sl.produced);   // no copy past the reply's end
    if (sl.sfx && most >= 2 && available >= 2) {
        const bool greedy = sp.greedy || sp.temperature <= 0.0f;
        const bool constrained = sl.guard && sl.guard->on();
        // A copy fills the window the slot may take now (slot_most). A lone slot's greedy one may be wider than its drafts' window
        // where the model verifies that (max_lookup_window): its cells are backed (lone_wide), or window_limit keeps it to mapped ones.
        const bool wide = lone_round && (lone_wide || s.widest_window() <= s.max_window());
        const int copy = std::min(available, wide ? basalt::spec::SuffixDrafter::lookup_rows(most, std::max(most, s.max_lookup_window()), available,
                                                                                             greedy, constrained) : most);
        const int extra = lone_round && greedy && !constrained
            ? s.solo_series_rows({sl.windows, sl.solo_windows, sl.drafts_offered, sl.drafts_accepted}) : 0;
        const int rows = std::min(extra > copy && extra <= available ? extra : copy, basalt::spec::DraftPolicy::kMaxT);   // a series': a full one may borrow idle rows
        if ((size_t) rows > sl.sbuf.size()) sl.sbuf.resize((size_t) rows);
        // (of drawn drafts the drafter's own alone: whether a lookup went on behind them hangs on what was drawn)
        const int n_dr = drawn ? std::min(sl.n_dr, sl.n_dr_own) : sl.n_dr;
        basalt::spec::CopyChoice choice({sl.dr, sl.dprob, n_dr, is_tree, drawn, lone_round});
        const int series_most = series_room(s, rows, sl.lookup_trust);
        const auto weigh = [&](const basalt::spec::CopiedDrafts& c, int32_t first) -> basalt::spec::DraftPolicy::Pick {
            const auto ask = choice.ask(c, first);
            if (ask == basalt::spec::CopyChoice::Ask::no) return {};
            const float* const chance = choice.chances(ask);
            const int k = c.series() ? std::min(c.k, series_most - 1) : c.k;
            const int own_t = drawn && own > 0 ? std::max(1, std::min(s.own_window(chance, n_dr), most)) : w.T;   // the drafter's window as the choice may know it
            basalt::spec::DraftPolicy::Pick pk = own > 0 || is_tree ? bpolicy->choose(own_t, k, c.match, sl.lookup_trust)
                                                     : bpolicy->choose_window(chance, std::min(n_dr, most - 1), k, c.match, sl.lookup_trust);
            if (w.cost_planned && own > 0 && pk.t < own_t) pk = {};
            if (pk.t > copy && pk.t < rows) pk.t = copy;   // only the full borrowed shape is worth capturing
            choice.note(c, ask, pk.lookup);
            return pk;
        };
        const bool fields = lone_round && greedy && !constrained && !w.confident && sl.imgs.empty() && sl.lp_top < 0 && !sl.script_guard.on && sl.bias.empty();
        const basalt::spec::CopiedWindow c = copied_window(*sl.sfx, sl.series_watch, sl.lookup_trust, sl.produced, rows, sl.sbuf.data(),
                                                           [&](int match) { return lone_lookup_room(s, copy, match); }, weigh, fields);
        w.match = c.drafts.match;
        if (c.pick.lookup) {
            w.T = c.pick.t > copy ? c.pick.t : s.window_rows_fit(c.pick.t);
            w.from_sfx = true;
            w.source = c.drafts.source();
            judged = choice.lead(c.drafts);
        }
    }
    int T = w.T;
    std::copy(sl.dprob, sl.dprob + std::min(T - 1, sl.n_dr), w.chance);
    w.win.assign((size_t) std::max(T, most), 0);
    w.win[0] = sl.x;
    std::copy_n(w.from_sfx ? sl.sbuf.data() : sl.dr, T - 1, w.win.begin() + 1);
    bool grammar_added = false;
    int fed = T - 1;   // the drafts of its source the window feeds
    bool cut = false;
    w.n_neural = w.from_sfx ? 0 : (T - 1);
    if (sl.guard != nullptr && sl.guard->on() && most >= 2 && !(is_tree && !w.from_sfx)) {
        const int n_in = T - 1;
        const int cap = (int) std::min<int64_t>((int64_t) (most - 1), std::max<int64_t>(0, sl.max_new - sl.produced - 1));
        const bool allow_extend = w.from_sfx || sp.greedy || sp.temperature <= 0.0f;
        int max_extend_kept = 0;
        if (allow_extend) {
            double joint = 1.0;
            for (; max_extend_kept < n_in; ++max_extend_kept) {
                joint *= w.from_sfx ? bpolicy->lookup_rate(w.match, sl.lookup_trust) : bpolicy->chance_rate(w.chance[max_extend_kept]);
                if (joint < 0.60) break;
            }
        }
        // Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends).
        const auto gr = sl.guard->refine_drafts(w.win.data() + 1, n_in, cap, s.copy_drafts(), allow_extend, false, max_extend_kept);
        if (gr.pruned || gr.added) {
            T = w.T = gr.n + 1;
            w.from_grammar = true;
            grammar_added = gr.added;
            cut = gr.pruned;
            fed = gr.kept;
            (w.from_sfx ? w.copied_kept : w.n_neural) = gr.kept;
        }
    }
    // the leading drafts that are the drafter's own predictions: not a lookup's, not a grammar's, and not the lookup
    // rows a drafter's drafts were extended with (slot_window_end) - what the drift guard may weigh
    w.n_own = std::min(w.n_neural, sl.n_dr_own);
    w.win.resize((size_t) T);
    w.out.assign((size_t) T, -1);
    w.d = {};
    w.d.tokens = w.win.data();
    w.d.n_tokens = T;
    w.d.pos = sl.p;
    (T > 1 ? w.d.row_tokens : w.d.next_token) = w.out.data();
    w.tree_acc = -1;
    if (T > 1 && !w.from_sfx && !w.from_grammar) w.d.tree_accepted = &w.tree_acc;
    w.d.sampling = &sp;
    w.d.drawn_drafts = !w.from_sfx && !grammar_added && T > 1;
    const basalt::spec::WindowDraws draws = basalt::spec::window_draws(sl.dr, judged, fed, cut);
    w.d.drawn_lead = draws.lead;
    w.d.refused_draft = draws.refused;
    if (sl.pen_n > 0) {
        w.history.resize((size_t) T * sl.pen_n);
        basalt::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), w.win.data(), T, sl.pen_n, w.history.data());
        w.d.history = w.history.data();
        w.d.history_len = sl.pen_n;
    }
    sp.counter = (uint64_t) (sl.drawn0 + sl.produced);
}

// The slot's window is drawn: the accepted drafts, the grammar's mask, the logprobs, the tokens out, the rows it keeps, the
// slot's next drafts (made while the tokens go out), and its end.
bool Runtime::slot_window_finish(int b, SlotWin& w) {
    if (!slot_window_accept(b, w)) return false;
    basalt::model::ModelSession* s = &slot_session(b);
    const Clock::time_point kept0 = Clock::now();
    if (const basalt::model::Result r = s->decode_kept(&s, &w.kept, 1); !r.ok()) {
        std::printf("ERR %s\n", r.message.c_str());
        return false;
    }
    gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - kept0).count();
    if (w.want > 0) {
        const Clock::time_point draft0 = Clock::now();
        const basalt::model::Result r = s->draft_begin(bs[(size_t) b].x, bs[(size_t) b].p, w.want);
        gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        if (!r.ok() && r.status != basalt::model::Status::NotImplemented) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        w.drafting = r.ok();
    }
    return slot_window_end(b, w);
}

// The window's accepted drafts, grammar, logprobs and tokens; the rows it keeps (w.kept); whether drafts follow (w.want).
bool Runtime::slot_window_accept(int b, SlotWin& w) {
    if (w.reading) {   // every row stays; the slot's next token is the prompt's next one
        BSlot& sl = bs[(size_t) b];
        const int T = w.T;
        sl.ids.insert(sl.ids.end(), w.win.begin(), w.win.end());
        if (sl.sfx)
            for (int i = 0; i < T; ++i) sl.sfx->append(sl.pend[(size_t) i]);
        sl.p += T;
        sl.x = sl.pend[(size_t) T - 1];
        sl.pend.erase(sl.pend.begin(), sl.pend.begin() + T);
        w.kept = T;
        w.a = 0;
        w.line.clear();
        w.fin = nullptr;
        w.want = 0;
        w.drafting = false;
        return true;
    }
    std::vector<float> lp_rows;   // a logprobs slot's kept rows (row_logprobs)
    basalt::spec::RowRedraws redraws;
    bool grammar_dead = false;    // the grammar allowed no token: the slot ends as an error after this window
    const auto failed = [&](const std::string& m) {
        std::printf("ERR %s\n", m.c_str());
        return false;
    };
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    const int T = w.T;
    std::vector<int32_t>& win_ = w.win;
    std::vector<int32_t>& out_ = w.out;
    int a = 0;
    if (w.tree_acc >= 0) a = w.tree_acc;
    else if (sl.drift_guard.active() && drift_vocab && T > 1)
        a = sl.drift_guard.accept_window(
            drift_vocab.get(), win_.data(), out_.data(), T,
            [&](int row, int32_t draft_id, int top, float* lp) {
                return s.row_logprobs(row, 1, &draft_id, top, lp).ok();
            },
            w.n_own);
    else while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
    const int64_t ctx = slot_context(b);
    int emit_a = a;   // last row whose pick is emitted (-1 if grammar hits a dead end on row 0)
    // the tokens the reply may hold with this window's picks taken: max_new, or where its thinking ends (think_cap.hpp)
    const auto reply_max = [&] { return sl.think_cap.reply_cap(out_.data(), 0, a, sl.produced, sl.max_new); };
    if (sl.script_guard.on && script_vocab) {
        const int max_emit = (int) std::min<int64_t>(std::max<int64_t>(0, reply_max() - sl.produced),
                                                     std::max<int64_t>(1, ctx - sl.p - 1));
        std::string why;
        if (!sl.script_guard.check_window(
                script_vocab.get(), out_.data(), 0, emit_a, a, max_emit, o.eos_ids, sl.bias,
                [&](int miss, const std::vector<float>& bias, int32_t& t) {
                    const basalt::model::Result r = s.resample_row(miss, redraws.next(miss), nullptr, bias.data(), t);
                    if (!r.ok()) why = r.message;
                    return r.ok();
                }))
            return failed(why.empty() ? "the script filter draw failed" : why);
    }
    if (sl.guard != nullptr && sl.guard->on()) {
        std::shared_ptr<const std::vector<float>> g_sb;
        std::vector<float> g_comb;
        const std::vector<float>* g_bias_ptr = &sl.bias;
        const bool script_bias_on = sl.script_guard.on && script_vocab;
        if (script_bias_on) {
            if (sl.bias.empty()) {
                g_sb = script_vocab->bias(sl.script_guard.banned_mask, sl.script_guard.hard_ban);
                g_bias_ptr = g_sb.get();
            } else {
                script_vocab->combined_bias(sl.bias, sl.script_guard.banned_mask, sl.script_guard.hard_ban, g_comb);
                g_bias_ptr = &g_comb;
            }
        }
        const float* redraw_bias = (script_bias_on && g_bias_ptr->size() == (size_t) n_vocab)
                                       ? g_bias_ptr->data()
                                       : nullptr;
        const basalt::kernels::SamplerParams& sp = slot_sampling[(size_t) b];
        const bool cont_ok = w.tree_acc < 0 && !sl.script_guard.on && !sl.drift_guard.active() &&
                             (!w.d.drawn_drafts || sp.greedy || sp.temperature <= 0.0f);
        int scan_from = 0;
        bool first_scan = true;
        while (scan_from <= a) {
            // Only scan picks this window would actually emit (stop at EOS, cancel, max_new, or context limit).
            int scan_rows = scan_from;
            const int64_t cap = reply_max();
            for (int i = scan_from; i <= a; ++i) {
                ++scan_rows;
                const int32_t y = out_[(size_t) i];
                const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
                if (eos || sl.stop || sl.produced + scan_rows >= cap || sl.p + scan_rows + 2 > ctx) break;
            }
            // the first pick the grammar refuses is drawn again under its mask, and the window ends there; with no token
            // allowed at all the slot ends after the valid picks before it, as an error
            const int miss = sl.guard->scan(out_.data(), scan_rows, scan_from, first_scan);
            first_scan = false;
            if (miss < 0) break;
            int32_t y = -1;
            std::string why;
            const basalt::program::grammar::Redraw verdict = sl.guard->redraw(
                *g_bias_ptr,
                [&](const uint32_t* allow_mask, size_t, int32_t& t) {
                    const basalt::model::Result r = s.resample_row(miss, redraws.next(miss), allow_mask, redraw_bias, t);
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                [&](std::vector<float>& lg) {
                    lg.resize((size_t) n_vocab);
                    const basalt::model::Result r = s.copy_logits(miss, lg.data());
                    if (!r.ok()) why = r.message;
                    return r.ok();
                },
                y);
            if (verdict == basalt::program::grammar::Redraw::failed) return failed(why.empty() ? "the masked draw failed" : why);
            if (verdict == basalt::program::grammar::Redraw::dead) {
                grammar_dead = true;
                emit_a = miss - 1;
                a = std::max(0, miss - 1);
                break;
            }
            out_[(size_t) miss] = y;
            emit_a = a = miss;
            ++sl.grammar_resamples;
            // If the masked pick equals the next already-verified linear draft token, rows miss+1.. ran on the exact
            // same prefix, KV state, penalty history, and RNG counter; keep accepting and scanning them in this pass.
            const bool y_eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
            if (!cont_ok || miss + 1 >= T || win_[(size_t) miss + 1] != y || y_eos || sl.stop ||
                sl.produced + (miss + 1) >= reply_max() || sl.p + (miss + 1) + 2 > ctx)
                break;
            a = miss + 1;
            while (a < T - 1 && win_[(size_t) a + 1] == out_[(size_t) a]) ++a;
            emit_a = a;
            scan_from = miss + 1;
        }
    }
    sl.drafts_offered += T - 1;
    sl.drafts_accepted += std::max(0, emit_a);
    ++sl.windows;
    // A short tail after a shared round cannot amortize a new solo graph.
    sl.solo_windows = lone_round ? sl.solo_windows + 1 : 0;
    std::string line = emit_a >= 0 ? ("BT " + std::to_string(b)) : std::string();
    const char* fin = nullptr;
    const int64_t sent0 = sl.produced;
    if (sl.lp_top >= 0 && emit_a >= 0) {   // the kept rows' logprobs, read before the drafts touch the head
        lp_rows.resize((size_t) (emit_a + 1) * basalt::kernels::kLogprobStride);
        if (const basalt::model::Result r = s.row_logprobs(0, emit_a + 1, out_.data(), sl.lp_top, lp_rows.data()); !r.ok())
            return failed(r.message);
    }
    for (int i = 0; i <= emit_a && fin == nullptr; ++i) {
        const int32_t y = out_[(size_t) i];
        if (sl.lp_top >= 0)   // ahead of the BT line
            basalt::protocol::emit_text("BP " + std::to_string(b) +
                                        logprob_fields(lp_rows.data() + (size_t) i * basalt::kernels::kLogprobStride, y, sl.lp_top) + "\n");
        sl.ids.push_back(i == 0 ? win_[0] : (w.tree_acc >= 0 ? out_[(size_t) i - 1] : win_[(size_t) i]));
        ++sl.produced;
        sl.think_cap.note(y);
        ++sl.p;
        sl.x = y;
        if (sl.sfx) sl.sfx->append(y);
        line += " " + std::to_string(y);
        const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
        fin = eos ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new || sl.think_cap.reached() || sl.p + 2 > ctx ? "length" : nullptr;
    }
    if (grammar_dead && fin == nullptr) fin = "error";
    const int emitted = (int) (sl.produced - sent0);
    w.kept = emitted;
    sl.gain = sl.windows <= 1 ? emitted : sl.gain + CopyTurns::kGain * (emitted - sl.gain);
    if (w.kept == 0) {
        // Grammar dead-ended on row 0: commit row 0 (the previously emitted token) without emitting the forbidden pick.
        sl.ids.push_back(win_[0]);
        ++sl.p;
        w.kept = 1;
    }
    stats_window(b, T - 1, std::max(0, emit_a), emitted);
    sl.n_dr = 0;
    sl.n_dr_own = 0;
    w.a = a;
    w.line = line;
    w.fin = fin;
    const int next_most = slot_most(s);   // the next window's room, should the slot still be alone then
    w.want = fin == nullptr && next_most > 1 ? drafts_ahead(T, next_most) : 0;
    if (w.want > 0 && lone_round && s.drafter_rests() && !bpolicy->draft_next()) w.want = 0;   // drafting does not pay now: a plain round
    // a lone slot as the solo loop: no drafter pass when prompt lookup already holds a long, reliable match at the new tail
    // (the token test is the window's own room up to the drafter's fill cap: a lookup proposal never holds more than
    // max_window() - 1 tokens, so a window of 8 skips on the 7 it can carry; above that the cap decides)
    if (w.want > 0 && sl.sfx && lone_round) {
        if ((size_t) next_most > sl.sbuf.size()) sl.sbuf.resize((size_t) next_most);
        int k = sl.sfx->propose(next_most - 1, sl.sbuf.data());
        const int m = sl.sfx->last_match();
        const int next_room = lone_lookup_room(s, next_most, m);   // (a short match keeps a segment's width)
        k = std::min(k, next_room - 1);
        // a request whose grammar is on never skips: refine_drafts may prune every lookup proposal, and the launch is
        // what leaves the neural drafts behind them
        const bool grammar_window = sl.guard != nullptr && sl.guard->on();
        if (sl.sfx->replaces_launch(m, k, next_room, bpolicy->lookup_rate(m, sl.lookup_trust) >= 0.90, grammar_window)) {
            w.want = 0;
            w.sfx_skip = m;
            w.sfx_skip_k = k;
        } else if (w.from_sfx && w.match == basalt::spec::DraftPolicy::kSeries && !w.from_grammar && !grammar_window && w.kept == T &&
                   series_continues(s, *sl.sfx, bpolicy->lookup_rate(w.match, sl.lookup_trust), sl.produced, T, next_most, sl.p,
                                    std::min<int64_t>(ctx - sl.p, sl.max_new - sl.produced), sl.sbuf.data())) {
            w.want = 0;   // the same behind a series window that held to its last row
            w.sfx_skip = w.match;
            w.sfx_skip_k = T - 1;
        }
    }
    w.drafting = false;
    return true;
}

// The tokens go out: the write itself is timed for the gap warning's emit.
void Runtime::slot_window_emit(int b, SlotWin& w) {
    if (w.reading || w.emitted) return;
    w.emitted = true;
    double emit_ms_w = 0;
    {
        const basalt::core::trace::Scope es(basalt::core::trace::Site::emit, &emit_ms_w);
        if (!w.line.empty()) basalt::protocol::emit_text(w.line + "\n");
    }
    gap_emit_ms += emit_ms_w;
    if (auto& timing = bs[(size_t) b].decode_timing) timing->emit_ms += emit_ms_w;
    if (auto& first = bs[(size_t) b].first_token_timing; first && !first->emitted && !w.line.empty()) {
        // the time before this window's round is the wait for a batch round
        if (w.round0 >= first->last) first->mark(FirstTokenTiming::Other, w.round0);
        first->first_token(Clock::now());
    }
}

// The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on.
bool Runtime::slot_window_end(int b, SlotWin& w) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = slot_session(b);
    const int T = w.T, a = w.a;
    const char* fin = w.fin;
    if (w.reading) {   // the prompt read: its turn checkpoint, as the solo request takes it
        auto& first = sl.first_token_timing;
        if (first && !first->emitted) {
            if (w.round0 >= first->last) first->mark(FirstTokenTiming::Other, w.round0);
            first->mark(FirstTokenTiming::Windows, Clock::now());
            ++first->windows;
        }
        if (sl.p == sl.pend_check) {
            if (!slot_turn_checkpoint(b)) {
                std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
                return false;
            }
            // The reply header can advance the same state on a different stream. Let the snapshot land first.
            if (!sl.pend.empty()) ckd_finish();
            if (first && !first->emitted) first->mark(FirstTokenTiming::Checkpoint, Clock::now());
        }
        sl.gap_armed = false;   // the first window after a read is not judged
        return true;
    }
    slot_window_emit(b, w);
    if (auto& timing = sl.decode_timing) {
        timing->rows += w.T;
        timing->verify_ms += w.win_ms;
        timing->launch_ms += w.parts.launch_ms;
        timing->host_ms += w.parts.host_ms;
    }
    {   // the decode gap warnings: judge this window's gap since the slot's previous emit, and keep its baselines
        const Clock::time_point now = Clock::now();
        WindowRecord rec;
        rec.slot = b;
        rec.site = "batch_window";
        rec.emitted = now;
        rec.emit_ms = gap_emit_ms - sl.emit0;
        rec.gap_ms = sl.gap_armed ? std::chrono::duration<double, std::milli>(now - sl.last_emit).count() : -1;
        rec.window_ms = w.win_ms;
        rec.round_ms = std::max(0.0, gap_work_ms - sl.work0 - w.win_ms);
        // the same difference of the offload total, without this window's own offload as it went into it: the other
        // decode work inside round_ms that computed CPU experts instead of waiting for the GPU
        const double own_off_ms = w.have_parts ? std::min(w.win_ms, std::max(0.0, w.parts.cpu_offload_ms)) : 0;
        rec.round_offload_ms = std::max(0.0, gap_offload_ms - sl.off0 - own_off_ms);
        rec.kv_ms = 0;
        rec.idle_ms = gap_idle_ms - sl.idle0;
        // the between-rounds span holds the idle wait too: the command time is what is left of it
        rec.command_ms = std::max(0.0, (gap_between_ms - sl.between0) - rec.idle_ms);
        rec.have_parts = w.have_parts;
        rec.parts = w.parts;
        rec.excluded = s.window_cold();
        if (gaps.on_window(rec)) basalt::core::trace::mark(basalt::core::trace::Site::gap_over_bar, (int64_t) rec.gap_ms);
        trace_on_gap(rec);   // --trace-gap-ms: a gap this long dumps the flight recorder
        note_speed(rec, T, sl.p, plain_round && sl.solo_windows > 1);
        sl.last_emit = now;
        sl.idle0 = gap_idle_ms;
        sl.between0 = gap_between_ms;
        sl.work0 = gap_work_ms;
        sl.off0 = gap_offload_ms;
        sl.emit0 = gap_emit_ms;
        sl.gap_armed = true;
        if (!w.line.empty()) decode_tokens += w.kept;   // an empty line: the grammar's dead end on row 0 sent no token
    }
    basalt::core::progress_beat();
    if (w.drafting) {
        const int max_n = std::min(slot_most(s) - 1, (int) std::size(sl.dr));
        const auto need = [&](const float* c, int j, int m) { return (j == 0 && sl.sfx) || w.confident || bpolicy->may_verify(c, j, m); };
        const Clock::time_point draft0 = Clock::now();
        if (const basalt::model::Result r = s.draft_end(sl.dr, sl.dprob, max_n, sl.n_dr, need); !r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        gap_work_ms += std::chrono::duration<double, std::milli>(Clock::now() - draft0).count();
        sl.n_dr_own = sl.n_dr;   // (the rows a lookup adds below are copies of the context, not the drafter's)
        // a lone slot as the solo loop: confident drafts that re-enter text the conversation holds go on from it (prompt lookup)
        if (lone_round && sl.sfx && sl.n_dr >= 4 && sl.n_dr < max_n) {
            double joint = 1.0;
            for (int i = 0; i < sl.n_dr; ++i) joint *= (double) sl.dprob[i];
            if (joint >= 0.60) {
                int tail_match = 0;
                int ext = sl.sfx->propose_after(sl.dr, (size_t) sl.n_dr, max_n - sl.n_dr, sl.dr + sl.n_dr, &tail_match);
                ext = std::min(ext, lone_lookup_room(s, max_n + 1, tail_match) - 1 - sl.n_dr);   // a short match: a segment's width
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) bpolicy->lookup_rate(tail_match, sl.lookup_trust);
                    for (int j = 0; j < ext; ++j) sl.dprob[sl.n_dr + j] = q;
                    sl.n_dr += ext;
                }
            }
        }
    } else {
        sl.n_dr = 0;   // drafts are the next window's only: a round that drafted nothing leaves none behind
        sl.n_dr_own = 0;
    }
    // The policy's lesson for this window, as the solo loop's observe_policy takes it. A window whose launch the lookup
    // skipped is a lookup window too and must reach the rate, or the rate freezes at the value that started the skipping
    // and a bad decision can never be unlearned. (w.sfx_skip is the NEXT window's match, never this one's.)
    if (fin == nullptr) {
        if (w.from_grammar && w.copied_kept > 0)   // the drafts the grammar left in front were the copy's or the series'
            bpolicy->observe_copied(w.match, w.copied_kept, std::min(a, w.copied_kept), sl.lookup_trust);
        if (w.solo || !w.drafting) {
            const double ms = basalt::spec::own_window_ms(w.solo, s.window_cold(), std::chrono::duration<double, std::milli>(Clock::now() - w.round0).count(),
                                                          s.window_capture_ms());
            if (!w.from_grammar) {
                if (w.solo && s.drafter_rests()) bpolicy->observe_round(sl.drafter_ran && !w.from_sfx, w.drafting, T, a + 1, ms);
                if (w.from_sfx) bpolicy->observe(true, T, a, w.match, ms, sl.lookup_trust);
                else bpolicy->observe_window(w.chance, T, a, ms);
            } else {
                bpolicy->observe_cost(T, ms);
                if (!w.from_sfx && w.n_neural > 0) bpolicy->observe_chances(w.chance, w.n_neural + 1, std::min(a, w.n_neural));
            }
        } else if (!w.from_sfx) {
            if (!w.from_grammar) bpolicy->observe_chances(w.chance, T, a);
            else if (w.n_neural > 0) bpolicy->observe_chances(w.chance, w.n_neural + 1, std::min(a, w.n_neural));
        } else if (!w.from_grammar) {   // a round's time is every slot's, but what a copy was worth is this request's
            bpolicy->observe(true, T, a, w.match, 0.0, sl.lookup_trust);
        }
    }
    sl.drafter_ran = w.drafting;
    if (!basalt::core::diagnostics().draft_log.empty()) {
        static FILE* const f = basalt::platform::open_file_utf8(basalt::core::diagnostics().draft_log, "a");
        if (f != nullptr) {
            const auto msd = [](Clock::time_point x, Clock::time_point y) {
                return std::chrono::duration<double, std::milli>(y - x).count();
            };
            const Clock::time_point tw0 = w.tw0 != Clock::time_point{} ? w.tw0 : w.round0;
            const Clock::time_point tw1 = w.tw1 != Clock::time_point{} ? w.tw1 : Clock::now();
            std::fprintf(f, "W %d %d %d %.3f %.3f %.3f", T, a, w.source, msd(w.round0, tw0), msd(tw0, tw1),
                         msd(tw1, Clock::now()));
            for (int i = 0; i < T - 1; ++i)
                std::fprintf(f, " %.4f", i < (int) std::size(w.chance) ? (double) w.chance[i] : 0.0);
            std::fputc('\n', f);
            // one line per skipped drafter launch (the K counter)
            if (w.sfx_skip != 0) std::fprintf(f, "K %d %d %d\n", w.sfx_skip, w.sfx_skip_k, slot_most(s));
            if (fin != nullptr) std::fflush(f);
        }
    }
    if (fin != nullptr) end_slot(b, fin);
    std::fflush(stdout);
    return true;
}

void Runtime::end_slot(int b, const char* fin) {
    BSlot& sl = bs[(size_t) b];
    for (const std::string& l : gaps.take_lines()) basalt::log::raw_text(l);   // the last gap warning lines first
    if (const std::string sum = gaps.take_request_summary(b); !sum.empty()) basalt::log::raw_text(sum);
    // the request's expert lookups (hits, lookups, offloaded): the windows it ran in, shared ones counted for each slot
    const SlotTally* tl = stats.slot(b);
    const LookupCounts lc = tl != nullptr ? tl->look : LookupCounts{};
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
    std::printf("BDONE %d %lld %s %.1f %lld %lld %lld %lld %lld %lld %lld\n", b, (long long) sl.produced, fin, ms,
                (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows,
                (long long) lc.hits, (long long) lc.lookups, (long long) lc.offloaded, (long long) lc.files);
    if (sl.decode_timing && sl.windows > 0) {
        const auto& timing = *sl.decode_timing;
        const auto adapt = slot_session(b).decode_adapt_stats();
        const double w = (double) sl.windows;
        basalt::log::info("basalt decode timing", "%lld windows, slot %d, avg T %.2f, %.2f tokens/window, "
                          "%.2f ms/window: shared verify %.2f", (long long) sl.windows, b, timing.rows / w,
                          (sl.produced - timing.first_tokens) / w, ms / w, timing.verify_ms / w);
        basalt::log::info("basalt decode host", "ms/window: shared graph launch %.3f, shared verify host %.3f, "
                          "emit %.3f; shared adapt thread %.3f; shared swaps copied %.1f MiB in, %.1f MiB out",
                          timing.launch_ms / w, timing.host_ms / w, timing.emit_ms / w,
                          (double) (adapt.worker_ns - timing.adapt0.worker_ns) / (w * 1e6),
                          (double) (adapt.in_bytes - timing.adapt0.in_bytes) / 1048576.0,
                          (double) (adapt.out_bytes - timing.adapt0.out_bytes) / 1048576.0);
    }
    if (!sl.sum_prompt.empty()) {   // the request's summary, as a solo request prints it
        if (sl.first_token_timing && sl.first_token_timing->emitted)
            basalt::log::info("basalt serve", "%s", sl.first_token_timing->line().c_str());
        const double all_ms = sl.sum_ms + ms;
        basalt::log::info("basalt serve", "%s, %lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s",
                          sl.sum_prompt.c_str(), (long long) sl.produced, all_ms, all_ms > 0 ? 1000.0 * sl.produced / all_ms : 0.0,
                          (long long) (sl.sum_drafts_accepted + sl.drafts_accepted), (long long) (sl.sum_drafts_offered + sl.drafts_offered),
                          sl.checks.size(), std::strcmp(fin, "cancel") == 0 ? " (cancelled)" : "");
        log_expert_counts(sl.sum_hits + lc.hits, sl.sum_lookups + lc.lookups, sl.sum_offloaded + lc.offloaded);
    }
    const bool was_swapped = sl.swapped;
    if (was_swapped) keep_swapped(b);
    sl.swapped = false;
    sl.swap.clear();
    sl.swap_state.clear();
    sl.active = false;
    sl.gap_armed = false;   // the slot's next request starts its gaps afresh (its first window is never judged)
    if (sl.decode_only) {
        slot_session(b).set_adapter(0);
        if (!was_swapped && o.prompt_cache > 0 && sl.neutral_snap.has_value()) {
            ckd_finish();
            if (restore_slot_checkpoint(b, *sl.neutral_snap)) {
                sl.ids = std::move(sl.neutral_snap->ids);
                sl.imgs = std::move(sl.neutral_snap->imgs);
                sl.p = (int64_t) sl.ids.size();
                sl.x = -1;
                sl.adapter = 0;
                sl.cached = true;
                sl.checks.erase(std::remove_if(sl.checks.begin(), sl.checks.end(), [&](const ConvCheckpoint& c) {
                                    return c.ids.size() > sl.ids.size();
                                }),
                                sl.checks.end());
            } else {
                basalt::log::warn("basalt serve", "slot %d: restoring decode-only prompt snapshot failed (%s); slot dropped",
                                  b, err.c_str());
                err.clear();
                sl.cached = false;
                drop_slot(b);
            }
        } else {
            sl.cached = false;
            drop_slot(b);
        }
        sl.decode_adapter = 0;
        sl.decode_only = false;
        sl.neutral_snap.reset();
    } else {
        sl.cached = !was_swapped && o.prompt_cache > 0;
        if (!sl.cached) drop_slot(b);
    }
    sl.idle_busy = busy_now();
    sl.idle_wall = Clock::now();
    if (sl.guard != nullptr) log_grammar_counts(*sl.guard, sl.grammar_resamples);
    sl.guard.reset();
    sl.grammar_resamples = 0;
    sl.decode_timing.reset();
    sl.first_token_timing.reset();
}

/// The conversation of a preempted slot that ends without coming back goes to the RAM tier, where its cells are already, or
/// to the disk tier when the RAM tier does not take it: the next turn continues it instead of reading it again.
/// A decode-only slot's swapped cells hold steered live state, never parked under adapter 0.
void Runtime::keep_swapped(int b) {
    BSlot& sl = bs[(size_t) b];
    const int64_t tokens = (int64_t) sl.ids.size();
    if (sl.decode_only || o.prompt_cache <= 0 || !conversations.has_value() || (!conversations->enabled() && !disk.enabled()) || tokens <= 0 ||
        tokens != sl.p || tokens < o.conversation_cache_min_tokens)
        return;
    size_t bytes = 0;
    Kept kept = Kept::No;
    if (!basalt::platform::with_host_memory([&] {
            basalt::core::SavedConversation image;
            image.live.state_a.assign(sl.swap_state.begin(), sl.swap_state.end());
            image.live.ids = std::move(sl.ids);
            image.live.imgs = std::move(sl.imgs);
            image.kv = std::move(sl.swap);
            drop_spare_turns(sl.checks);
            image.checkpoints = std::move(sl.checks);
            image.adapter = sl.adapter;
            bytes = image.bytes();
            kept = keep_image(std::move(image));
        }))
        note_state_refused("keeping a preempted conversation", kHostRefused);
    basalt::log::info("basalt serve", "conversation cache: slot %d's preempted conversation of %lld tokens (%.0f MiB) %s", b,
                      (long long) tokens, (double) bytes / 1048576.0,
                      kept == Kept::Ram ? "went to RAM" : kept == Kept::Disk ? "went to disk" : "is dropped: no tier takes it");
    report_conversations();
}

void Runtime::drop_slot(int b) {
    BSlot& sl = bs[(size_t) b];
    sl.ids.clear();
    sl.imgs.clear();
    sl.checks.clear();
    sl.decode_adapter = 0;
    sl.decode_only = false;
    sl.neutral_snap.reset();
    slot_session(b).set_adapter(0);
    slot_session(b).kv_trim(0);
    if (b == 0 && slot0_solo()) clear_solo_book();
}

void Runtime::release_unheld_slots() {
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (sl.active || sl.cached || (b == 0 && slot0_solo() && (live_ok || !checks.empty()))) continue;
        drop_slot(b);
    }
}

void Runtime::log_grammar_counts(const basalt::program::grammar::Guard& g, int64_t resamples) {
    basalt::log::info("basalt grammar",
                      "%lld windows checked, %lld masked resamples, %lld drafts pruned, %lld forced, %.3f ms in grammar code (%.2f us/window)",
                      (long long) g.windows(), (long long) resamples,
                      (long long) g.drafts_pruned(), (long long) g.drafts_proposed(), g.ms(),
                      g.windows() > 0 ? g.ms() * 1000.0 / (double) g.windows() : 0.0);
}

}  // namespace basalt::program::serve
