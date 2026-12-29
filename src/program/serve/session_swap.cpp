// src/program/serve/session_swap.cpp - the session server's batch rounds: a slot swapped out and in, preemption, the next
// batch window, and the image encoder's commands.
#include "busy.hpp"
#include "preempt_policy.hpp"
#include "session_runtime.hpp"

#include "basalt/platform/file.hpp"

#include <cctype>
#include <cerrno>
#include <iomanip>
#include <thread>

namespace basalt::program::serve {

// Slot `b` preempted: its cells to RAM and its pool pages back (swap preemption); false when they could not be saved.
bool SessionRuntime::swap_out(int b) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    basalt::model::Result r;
    if (!basalt::platform::with_host_memory([&] {
            basalt::core::RunningState rs;
            r = s.running_state(sl.p, true, rs);
            if (r.ok()) r = s.save_cells(sl.swap, sl.p);
            if (!r.ok()) return;
            // the running state too (its head, then its regions): the session's own buffers go back with its cells
            sl.swap_state.resize(rs.bytes());
            std::copy(rs.head.begin(), rs.head.end(), sl.swap_state.begin());
            if (std::string e; !basalt::core::running_copy_out(rs, sl.swap_state.data(), e)) r = {basalt::model::Status::Error, e};
        }))
        r = {basalt::model::Status::Error, kHostRefused};
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "KV pool: slot %d could not be preempted (%s)", b, r.message.c_str());
        sl.swap.clear();
        sl.swap_state.clear();
        return false;
    }
    s.kv_trim(0);
    sl.swapped = true;
    ++preempted_total_;
    basalt::log::info("basalt serve", "KV pool: slot %d preempted at %lld positions, its cells in RAM (%s)", b, (long long) sl.p,
                      s.kv_pool_line().c_str());
    return true;
}

// A request that no single running slot's end can make room for (its pool's free room plus that slot's backing) takes
// its room from the newest running slots (preempted: they resume, oldest first, once the pool backs them); a request
// whose room a running slot's end will cover waits for that end. Models without a pool-fit check fall back to comparing
// against the longest running conversation. `refused` is the pool's refusal of the request: returned as it is when no
// slot is preempted, so the request ends with the pool's own reason.
basalt::model::Result SessionRuntime::preempt_for(int b, int64_t positions, basalt::model::Result refused) {
    std::vector<RunningSlotCandidate> running;
    for (int i = 0; i < (int) bs.size(); ++i)
        if (i != b && bs[(size_t) i].active && !bs[(size_t) i].swapped) {
            running.push_back({i, bs[(size_t) i].p, (int64_t) bs[(size_t) i].t0.time_since_epoch().count(),
                               sessions_[(size_t) b]->kv_fits_after(positions, *sessions_[(size_t) i])});
        }
    basalt::model::Result r = std::move(refused);
    const std::vector<int> order = preempt_order(positions, running);
    if (order.empty()) return r;
    for (const int y : order) {
        if (!swap_out(y)) continue;
        r = pool_back(b, positions, b != 0);
        if (r.status != basalt::model::Status::Refused) break;
    }
    return r;
}

// A preempted slot back on the card when the pool backs its cells and its next window; false while it cannot.
// Sets *fatal = true on Status::Error (e.g. SharedRefusal from write_beside) so callers abort instead of restoring on damaged state.
bool SessionRuntime::swap_in(int b, bool* fatal) {
    if (fatal) *fatal = false;
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    const int64_t want = std::min<int64_t>(sl.p + s.max_window(), o.max_context);
    // idle conversations leave VRAM for it first (pool_back), as for any running slot; the room kept for a prompt only when none is being
    // read: a whole conversation coming back would leave the rest of the read narrower chunks
    const basalt::model::Result backed = pool_back(b, want, true, /*force_yield=*/true, /*last_resort=*/!in_read_);
    if (!backed.ok()) {
        if (backed.status != basalt::model::Status::Refused) {
            std::printf("ERR %s\n", backed.message.c_str());
            if (fatal) *fatal = true;
            return false;
        }
        // the pool could not back it: say why (once a second a slot) so a stall can be told from a spin
        const double now = busy_now();
        double& said = bs[(size_t) b].resume_said;
        if (now - said >= 1.0) {
            said = now;
            // who holds the pool at this moment: every active slot's state and backing
            std::string owners;
            for (int i = 0; i < (int) bs.size(); ++i) {
                const BSlot& o2 = bs[(size_t) i];
                const std::string line = sessions_[(size_t) i]->kv_pool_line();
                if (!o2.active && line.find("backs 0 MiB") != std::string::npos) continue;
                owners += " | slot " + std::to_string(i) + (o2.active ? "" : " idle") + (o2.swapped ? " swapped" : "") +
                          (o2.partial ? " partial" : "") + (o2.cached ? " cached" : "") +
                          (park_refused(i) ? " park-refused" : "") + " idle=" + std::to_string((int)(busy_now() - o2.idle_busy)) +
                          "s p=" + std::to_string(o2.p) + " " + line;
            }
            basalt::log::warn("basalt serve", "KV pool: slot %d cannot resume at %lld positions (%s)%s", b, (long long) sl.p,
                              backed.message.c_str(), owners.c_str());
        }
        return false;
    }
    basalt::model::Result r = s.restore_cells(sl.swap, sl.p);
    basalt::core::RunningState rs;
    if (r.ok()) r = s.running_state(sl.p, false, rs);
    if (r.ok() && rs.bytes() != sl.swap_state.size()) r = {basalt::model::Status::Error, "the running state's size"};
    if (std::string e; r.ok() && !basalt::core::running_copy_in(rs, sl.swap_state.data(), e)) r = {basalt::model::Status::Error, e};
    if (r.ok()) r = s.running_restored(sl.p, sl.swap_state.data());
    if (r.ok() && (int64_t) sl.ids.size() >= sl.p) r = s.set_history(sl.ids.data(), sl.p);
    if (r.ok()) s.set_adapter(sl.active_adapter());
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "KV pool: slot %d could not resume (%s)", b, r.message.c_str());
        return false;
    }
    sl.swap.clear();
    sl.swap_state.clear();
    sl.swapped = false;
    basalt::log::info("basalt serve", "KV pool: slot %d resumes at %lld positions (%s)", b, (long long) sl.p, s.kv_pool_line().c_str());
    return true;
}

void SessionRuntime::sched_note() {
    int running = 0, swapped = 0;
    std::string which;
    for (size_t b = 0; b < bs.size(); ++b) {
        const BSlot& sl = bs[b];
        running += sl.active && !sl.swapped;
        if (sl.active && sl.swapped) {
            ++swapped;
            which += (which.empty() ? "" : ",") + std::to_string(b);
        }
    }
    // a slot that resumes and another preempted in one round leave both counts as they were: the slots and the
    // preemption count still moved, so the line goes out again
    if (running == sched_running_ && swapped == sched_swapped_ && preempted_total_ == sched_preemptions_ &&
        which == sched_which_)
        return;
    sched_running_ = running;
    sched_swapped_ = swapped;
    sched_preemptions_ = preempted_total_;
    sched_which_ = which;
    std::printf("INFO running=%d preempted=%d preemptions=%lld preempted_slots=%s\n", running, swapped, (long long) preempted_total_,
                which.empty() ? "-" : which.c_str());
    std::fflush(stdout);
}

// Every active slot's next window backed from the KV pool, the longest running first. A stopped request ends before that, without
// asking for room. Preempted slots resume first, oldest first, as the pool has room. A slot the pool cannot back preempts the
// newest running slot (its cells to RAM) and asks again; when nothing newer is left to preempt it sits out the round. When none
// can run, including when every active slot is swapped and none could resume, the newest such request ends (finish `room`): its
// conversation stays cached, so the next round's room comes from it. Before one ends, the reads that gave way leave their parts to
// the pool as idle conversations (release_partials), and the slots ask again in the next round. When every active slot is
// swapped and none resumes, a bounded grace first lets a pending release (a PFREE of a partial read, a slot ending) or a
// re-admission free room before `room` ends requests. While another request reads its prompt (InRead) no slot ends for want of
// room, preempted or not: they wait for the read. Its request is newer than they are, so once it runs a slot that still has its
// cells preempts it; a preempted slot preempts nobody and waits until the pool backs it. While no slot can run beside a disk
// write, a bounded heartbeat says which slots wait for room. Inside a chunk of another session's read (next_chunk_window) a
// slot without room only waits. round_stalled() says that a round did nothing.
namespace {
constexpr auto kSwappedRoomGrace = std::chrono::milliseconds(2000);
constexpr auto kSwappedRoomPause = std::chrono::milliseconds(5);   // between two questions of that grace, for the serving loop
}
bool SessionRuntime::next_batch_window() {
    drain_partial_releases();
    struct InWindow {
        bool& on;
        const bool was;
        Clock::time_point& ended;
        Clock::duration& all;
        const Clock::time_point began = Clock::now();
        ~InWindow() { on = was, ended = Clock::now(), all += ended - began; }
    } in_window{in_window_, in_window_, round_ended_, windows_time_};
    in_window_ = true;
    if (!in_chunk_) chunk_short_ = false;
    stalled_ = false;
    bool ended = false;   // a stopped request ended in this round: its room may serve the next one
    std::vector<int> order;
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active) order.push_back(b);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bs[(size_t) a].t0 < bs[(size_t) b].t0; });
    for (const int b : order) {   // a stopped request ends before anybody asks for room: it needs none, and may leave some
        if (!bs[(size_t) b].stop || pipeline_slot_inflight(b)) continue;
        end_slot(b, "cancel");   // (a preempted one without coming back: its conversation goes to the RAM tier)
        ended = true;
    }
    if (ended) std::fflush(stdout);
    for (const int b : order) {   // preempted slots resume oldest first; a younger one waits behind an older one
        const BSlot& sl = bs[(size_t) b];
        if (!sl.active || !sl.swapped) continue;
        if (in_chunk_) continue;     // no cells come back in the middle of another session's pass
        bool fatal = false;
        if (!swap_in(b, &fatal)) {
            if (fatal) return false;
            continue;   // a younger (smaller) one may still fit: do not wait behind it
        }
    }
    std::vector<uint8_t> was = std::move(pool_ready_);
    pool_ready_.assign(bs.size(), 1);
    int ready = 0, newest = -1, newest_swapped = -1;
    for (const int b : order) {
        if (pipeline_slot_inflight(b)) {   // already backed before stage 0 and currently running on card 1
            ++ready;
            continue;
        }
        const BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        if (sl.swapped) {
            pool_ready_[(size_t) b] = 0;
            newest_swapped = b;
            continue;
        }
        const int64_t want = std::min<int64_t>(sl.p + sessions_[(size_t) b]->max_window(), o.max_context);
        basalt::model::Result r = pool_back(b, want, true, false, /*last_resort=*/true);
        // swap preemption: the newest running slot (younger than this one) gives its pages back, until this one fits
        for (auto it = order.rbegin(); !in_chunk_ && r.status == basalt::model::Status::Refused && it != order.rend() && *it != b; ++it) {
            const BSlot& y = bs[(size_t) *it];
            if (!y.active || y.swapped) continue;
            // a job in flight on the split pipeline lands before a running slot gives its pages up: the job may hold that slot
            bool job_in_flight = false;
            for (int s = 0; s < (int) bs.size() && !job_in_flight; ++s) job_in_flight = pipeline_slot_inflight(s);
            if (!drain_split_pipeline()) return false;
            if (job_in_flight) {   // the landed job may have freed the room: ask again before a running slot is swapped out
                r = pool_back(b, want, true, false, /*last_resort=*/true);
                if (r.status != basalt::model::Status::Refused) continue;
            }
            if (!y.active || !swap_out(*it)) continue;   // the drain may have ended this slot
            r = pool_back(b, want, true, false, /*last_resort=*/true);
        }
        const bool waited = (size_t) b < was.size() && !was[(size_t) b];
        if (r.ok()) {
            if (waited) basalt::log::info("basalt serve", "KV pool: slot %d goes on at %lld positions", b, (long long) sl.p);
            ++ready;
            continue;
        }
        if (r.status != basalt::model::Status::Refused) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        pool_ready_[(size_t) b] = 0;
        newest = b;
        if (!waited) basalt::log::info("basalt serve", "KV pool: slot %d waits at %lld positions for room (%s)", b, (long long) sl.p,
                                       r.message.c_str());
    }
    // inside a chunk of a read: its end may make room
    if (in_chunk_ && ready == 0 && (newest >= 0 || newest_swapped >= 0)) {
        stalled_ = !ended;
        return true;
    }
    // Every active slot is swapped and none could resume: no running slot can give room back, so this is the same
    // none-can-run escape as a running slot the pool cannot back (the newest such request ends with `room`), after a
    // bounded grace so a pending PFREE/release can free a partial or idle holder first.
    const bool all_swapped_blocked = ready == 0 && newest < 0 && newest_swapped >= 0;
    if (all_swapped_blocked) newest = newest_swapped;
    if (ready == 0 && newest >= 0 && disk.writing_here()) {   // beside a write: its end may make room
        const Clock::time_point now = Clock::now();
        if (room_beat_.time_since_epoch().count() == 0 || now - room_beat_ >= std::chrono::seconds(10)) {
            room_beat_ = now;
            for (const int b : order)
                if (bs[(size_t) b].active && !pool_ready_[(size_t) b]) {
                    basalt::log::info("basalt serve", "KV pool: slot %d still waits at %lld positions for room (write in progress)",
                                      b, (long long) bs[(size_t) b].p);
                    std::printf("WAIT %d %lld\n", b, (long long) bs[(size_t) b].p);
                }
            std::fflush(stdout);
        }
        stalled_ = !ended;
        return true;
    }
    if (ready == 0 && newest >= 0 && in_read_) {   // a round between two chunks of a read, or before the first: they wait for its end
        sched_note();
        stalled_ = !ended;
        return true;
    }
    if (all_swapped_blocked) {
        const Clock::time_point now = Clock::now();
        if (swapped_room_since_.time_since_epoch().count() == 0) {
            swapped_room_since_ = now;
            basalt::log::info("basalt serve", "KV pool: every active slot is swapped; waiting up to %lld ms for a release before ending slot %d's request",
                              (long long) kSwappedRoomGrace.count(), newest_swapped);
        }
        if (now - swapped_room_since_ < kSwappedRoomGrace) {
            sched_note();
            stalled_ = !ended;
            if (stalled_) std::this_thread::sleep_for(kSwappedRoomPause);   // the serving loop asks again at once
            return true;
        }
    } else {
        swapped_room_since_ = Clock::time_point{};
    }
    if (ready == 0 && newest >= 0 && release_partials(-1)) {   // the next round moves out what those reads have read
        basalt::log::info("basalt serve", "KV pool: every active slot waits for room; a read that gave way no longer holds its part in VRAM");
        sched_note();
        return true;
    }
    if (ready == 0 && newest >= 0) {
        basalt::log::warn("basalt serve", "KV pool: every active slot waits for room; slot %d's request ends at %lld positions",
                          newest, (long long) bs[(size_t) newest].p);
        end_slot(newest, "room");
        pool_ready_[(size_t) newest] = 1;
        // The last active slot left: the next batch must start its own grace, not inherit the expired one. While other
        // slots remain blocked in this batch the timer stays expired so they end newest-first without another wait.
        if (!batch_running()) swapped_room_since_ = Clock::time_point{};
        std::fflush(stdout);
        sched_note();
        return true;
    }
    lone_wide = order.size() == 1 && ready == 1 && lone_wide_room(order[0]);
    const bool ok = batch_round();
    sched_note();
    return ok;
}

// The cells of the window a slot takes when it runs alone (ModelSession::lone_window: wider than max_window() only
// while its session holds that window), on top of the window every round's room is asked for.  Backed only when no
// other request is active (a waiting slot's room comes first) and the pool has them: without them the slot keeps the
// window it has room for, so what a request is admitted with, waits for and ends on is what it was before a lone
// slot's window grew.
bool SessionRuntime::lone_wide_room(int b) {
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    const int wide = s.lone_window();
    if (wide <= s.max_window()) return false;
    for (int y = 0; y < (int) bs.size(); ++y)
        if (y != b && bs[(size_t) y].active) return false;
    return pool_back(b, std::min<int64_t>(bs[(size_t) b].p + wide, o.max_context), true).ok();
}

std::vector<basalt::model::ModelSession::ImageKvHold> SessionRuntime::image_holds() const {
    std::vector<basalt::model::ModelSession::ImageKvHold> holds(sessions_.size());
    for (size_t b = 0; b < bs.size() && b < holds.size(); ++b) {
        const BSlot& sl = bs[b];
        if (!sl.swapped)
            holds[b] = {std::max<int64_t>((int64_t) sl.ids.size(), sl.active ? sl.p : 0), sl.active};
    }
    // Slot 0 also serves the solo path. Keep both books' positions if they name the same model session.
    if (solo_out != nullptr || live_ok || solo_busy) {
        const auto& ids = solo_out != nullptr ? solo_out->live : live;
        holds[0].positions = std::max<int64_t>(holds[0].positions, (int64_t) ids.size());
        holds[0].active = holds[0].active || solo_busy;
    }
    return holds;
}

namespace {
constexpr int kEncodeShare = 2;   // the running slots' windows get 1/2 of the time the encoder had before them: a third of the whole
constexpr auto kEncodeTurnEvery = std::chrono::milliseconds(60);   // (short steps, a video's frames, share one turn)
constexpr int kEncodeGiveBack = 3;   // the encoder works this many times as long as its last give-back took before the next one,
constexpr auto kEncodeTurnLatest = std::chrono::milliseconds(400);   // up to this: the replies wait for it
constexpr auto kEncodeRest = std::chrono::seconds(3);              // after a turn that found every slot without room
constexpr auto kEncodeSign = std::chrono::seconds(1);
}  // namespace

// Between two steps of an encode (a video's decoded frames, its pairs, a request's pictures): the server hears `ENC AT <done> <total>`
// (0: not known) once a second, and the running slots write when their turn is due. The encoder gives everything back before a
// window, as at the command's end, and borrows again with its next picture; with no slot able to write it keeps what it has. False
// ends the command: it was stopped, a window failed (`en` says how), or the encoder's memory did not come back. The RAM guard's
// critical level, which stops a prompt read, stops neither the encode nor the replies beside it.
bool SessionRuntime::enc_turn(Encode& en, int64_t done, int64_t total) {
    basalt::core::progress_beat();
    const Clock::time_point t0 = Clock::now();
    if (t0 - en.said >= kEncodeSign) {
        en.said = t0;
        std::printf("ENC AT %lld %lld\n", (long long) done, (long long) total);
        std::fflush(stdout);
    }
    const auto stopped = [&] { return stop_requested(); };
    if ((en.stopped = stopped())) return false;
    const auto ready = [&] {
        if (stopped() || !batch_on()) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        return prompt_read_queue(in_lines, bs);
    };
    if (!en.turns.due(t0) || !ready() || (t0 < en.rest && !stop_due())) return true;
    try {
        Clock::duration gave{};
        if (en.lent) {
            en.ses.images_done();
            gave = Clock::now() - t0;
        }
        en.lent = false;
        if (en.ses.images_lost()) return false;
        const BusyScope busy_scope("batch window");
        const BusyClock busy(busy_s, busy_on, busy_from);
        const auto active = [&] { return std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; }); };
        const auto before = active();
        const basalt::model::OthersTurn turn = en.turns.take(false, ready, [&] { ++en.windows; return next_batch_window(); },
                                                             [&] { return round_stalled(); });
        if (turn == basalt::model::OthersTurn::Failed || !drain_split_pipeline()) {
            en.failed = true;
            return false;
        }
        en.turns.every = std::clamp<Clock::duration>(gave * kEncodeGiveBack, kEncodeTurnEvery, kEncodeTurnLatest);
        if (turn == basalt::model::OthersTurn::Ran && round_stalled()) en.rest = Clock::now() + kEncodeRest;
        // (as dispatch does after a window)
        if (park_pool_active()) shed_if_low();
        else (void) shed_unused();
        stats_tick(active() != before);
    } catch (...) {
        en.thrown = std::current_exception();
        return false;
    }
    en.turns_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    en.ses.images_begin(image_holds());
    return true;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms> [fit=WxH]` per image, or one `ENC ERR
// <message>`. `fit` is the encoder's pixel canvas, independent of the embedding grid.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group. The running slots write on in turns (enc_turn), and those
// without room for their next window wait for the end, as beside a prompt read. After a STOP: the lines of the pictures that were
// finished, whose files stay, then `ENC ERR stopped`; a video leaves no file.
Flow SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    std::vector<std::string> replies;
    std::string fail;
    Encode en{session(), {kEncodeTurnEvery, kEncodeShare}};
    // the pictures of several requests are a command each, with hardly a window between two: what the replies have not had of their
    // share, and have not written since, comes before this one's first picture, as long as one of them still runs
    const auto owed = [&](const BSlot& b) { return b.active && last_picture && b.t0 < *last_picture; };
    if (std::any_of(bs.begin(), bs.end(), owed))
        en.turns.owe(std::clamp<Clock::duration>(enc_owed_.windows - (windows_time_ - enc_owed_.at),
                                                 Clock::duration::zero(), kEncodeTurnLatest));
    const InRead in_read(*this);
    const RestoreActive restore{*this};
    const struct Encoding {
        bool& on;
        explicit Encoding(bool& flag) : on(flag) { on = true; }
        ~Encoding() { on = false; }
    } scope(encoding);
    const Clock::time_point t0 = Clock::now();
    en.ses.images_begin(image_holds());
    // a picture the host has no memory for is refused alone: its request ends with that, and the engine serves on
    if (!basalt::platform::with_host_memory([&] { enc_read(en, cmd, video, replies, fail); }))
        fail = "out of memory: the host refused an allocation" + basalt::platform::commit_headroom_note();
    if (en.thrown) std::rethrow_exception(en.thrown);
    if (en.failed) return Flow::error;
    en.ses.images_done();
    last_picture = Clock::now();
    enc_owed_ = {batch_on() ? std::clamp<Clock::duration>(en.turns.budget(last_picture.value()),
                                                          Clock::duration::zero(), kEncodeTurnLatest)
                            : Clock::duration::zero(),
                 windows_time_};
    if (en.ses.images_lost()) {   // the model said why: the engine ends in order, and the server starts it again
        std::printf("ERR the memory lent to the image encoder did not come back\n");
        std::fflush(stdout);
        return Flow::quit;
    }
    if (en.windows > 0)
        basalt::log::info("basalt batch", "%lld windows (%.0f ms) beside %s of %.0f ms", (long long) en.windows, en.turns_ms,
                          video ? "a video" : "pictures", std::chrono::duration<double, std::milli>(last_picture.value() - t0).count());
    // the server raises the refusal to the client; the engine log keeps it beside the cache and KV lines that explain it
    if (!fail.empty()) basalt::log::info("basalt serve", "the %s could not be read: %s", video ? "video" : "image", fail.c_str());
    if (fail.empty() || en.stopped)
        for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    std::fflush(stdout);
    return Flow::next;
}

/// The pictures or the video of `cmd` through the session's encoder into their files: a reply per picture, or `fail`.
void SessionRuntime::enc_read(Encode& en, const std::string& cmd, bool video, std::vector<std::string>& replies, std::string& fail) {
    basalt::model::ModelSession& ses = en.ses;
    const auto turn = [&](int64_t done, int64_t total) {   // false, and `fail` set, when the command ends here
        if (enc_turn(en, done, total)) return true;
        fail = "stopped";
        return false;
    };
    const auto decoding = [&](int64_t frames) { return enc_turn(en, frames, 0); };
    const bool retain = cmd.rfind("ENCM ", 0) == 0;
    struct Close {
        void operator()(std::FILE* f) const { std::fclose(f); }
    };
    using File = std::unique_ptr<std::FILE, Close>;   // (closed whichever way this ends)
    // Output file guard: checks ferror, fflush, and fclose (preserving errno), and removes the partial file on any
    // write/flush/close/encode failure or exception so a full disk never leaves truncated output behind.
    struct PartFile {
        std::FILE* f = nullptr;
        std::string path;
        ~PartFile() { discard(); }
        bool open(const std::string& p, int& err_no) {
            discard();
            path = p;
            errno = 0;
            f = basalt::platform::open_file_utf8(path, "wb");
            if (!f) {
                err_no = errno;
                return false;
            }
            return true;
        }
        void discard() {
            if (!f) return;
            std::fclose(f);
            f = nullptr;
            (void) basalt::platform::remove_file(path);
        }
        bool finish(int& err_no) {
            if (!f) return false;
            std::FILE* const fo = f;
            f = nullptr;
            bool ok = true;
            if (std::ferror(fo) != 0) {
                ok = false;
                if (err_no == 0) err_no = errno;
            }
            if (ok) {
                errno = 0;
                if (std::fflush(fo) != 0) {
                    ok = false;
                    err_no = errno;
                }
            }
            errno = 0;
            if (std::fclose(fo) != 0 && ok) {
                ok = false;
                err_no = errno;
            }
            if (!ok) (void) basalt::platform::remove_file(path);
            return ok;
        }
    };
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_error = [](const char* verb, const std::string& path, int err_no) {
        return std::string(verb) + path + (err_no != 0 ? " (errno " + std::to_string(err_no) + ")" : "");
    };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, basalt::model::ImageGrid grid, int& err_no) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        errno = 0;
        const bool ok = std::fwrite(hdr, sizeof hdr, 1, fo) == 1 &&
                        std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
        if (!ok) err_no = errno;
        return ok;
    };
    if (video) {
        std::string vpath, opath;
        basalt::vision::VideoOptions vo;
        const basalt::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        vo.tick = decoding;
        basalt::vision::Video v;
        const auto te = Clock::now();
        const auto encode_ms = [&] { return std::max(0, ms_since(te) - (int) en.turns_ms); };
        if (!ses.reads_patches()) vo.fps = 0;   // a request that names no rate takes the model processor's
        if (!ses.reads_patches() && !ses.reads_video()) fail = "this model reads no video";
        else if (!basalt::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else if (!ses.reads_patches()) {   // the model's own processor
            PartFile out;
            int we = 0;
            if (!out.open(opath, we)) fail = write_error("cannot write ", opath, we);
            int groups = 0;
            basalt::model::ImageGrid grid;
            std::vector<double> times;
            int64_t written = 0;
            const auto put = [&](const std::vector<float>& rows, int n) {
                en.lent = true;
                if (!write_record(out.f, rows, n, {0, 0}, we)) {
                    fail = write_error("short write to ", opath, we);
                    return false;
                }
                ++written;
                if (groups > 0 && written >= groups) return true;   // final group: do not discard completed file on late STOP
                return turn(written, groups);
            };
            if (out.f) {
                const basalt::model::Result er = ses.encode_video(vpath, vo.fps, vo.max_frames, put, groups, grid, times, decoding);
                if (!er.ok() && fail.empty()) fail = er.message.empty() ? "video encoding failed" : er.message;
                if (!fail.empty()) out.discard();
                else if (!out.finish(we)) fail = write_error("cannot write ", opath, we);
            }
            if (fail.empty())
                replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) +
                                  " " + std::to_string(encode_ms()) + " " + basalt::vision::times_text(times));
        } else if (!basalt::vision::read_video(vpath, vo, v, fail)) {
        } else {
            std::vector<float> patches, rows;
            basalt::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            std::vector<uint8_t>().swap(v.frames);   // release decoded RGB frames before group encoding
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            if (groups <= 0) {
                fail = "video has no frames";
            } else {
                const size_t per = patches.size() / (size_t) groups;
                PartFile out;
                int we = 0;
                if (!out.open(opath, we)) fail = write_error("cannot write ", opath, we);
                std::vector<float> part(per);
                for (int gi = 0; fail.empty() && gi < groups && turn(gi, groups); ++gi) {
                    en.lent = true;
                    std::copy_n(patches.data() + (size_t) gi * per, per, part.data());
                    const basalt::model::Result er = ses.encode_patches(part, v.canvas.w, v.canvas.h, rows);
                    if (!er.ok()) fail = er.message.empty() ? "video encoding failed" : er.message;
                    else if (!write_record(out.f, rows, nx * ny, {nx, ny}, we)) fail = write_error("short write to ", opath, we);
                }
                if (!fail.empty()) out.discard();
                else if (!out.finish(we)) fail = write_error("cannot write ", opath, we);
                if (fail.empty())
                    replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                      std::to_string(encode_ms()) + " " +
                                      basalt::vision::times_text(basalt::vision::group_times(v.indices, v.fps)));
            }
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        constexpr const char* usage = "expected: ENC <image> <out> ...";
        for (;;) {
            in >> std::ws;
            if (in.eof()) break;
            if (!(in >> std::quoted(word)) || word.empty()) { fail = usage; break; }
            const int next = in.peek();
            if (next != std::char_traits<char>::eof() && !std::isspace(static_cast<unsigned char>(next))) {
                fail = usage;
                break;
            }
            words.push_back(word);
        }
        if (words.empty() || words.size() % 2 != 0) fail = usage;
        struct Written {   // the files of a command that is refused go, also when a picture finds no memory; not those of a stopped one
            std::vector<std::string> paths;
            bool keep = false;
            ~Written() {
                if (!keep)
                    for (const std::string& p : paths) (void) basalt::platform::remove_file(p);
            }
        } written;
        for (size_t i = 0; i + 1 < words.size() && fail.empty() && turn((int64_t) i / 2, (int64_t) words.size() / 2); i += 2) {
            std::vector<uint8_t> bytes;
            if (const File in_file{basalt::platform::open_file_utf8(words[i], "rb")}) {
                uint8_t buf[16384];
                for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, in_file.get())) > 0;)
                    bytes.insert(bytes.end(), buf, buf + got);
            }
            std::vector<float> rows;
            int rows_n = 0;
            basalt::model::ImageGrid grid;
            const auto te = Clock::now();
            en.lent = true;
            const basalt::model::Result er = bytes.empty() ? basalt::model::Result{basalt::model::Status::Error, "cannot read the image " + words[i]}
                                                           : ses.encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (!er.ok()) { fail = er.message.empty() ? "image encoding failed" : er.message; break; }
            if (basalt::core::diagnostics().decode_timing)
                basalt::log::info("basalt serve", "image %zu/%zu: grid %dx%d, %d rows, encoder %d ms",
                                  i / 2 + 1, words.size() / 2, grid.nx, grid.ny, rows_n, ms_since(te));
            PartFile out;
            int we = 0;
            if (!out.open(words[i + 1], we)) {
                fail = write_error("cannot write ", words[i + 1], we);
                break;
            }
            if (!write_record(out.f, rows, rows_n, grid, we)) {
                out.discard();
                fail = write_error("short write to ", words[i + 1], we);
                break;
            }
            if (!out.finish(we)) {
                fail = write_error("cannot write ", words[i + 1], we);
                break;
            }
            written.paths.push_back(words[i + 1]);
            std::string handle;
            if (retain) {
                Block block;
                block.n_rows = rows_n;
                block.grid = grid;
                const int64_t dims[3] = {rows_n, grid.nx, grid.ny};
                block.hash = fnv1a(dims, sizeof dims);
                block.hash = fnv1a(rows.data(), rows.size() * sizeof(float), block.hash);
                block.rows = std::make_shared<const std::vector<float>>(std::move(rows));
                handle = media_cache.put(std::move(block));
            }
            const std::string fit = grid.w > 0 && grid.h > 0 ? " fit=" + std::to_string(grid.w) + "x" + std::to_string(grid.h) : "";
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)) + fit + (handle.empty() ? "" : " media=" + handle));
        }
        written.keep = fail.empty() || en.stopped;
    }
}

}  // namespace basalt::program::serve
