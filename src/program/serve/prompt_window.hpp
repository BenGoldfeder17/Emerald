// src/program/serve/prompt_window.hpp - scheduling batch windows between synchronized prompt chunks.
#pragma once

#include "basalt/model/others_turn.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// A prompt may release control without consuming the serving loop's other commands.
inline bool prompt_yield_queue(std::deque<std::string>& lines, int slot) {
    for (auto it = lines.begin(); it != lines.end();) {
        if (it->rfind("BYIELD ", 0) != 0) { ++it; continue; }
        const int b = std::atoi(it->c_str() + 7);
        it = lines.erase(it);
        if (b == slot) return true;
    }
    return false;
}

/// The loops below run a round (`next`) while one is `ready` and their time lasts. A round can also find that every running slot waits
/// for room and do nothing (`stalled`, asked after it: SessionRuntime::round_stalled). Only the work beside or an ending slot changes
/// that, so the loop ends there: repeated until its time is up it would hold the read or the write for nothing.
struct NeverStalled {
    bool operator()() const { return false; }
};

/// Admission can defer a short prompt's tail. Newly admitted slots get a bounded turn before a parked read resumes.
template <class Slots, class Halted, class Ready, class Next, class Stalled = NeverStalled>
bool prompt_first_windows(Slots& slots, Halted halted, Ready ready, Next next, Stalled stalled = {}) {
    std::vector<bool> newly_admitted;
    for (const auto& s : slots) newly_admitted.push_back(s.active && s.produced <= 1);
    for (int round = 0; round < 64 && !halted(); ++round) {
        bool first = false;
        for (size_t b = 0; b < slots.size(); ++b) {
            const auto& s = slots[b];
            first = first || (newly_admitted[b] && s.active && s.produced < std::min<int64_t>(s.max_new, 16));
        }
        if (!first || !ready()) return true;
        if (!next()) return false;
        if (stalled()) return true;
    }
    return true;
}

/// True when a fresh between-chunks admission read should let newly admitted slots take a bounded first turn before chunk 1.
inline bool prompt_first_windows_before_read(bool batch_running, int64_t remaining, int window_rows,
                                             int64_t between_min_rows, int beside_rows) {
    if (!batch_running || window_rows <= 0 || beside_rows <= window_rows) return false;
    const int64_t floor = between_min_rows > 0 ? between_min_rows : (int64_t) window_rows;
    return remaining >= floor;
}

/// The first turn of slots admitted just now before a read starts, or goes on after it gave way to them (`resumed`), and the windows
/// it takes: those of a model whose reads give way at any chunk (`yieldable`), or those that run between a read's chunks.
enum class FirstTurn { none, prompt_windows, read_windows };
inline FirstTurn first_turn_before_read(bool resumed, bool yieldable, bool batch_running, int64_t remaining, int window_rows,
                                        int64_t first_turn_rows, int beside_rows) {
    if (resumed && yieldable) return FirstTurn::prompt_windows;
    return prompt_first_windows_before_read(batch_running, remaining, window_rows, first_turn_rows, beside_rows) ? FirstTurn::read_windows
                                                                                                                 : FirstTurn::none;
}

/// Apply leading stops for active slots; false when a command holds its place before the next window. Lines that change
/// nothing a window runs are passed over and stay in the queue for dispatch: "TRACE" (its trace_reply is a no-op once a
/// window's gaps_flush answered it), a held prompt's PFREE (which reaches this queue only on an engine without slots), a
/// stop for a slot that is not running (one that ended meanwhile, or the slot being admitted), and those `pass` names. These
/// lines do not hold the running slots behind a long read.
template <class Slot, class Pass>
bool apply_leading_stops(std::deque<std::string>& lines, std::vector<Slot>& slots, Pass pass) {
    for (size_t i = 0; i < lines.size();) {
        const std::string& cmd = lines[i];
        if (cmd == "TRACE" || cmd.rfind("PFREE ", 0) == 0 || pass(cmd)) { ++i; continue; }   // passed over, not popped
        if (cmd.rfind("BSTOP ", 0) != 0) return false;
        const int b = std::atoi(cmd.c_str() + 6);
        if (b < 0 || b >= (int) slots.size() || !slots[(size_t) b].active) { ++i; continue; }
        slots[(size_t) b].stop = true;
        lines.erase(lines.begin() + (long) i);
    }
    return true;
}

/// The windows outside a read's chunks: none while another command waits, and while a slot runs.
template <class Slot>
bool prompt_window_queue(std::deque<std::string>& lines, std::vector<Slot>& slots) {
    if (!apply_leading_stops(lines, slots, [](const std::string&) { return false; })) return false;
    // A swapped-out slot cannot decode until KV room returns; only a pending BSTOP still needs a round to cancel it.
    for (const Slot& s : slots)
        if (s.active && (!s.swapped || s.stop)) return true;
    return false;
}

/// The windows during a prompt read, beside a chunk or between two, go on whatever waits behind the read: the next
/// request's command is taken once the read is done either way, so holding the windows for it stalls the running slots
/// for the rest of the read. The leading stops apply first, also those behind a BYIELD, which waits for the end of the
/// read's part, and a CACHE CLEAR, which waits for the read's: else a stopped slot wrote on, unread, until then. No
/// admission passes them while a prompt is read, so a stop cannot reach the slot's next request. True while a slot runs, a
/// swapped-out one too: the reply it was swapped out for may have ended, and nobody else asks for its room until the read is over.
template <class Slot>
bool prompt_read_queue(std::deque<std::string>& lines, std::vector<Slot>& slots) {
    (void) apply_leading_stops(lines, slots, [](const std::string& cmd) { return cmd.rfind("BYIELD ", 0) == 0 || cmd == "CACHE CLEAR"; });
    return std::any_of(slots.begin(), slots.end(), [](const Slot& s) { return s.active; });
}

/// The sampler counter of a window whose first `forced` rows are prompt rows: the sampler adds the row, so row `forced`
/// draws index `drawn`.
inline uint64_t window_counter(uint64_t drawn, int forced) { return drawn - (uint64_t) forced; }

/// A prompt's tail past its turn checkpoint, `at` == `turn_at`, read whole by the first decode window: it ends the
/// prompt (`to` == `n` - 1, past `at`) and fits in `rows`.
inline bool tail_in_first_window(int64_t at, int64_t turn_at, int64_t to, int64_t n, int64_t rows) {
    return turn_at > 0 && at == turn_at && to == n - 1 && to > at && n - at <= rows;
}

/// Beside work of another kind on the serving thread, run at least one ready window. Start another while less than half that work's time
/// has elapsed.
template <class Clock, class Ready, class Next, class Stalled = NeverStalled>
bool prompt_decode_windows(std::chrono::time_point<Clock> chunk_start, Ready ready, Next next, Stalled stalled = {}) {
    const auto start = Clock::now();
    const auto budget = (start - chunk_start) / 2;
    do {
        if (!ready()) break;
        if (!next()) return false;
    } while (!stalled() && Clock::now() - start < budget);
    return true;
}

/// The running slots' turns beside a read on the serving thread. Between two chunks (`chunk_end`) they get at least one window and more for
/// half the time the read had since their last turn. A model that stops between a chunk's layers (PrefillRequest::others_turn) gives
/// them turns there as well (`take`): after each `every` of reading, for 1/`share` of it. The time a turn's last window took past its
/// share comes off the next ones, so that many short turns cost the read what one long turn did; at most one `every`, since the first
/// window after a start can take half a second (its kernels load) and the replies would wait for the read to make up for it.
template <class Clock>
struct ReadTurns {
    using Duration = typename Clock::duration;
    using Turn = basalt::model::OthersTurn;
    Duration every{};
    int share = 2;
    std::chrono::time_point<Clock> since = Clock::now();   ///< the end of the last turn: the read has had the card from here
    Duration over{};       ///< what the turns took past their share
    bool inside = false;   ///< a turn ran inside this chunk

    Duration budget(std::chrono::time_point<Clock> now) const { return (now - since) / share - over; }
    /// Whether `take` would run a window now.
    bool due(std::chrono::time_point<Clock> now) const { return now - since >= every && budget(now) > Duration::zero(); }
    /// A share the windows have not had yet, from work of the same kind that ended before this began.
    void owe(Duration windows) { if (windows > Duration::zero()) since -= windows * share; }

    template <class Ready, class Next, class Stalled = NeverStalled>
    Turn take(bool idle, Ready ready, Next next, Stalled stalled = {}) {
        const auto start = Clock::now();
        if (!idle && !due(start)) return Turn::None;
        if (!ready()) return Turn::None;
        inside = true;
        if (idle) {   // the read waits for the SSD: a window costs it nothing
            if (!next()) return Turn::Failed;
            since += Clock::now() - start;
            return Turn::Ran;
        }
        return windows(start, budget(start), ready, next, stalled) ? Turn::Ran : Turn::Failed;
    }
    /// False when a window failed.
    template <class Ready, class Next, class Stalled = NeverStalled>
    bool chunk_end(Ready ready, Next next, Stalled stalled = {}) {
        if (!inside) over = Duration::zero();
        const auto start = Clock::now();
        const bool ok = windows(start, (start - since) / 2 - over, ready, next, stalled);
        if (!inside) over = Duration::zero();
        inside = false;
        return ok;
    }

private:
    template <class Ready, class Next, class Stalled>
    bool windows(std::chrono::time_point<Clock> start, Duration budget, Ready ready, Next next, Stalled stalled) {
        do {
            if (!ready()) break;
            if (!next()) return false;
        } while (!stalled() && Clock::now() - start < budget);
        since = Clock::now();
        over = std::clamp(since - start - budget, Duration::zero(), std::max(every, Duration::zero()));
        return true;
    }
};

/// Chunk grid boundary and optional next-chunk lookahead span for a gridded text read in [at, text_end).
struct PromptGridSlice {
    int grid = 0;
    int64_t end = 0;
    bool beside = false;
    bool between = false;
    int next_n = 0;
};

inline bool admission_gridded(bool batch_on, int admit_slot, size_t n_slots, bool slot_idle, int prompt_cache) {
    return (batch_on || (admit_slot >= 0 && n_slots > 1 && prompt_cache > 0)) && slot_idle;
}

inline bool admission_can_yield(int admit_slot, size_t n_slots, bool has_ppl, int prompt_cache) {
    return admit_slot >= 0 && n_slots > 1 && (size_t) admit_slot < n_slots && !has_ppl && prompt_cache > 0;
}

/// `one_part`: a read beside running slots shorter than the model's prefill_between_min_rows, read whole.
/// `alone_min_rows`: the fewest rows a chunk holds with no slot running (prefill_alone_min_rows). `rest_rows` above 0: parts of the
/// grid's size from where the read starts, a rest of at most that many rows with the part before it (prefill_rest_rows).
inline PromptGridSlice plan_prompt_grid(int64_t at, int64_t text_end, bool gridded, bool batch_running,
                                        int window_rows, int alone_rows, int beside_rows, bool one_part = false,
                                        int alone_min_rows = 0, int rest_rows = 0) {
    PromptGridSlice s;
    s.grid = gridded ? (batch_running ? (one_part ? 0 : window_rows) : alone_rows) : 0;
    const auto part_end = [&](int64_t from) {
        if (rest_rows <= 0) return std::min(text_end, (from / s.grid + 1) * s.grid);
        return text_end - from - s.grid <= rest_rows ? text_end : from + s.grid;
    };
    s.end = s.grid > 0 ? part_end(at) : text_end;
    if (s.grid > 0 && !batch_running && rest_rows <= 0) {
        if (s.end - at < alone_min_rows) s.end = std::min(text_end, s.end + s.grid);
        if (text_end - s.end < alone_min_rows) s.end = text_end;
    }
    s.beside = s.grid > 0 && batch_running && s.end - at >= beside_rows;
    s.between = s.grid > 0 && batch_running && !s.beside;
    if (s.grid > 0 && s.end < text_end && !s.between && !s.beside) s.next_n = (int) (part_end(s.end) - s.end);
    return s;
}

}  // namespace basalt::program::serve
