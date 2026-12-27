// tests/program/prompt_turn_test.cpp - a prompt read beside a running slot by a session whose pass takes long and lets the slot's
// windows run inside it (PrefillRequest::others_turn): when they run, how the read is cut, and how it ends when one fails or
// has no room. Also a chunk read on a thread of its own beside the windows, when the host refuses either side memory.
// CPU only: a session that takes its time and records what runs.
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/beside.hpp"

#include "basalt/platform/refused.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int32_t kEos = 2, kTurn = 3;
using Span = std::pair<int64_t, int64_t>;   // from, to
using Spans = std::vector<Span>;

struct Log {
    Spans parts;                      // the reader's calls
    std::vector<int64_t> tail_from;   // [call] where the read counts its rows from for the states it keeps before the turn
    std::vector<int> turns;           // [call] how often a turn was offered
    std::vector<int> inside;          // [call] the writer's windows inside it
    std::vector<int> behind;          // [call] ... and after it, up to the next one
    bool reading = false;
    bool ended_early = false;         // a turn failed, and the read ended
    int fail_at = -1;                 // the writer's window that fails
    int windows = 0;
    bool short_inside = false;        // the card has no room for the writer's next cells inside a call ...
    bool says_so = false;             // ... and its session says so before (kv_room_wanted)
    bool short_between = false;       // ... nor before the read's first call and between two of them
    std::atomic<bool> short_beside{false};   // ... nor beside a chunk on a thread of its own
    bool lends_last = false;          // the card has room kept for a next prompt, and gives it a reply that asks last
    int only = 0;                     // the one writer that lacks room (0: all)
    bool in_read = false;             // the read's request is under way
    int refused = 0, refused_between = 0, lent = 0, lent_inside = 0;
    int brought_back = 0;             // cells of a swapped slot copied back while the read was in a call
    bool keeps = false;               // the sessions can give a swapped slot its cells and state back
    std::function<void(int, int)> on_step;   // (call, step), before the step
    std::function<void(int)> on_beside;      // (step), on the chunk's own thread
    std::atomic<int> beside{0};       // chunks on a thread of their own that are under way
    int windows_beside = 0;           // the writers' windows that began while one was
    double longest_beside = 0;        // the longest the first writer waited for its next window in it, ms
    Clock::time_point last_beside{};
    int threw = 0;                    // ... or had begun when a window of the writer was refused memory
};

struct FakeSession final : basalt::model::ModelSession {
    Log& log;
    bool writer;
    int steps = 0;                    // the pieces of 30 ms of a call
    int between = 0;                  // the parts beside running slots (0: the grid's, with a turn between two)
    bool asks = true;                 // it lets the windows in
    bool last_idle = false;           // it waits for the SSD at the last step of a call: a turn at once
    int64_t first_turn = 1000;        // from here on a read gives slots admitted just now their first windows
    int slot = 0;
    FakeSession(Log& l, bool w) : log(l), writer(w) {}

    int prefill_window_rows() const override { return 16; }
    int beside_rows = 1 << 30;        // from here on a chunk runs beside the windows
    int slices = 20, slice_ms = 5;    // ... its slices, how long each takes and what each costs of the step's share
    int64_t slice_cost = basalt::model::kStepTokens / 4;
    bool no_memory = false;           // the host refuses this session an allocation in such a chunk, or in a window beside it
    int prefill_beside_rows() const override { return beside_rows; }
    int prefill_between_rows() const override { return between; }
    int prefill_rest_rows() const override { return 2; }
    int64_t prefill_first_turn_rows() const override { return first_turn; }
    size_t running_bytes() const override { return 16; }
    uint64_t kv_room_wanted(int64_t) override { return no_room() && log.reading && log.says_so ? 1 : 0; }
    bool no_room() const {
        if (!writer || (log.only != 0 && slot != log.only)) return false;
        if (log.short_beside || log.beside.load() > 0) return log.short_beside;   // (full from the read's start: a round may ask before the chunk's thread runs)
        return log.reading ? log.short_inside : log.in_read && log.short_between;
    }
    basalt::model::Result kv_back(int64_t) override {
        if (!no_room()) return {};
        ++log.refused;
        if (!log.reading) ++log.refused_between;
        return {basalt::model::Status::Refused, "a test's card is full"};
    }
    basalt::model::Result kv_back_last(int64_t positions) override {
        if (!log.lends_last) return ModelSession::kv_back_last(positions);
        ++(log.reading ? log.lent_inside : log.lent);
        return {};
    }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>&, int64_t) override { return {}; }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override {
        if (log.reading) ++log.brought_back;
        if (log.keeps) return {};
        return {basalt::model::Status::Error, "a test keeps no cells"};
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        if (r.beside) {
            log.last_beside = Clock::now();
            ++log.beside;
            for (int i = 0; i < slices; ++i) {
                if (log.on_beside) log.on_beside(i);
                std::this_thread::sleep_for(std::chrono::milliseconds(slice_ms));
                basalt::model::beside_take(slice_cost);   // (as a real chunk spends its share)
            }
            if (r.progress) r.progress(r.n_tokens);
            --log.beside;
            if (no_memory) throw std::bad_alloc();
            return {};
        }
        log.parts.push_back({r.pos, r.pos + r.n_tokens});
        log.tail_from.push_back(r.tail_from);
        log.turns.push_back(0), log.inside.push_back(0), log.behind.push_back(0);
        log.reading = true;
        for (int i = 0; i < steps; ++i) {
            if (log.on_step) log.on_step((int) log.parts.size() - 1, i);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            if (!asks || !r.others_turn) continue;
            ++log.turns.back();
            if (r.others_turn(last_idle && i + 1 == steps) == basalt::model::OthersTurn::Failed) {
                log.ended_early = true;
                break;
            }
        }
        log.reading = false;
        return {};
    }
    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState&) override {
        if (log.keeps && writer) return {};
        return {basalt::model::Status::NotImplemented, "a test keeps no state"};
    }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (r.next_token) *r.next_token = writer ? 9 : kEos;
        if (r.row_tokens) std::fill_n(r.row_tokens, r.n_tokens, writer ? 9 : kEos);
        if (!writer) return {};
        if (no_memory && log.beside.load() > 0) {
            ++log.threw;
            throw std::bad_alloc();
        }
        if (log.beside.load() > 0 && slot == 1) {
            const auto now = Clock::now();
            log.longest_beside = std::max(log.longest_beside, std::chrono::duration<double, std::milli>(now - log.last_beside).count());
            log.last_beside = now;
            ++log.windows_beside;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (log.windows++ == log.fail_at) return {basalt::model::Status::Error, "a window that fails"};
        if (!log.parts.empty()) ++(log.reading ? log.inside : log.behind).back();
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() {
        d.n_vocab = 64;
        d.n_embd = 4;
    }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    Log log;
    FakeSession *reader = nullptr, *writer = nullptr;   // (the first writer)
    std::unique_ptr<SessionRuntime> rt;

    explicit Harness(int writers) {
        opts.max_context = 4096;
        opts.batch = 1 + std::max(writers, 1);
        opts.prompt_cache = 8;
        opts.prompt_cache_tail = 0;
        opts.prompt_cache_root = 0;
        opts.conversation_cache_prefault_mib = 0;
        opts.suffix_draft = 0;
        opts.eos_ids = {kEos};
        opts.turn_token = kTurn;
        started.model = std::make_unique<FakeModel>();
        auto r = std::make_unique<FakeSession>(log, false);
        reader = r.get();
        started.sessions.push_back(std::move(r));
        for (int b = 1; b < opts.batch; ++b) {
            auto w = std::make_unique<FakeSession>(log, true);
            w->slot = b;
            if (b == 1) writer = w.get();
            started.sessions.push_back(std::move(w));
        }
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        CHECK(rt->init_before_input() == 0);
        for (int b = 1; b <= writers; ++b) {
            auto& sl = rt->bs[(size_t) b];   // a reply in the middle
            sl.active = true;
            sl.ids = {1, 5, 6, 7, 8};
            sl.x = 9, sl.p = 5;
            sl.produced = 20, sl.max_new = 3000;
            sl.t0 = Clock::now();
        }
    }

    Flow read(int tokens, int turn = -1) {
        std::string ids = "1";
        for (int i = 1; i < tokens; ++i) ids += "," + std::to_string(i == turn ? kTurn : 30 + i % 7);
        rt->admit_slot = 0;
        rt->admit_max_new = 1;
        rt->line = "GEN 1 " + ids;
        SessionRequest req(*rt);
        log.in_read = true;
        const Flow flow = req.execute();
        log.in_read = false;
        return flow;
    }
};

int sum(const std::vector<int>& v) {
    int n = 0;
    for (const int x : v) n += x;
    return n;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    {   // the running reply writes inside the read: a turn after every 60 ms, and the read is not cut for it
        Harness h(1);
        h.reader->steps = 24, h.reader->between = 64;
        CHECK(h.read(41) == Flow::next);
        CHECK(h.log.parts == Spans({{0, 40}}));
        CHECK(h.log.turns.size() == 1 && h.log.turns[0] == 24);
        CHECK(sum(h.log.inside) >= 6);
        CHECK(!h.log.ended_early);
    }
    {   // parts of 64 rows beside a running slot, a rest of up to 2 with the part before it; after a part with turns in it the next one follows
        Harness h(1);
        h.reader->steps = 12, h.reader->between = 64;
        CHECK(h.read(64 + 64 + 2 + 1) == Flow::next);
        CHECK(h.log.parts == Spans({{0, 64}, {64, 130}}));
        CHECK(h.log.inside.size() == 2 && h.log.inside[0] >= 1 && h.log.inside[1] >= 1 && h.log.behind[0] == 0);
    }
    {   // a session that lets nobody in keeps its grid, and the slot's turn between two parts
        Harness h(1);
        h.reader->steps = 1, h.reader->asks = false;
        CHECK(h.read(33) == Flow::next);
        CHECK(h.log.parts == Spans({{0, 16}, {16, 32}}));
        CHECK(sum(h.log.inside) == 0 && h.log.behind.size() == 2 && h.log.behind[0] >= 1);
    }
    {   // nobody writes: no turn is offered
        Harness h(0);
        h.reader->steps = 8;
        CHECK(h.read(33) == Flow::next);
        CHECK(sum(h.log.turns) == 0 && h.log.windows == 0);
    }
    {   // a window that fails inside the read ends it, and the engine
        Harness h(1);
        h.reader->steps = 60, h.reader->between = 64;
        h.log.fail_at = 1;
        CHECK(h.read(41) == Flow::error);
        CHECK(h.log.ended_early && h.log.turns.back() < 60);
    }
    {   // a stopped reply ends at its next turn, and the read goes on without one
        Harness h(1);
        h.reader->steps = 24, h.reader->between = 64;
        h.rt->in_lines.push_back("BSTOP 1");
        CHECK(h.read(41) == Flow::next);
        CHECK(!h.rt->bs[1].active && h.log.windows == 0 && !h.log.ended_early);
    }
    for (const std::string wait : {"BYIELD 0", "CACHE CLEAR"}) {   // ... also when a command that waits for the read's end came first
        Harness h(1);
        h.reader->steps = 24, h.reader->between = 64;
        h.rt->in_lines = {wait, "BSTOP 1"};
        CHECK(h.read(41) == Flow::next);
        CHECK(!h.rt->bs[1].active && h.log.windows == 0 && !h.log.ended_early);
        CHECK(h.rt->in_lines == std::deque<std::string>{wait});
    }
    for (const int writers : {1, 2})
        for (const bool says_so : {true, false}) {   // no room inside the read: the replies wait for the end of its part, then go on
            Harness h(writers);
            h.reader->steps = 12, h.reader->between = 64;
            h.log.short_inside = true, h.log.says_so = says_so;
            CHECK(h.read(64 + 64 + 2 + 1) == Flow::next);
            CHECK(h.log.parts == Spans({{0, 64}, {64, 130}}));
            CHECK(sum(h.log.inside) == 0 && h.log.behind.size() == 2 && h.log.behind[0] >= 1);
            CHECK(says_so ? h.log.refused == 0 : h.log.refused >= 2 && h.log.refused <= 2 * writers);
            for (int b = 1; b <= writers; ++b) CHECK(h.rt->bs[(size_t) b].active && !h.rt->bs[(size_t) b].swapped);
        }
    {   // ... and one that is stopped ends inside it
        Harness h(1);
        h.reader->steps = 12, h.reader->between = 64;
        h.log.short_inside = true;
        h.rt->in_lines = {"BSTOP 1"};
        CHECK(h.read(41) == Flow::next);
        CHECK(!h.rt->bs[1].active && h.log.windows == 0 && h.log.refused == 0);
    }
    for (const bool says_so : {true, false}) {   // ... also when it is another reply that has no room, and that one waits on
        Harness h(2);
        h.reader->steps = 24, h.reader->between = 64;
        h.log.short_inside = true, h.log.says_so = says_so, h.log.only = 1;
        h.rt->in_lines = {"BSTOP 2"};
        int ended = -1;
        h.log.on_step = [&](int, int i) { if (ended < 0 && !h.rt->bs[2].active) ended = i; };
        CHECK(h.read(41) == Flow::next);
        CHECK(ended > 0 && ended <= 12);
        CHECK(h.rt->bs[1].active && !h.rt->bs[1].swapped && sum(h.log.inside) == 0);
        CHECK(says_so == (h.log.refused == 0));   // nothing is asked of a card that says it has no room
    }
    {   // ... or one that was swapped out: it does not come back in the middle of another session's pass
        Harness h(2);
        h.reader->steps = 24, h.reader->between = 64;
        h.rt->bs[1].swapped = true;
        h.rt->in_lines = {"BSTOP 2"};
        int ended = -1;
        h.log.on_step = [&](int, int i) { if (ended < 0 && !h.rt->bs[2].active) ended = i; };
        CHECK(h.read(41) == Flow::next);
        CHECK(ended > 0 && ended <= 12 && h.log.brought_back == 0);
        CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped);
    }
    for (const bool stop : {true, false}) {   // a reply that runs short at the last turn of a part has its turn behind that part, a stop or not
        Harness h(2);
        h.reader->steps = 2, h.reader->between = 64, h.reader->last_idle = true;
        h.log.only = 1, h.log.says_so = stop;
        h.log.on_step = [&](int part, int i) {
            h.log.short_inside = part == 0 && i == 1;
            if (!h.log.short_inside) return;
            if (stop) h.rt->in_lines.push_back("BSTOP 2");
            else h.rt->bs[2].active = false;
        };
        CHECK(h.read(64 + 64 + 2 + 1) == Flow::next);
        CHECK(h.log.behind.size() == 2 && h.log.behind[0] >= 1);
        CHECK(h.rt->bs[1].active && !h.rt->bs[2].active);
    }
    for (const int writers : {1, 2})
        for (const bool says_so : {true, false}) {   // no room between two parts either: the replies wait for the read, asked once behind its part
            Harness h(writers);
            h.reader->steps = 12, h.reader->between = 64;
            h.log.short_inside = h.log.short_between = true, h.log.says_so = says_so;
            CHECK(h.read(64 + 64 + 2 + 1) == Flow::next);
            CHECK(h.log.parts == Spans({{0, 64}, {64, 130}}) && h.log.windows == 0);
            CHECK(h.log.refused_between == writers);
            for (int b = 1; b <= writers; ++b) CHECK(h.rt->bs[(size_t) b].active && !h.rt->bs[(size_t) b].swapped);
            CHECK(h.rt->next_batch_window() && h.log.windows == writers);   // the read is over, and gave its room back
        }
    {   // no room between two parts but what the card keeps for a next prompt: the replies take it there, and never inside a part
        Harness h(2);
        h.reader->steps = 12, h.reader->between = 64;
        h.log.short_inside = h.log.short_between = h.log.lends_last = true;
        CHECK(h.read(64 + 64 + 2 + 1) == Flow::next);
        CHECK(h.log.lent >= 2 && h.log.lent_inside == 0 && h.log.behind[0] >= 2 && sum(h.log.inside) == 0);
        CHECK(h.rt->bs[1].active && h.rt->bs[2].active && h.rt->preempted_total_ == 0);
    }
    for (const int room_from : {0, 1, 9}) {   // the only reply is swapped out: it is asked behind each part, and comes back once there is room
        Harness h(1);
        h.reader->steps = 4, h.reader->between = 64;
        h.rt->bs[1].swapped = h.log.keeps = true;
        h.log.on_step = [&](int part, int) { h.log.short_inside = h.log.short_between = part < room_from; };
        CHECK(h.read(3 * 64 + 2 + 1) == Flow::next);
        CHECK(h.log.parts.size() == 3 && h.log.brought_back == 0);
        CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped == (room_from == 9));
        for (int part = 0; part < 3; ++part) {
            CHECK((part == room_from) == (h.log.behind[(size_t) part] > 0 && h.log.inside[(size_t) part] == 0));
            CHECK((part > room_from) == (h.log.inside[(size_t) part] > 0));
        }
        CHECK(h.log.refused == h.log.refused_between && h.log.refused <= 2 * std::min(room_from, 3));   // (a question asks the pool twice)
    }
    {   // the first windows a read owes a slot admitted just before it: without room one question, not one a round
        Harness h(1);
        h.reader->steps = 2, h.reader->between = 64, h.reader->first_turn = 10;
        h.rt->bs[1].produced = 1;
        h.log.short_inside = h.log.short_between = h.log.says_so = true;
        CHECK(h.read(64 + 64 + 2 + 1) == Flow::next);
        CHECK(h.rt->bs[1].active && h.log.windows == 0 && h.log.refused_between == 2);
    }
    {   // a read that gave way and goes on keeps the states of the read it was: its rows count from where it first began
        Harness h(1);
        h.reader->steps = 1, h.reader->asks = false;
        h.rt->in_lines = {"BYIELD 0"};
        CHECK(h.read(49, 46) == Flow::next);
        CHECK(h.log.parts == Spans({{0, 16}}) && h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 16);
        h.rt->in_lines = {"BYIELD 0"};   // twice
        CHECK(h.read(49, 46) == Flow::next);
        CHECK(h.log.parts == Spans({{0, 16}, {16, 32}}) && h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 32);
        CHECK(h.read(49, 46) == Flow::next);
        CHECK(h.log.parts.size() >= 3 && h.log.parts[2].first == 32);
        for (const int64_t from : h.log.tail_from) CHECK(from == 0);
    }
    {   // a reply that lacks room while a read is paused goes on, and the read continues from its part
        Harness h(1);
        h.reader->steps = 1, h.reader->asks = false;
        h.rt->in_lines = {"BYIELD 0"};
        CHECK(h.read(49, 46) == Flow::next);
        CHECK(h.rt->bs[0].partial && h.rt->bs[0].ids.size() == 16);
        h.log.in_read = h.log.short_between = true;   // (a program took the memory)
        const int before = h.log.windows;
        CHECK(h.rt->next_batch_window());
        CHECK(h.rt->bs[1].active && h.log.windows == before);
        h.log.short_between = false;
        CHECK(h.rt->next_batch_window() && h.log.windows > before);
        CHECK(h.read(49, 46) == Flow::next);
        CHECK(h.log.parts.size() >= 2 && h.log.parts[1].first == 16);
    }
    for (const int refused : {-1, 0, 1}) {   // a chunk beside the windows: nobody, the reader or the writer is refused an allocation
        Harness h(1);
        h.reader->beside_rows = 1;
        if (refused == 0) h.reader->no_memory = true;
        if (refused == 1) h.writer->no_memory = true;
        Flow flow = Flow::error;
        CHECK(basalt::platform::with_host_memory([&] { flow = h.read(17); }) == (refused < 0));   // else the engine says so and stops (run_requests)
        CHECK(refused >= 0 || (flow == Flow::next && h.log.windows > 0));
        CHECK(h.log.beside == 0 && h.log.threw == (refused == 1));   // the chunk's thread has ended
        CHECK(basalt::model::beside_credit().load() == 0 && basalt::model::beside_need().load() == 0);   // ... and leaves nothing to the next
        CHECK(!basalt::model::beside_unpaced().load() && !basalt::model::batch_capture_held().load());
    }
    for (const bool stop : {false, true}) {   // no room beside such a chunk: the reply waits for its end, asked now and then; a stop needs no room
        Harness h(1);
        h.reader->beside_rows = 1;
        h.log.short_beside = true;
        std::atomic<int> ended{-1};
        h.log.on_beside = [&](int i) {   // (a look at the slot from the chunk's thread)
            if (ended < 0 && !std::atomic_ref<bool>(h.rt->bs[1].active).load()) ended = i;
            if (!stop || i != 8) return;   // (it was asked once, and is known to lack room)
            const std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BSTOP 1");
        };
        CHECK(h.read(17) == Flow::next);
        CHECK(h.log.refused >= 1 && h.log.refused <= 12);
        CHECK(h.rt->bs[1].active == !stop && (ended > 8) == stop);
    }

    {   // ... also while every reply is swapped out, and the chunk runs on unpaced
        Harness h(2);
        h.reader->beside_rows = 1;
        h.rt->bs[1].swapped = h.rt->bs[2].swapped = true;
        std::atomic<int> ended{-1};
        h.log.on_beside = [&](int i) {
            if (ended < 0 && !std::atomic_ref<bool>(h.rt->bs[2].active).load()) ended = i;
            if (i != 2) return;
            const std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BSTOP 2");
        };
        CHECK(h.read(17) == Flow::next);
        CHECK(ended > 2 && ended <= 12);
        CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped && !h.rt->bs[2].active);
    }

    {   // ... and one that is swapped out comes back beside such a chunk
        Harness h(1);
        h.reader->beside_rows = 1;
        h.rt->bs[1].swapped = h.log.keeps = true;
        CHECK(h.read(17) == Flow::next);
        CHECK(h.rt->bs[1].active && !h.rt->bs[1].swapped && h.log.windows > 0);
    }

    {   // a chunk whose layers take long: the reply goes on after twice a round's time, however much of the step's share is left
        Harness h(1);
        h.reader->beside_rows = 1;
        h.reader->slices = 24, h.reader->slice_ms = 25, h.reader->slice_cost = basalt::model::kStepTokens / 32;   // 600 ms, 3/4 of one share
        CHECK(h.read(17) == Flow::next);
        CHECK(h.log.windows_beside >= 6);
        CHECK(h.log.longest_beside < 200);   // (a round takes 2 ms here, so 20 ms, and a busy machine)
    }
    {   // the server ends while such a chunk runs: the chunk's own word on how far it came is what the request reports as read
        Harness h(1);
        h.reader->beside_rows = 1;
        h.log.on_beside = [&](int i) { if (i == 1) h.rt->stop_req = true; };
        CHECK(h.read(17) == Flow::next);
        CHECK(h.rt->pp_reached == 16);
    }
    {   // a short prompt that comes just after a round is read at once, not behind another one
        Harness h(1);
        h.reader->beside_rows = 1;
        h.reader->slices = 3, h.reader->slice_ms = 1, h.reader->slice_cost = basalt::model::kStepTokens / 32;
        CHECK(h.rt->next_batch_window());
        const auto round = h.rt->round_ended();
        CHECK(h.read(17) == Flow::next);
        const bool due = Clock::now() - round >= std::chrono::microseconds(basalt::model::kMaxWaitUs);   // (a machine so busy that a round was right)
        CHECK(h.log.windows_beside == 0 || due);
    }
    {   // ... and a stop that comes then waits neither for the next round's time nor for the step's share
        bool at_once = false;
        for (int tries = 0; tries < 3 && !at_once; ++tries) {   // (again when a busy machine held the threads up)
            Harness h(1);
            h.reader->beside_rows = 1;
            h.reader->slices = 60, h.reader->slice_ms = 5, h.reader->slice_cost = basalt::model::kStepTokens / 128;   // 300 ms or more, under half of one share
            CHECK(h.rt->next_batch_window());
            const auto round = h.rt->round_ended();
            std::atomic<bool> ended{false};
            h.log.on_beside = [&](int i) {
                if (i == 0) {
                    const std::lock_guard<std::mutex> lk(h.rt->in_mu);
                    h.rt->in_lines.push_back("BSTOP 1");
                }
                if (ended || std::atomic_ref<bool>(h.rt->bs[1].active).load()) return;
                ended = true;   // before another round was due
                at_once = Clock::now() - round < std::chrono::microseconds(basalt::model::kMaxWaitUs);
            };
            CHECK(h.read(17) == Flow::next);
            CHECK(ended && !h.rt->bs[1].active);
        }
        CHECK(at_once);
    }
    {   // a slice that costs more than a round's share is read all the same, some rounds later
        Harness h(1);
        h.reader->beside_rows = 1;
        h.reader->slices = 4, h.reader->slice_ms = 1, h.reader->slice_cost = 4 * basalt::model::kStepTokens;
        CHECK(h.read(17) == Flow::next);
        CHECK(h.log.windows_beside >= 12);
    }
    {   // a client that leaves: its reply ends beside the chunk, which waits for nobody from there on
        Harness h(1);
        h.reader->beside_rows = 1;
        h.reader->slices = 20, h.reader->slice_ms = 10, h.reader->slice_cost = 64 * basalt::model::kStepTokens;
        std::atomic<int> ended{-1};
        h.log.on_beside = [&](int i) {
            if (ended < 0 && !std::atomic_ref<bool>(h.rt->bs[1].active).load()) ended = i;
            if (i != 0) return;
            const std::lock_guard<std::mutex> lk(h.rt->in_mu);
            h.rt->in_lines.push_back("BSTOP 1");
        };
        CHECK(h.read(17) == Flow::next);
        CHECK(ended > 0 && !h.rt->bs[1].active && h.log.refused == 0);
    }
    {   // replies without room are asked again every 100 ms, and the chunk goes on without them meanwhile
        Harness h(1);
        h.reader->beside_rows = 1;
        h.reader->slices = 25, h.reader->slice_ms = 20, h.reader->slice_cost = 64 * basalt::model::kStepTokens;   // (500 ms; paced, it would take over 1,500 rounds)
        h.log.short_beside = true;
        const auto t0 = Clock::now();
        CHECK(h.read(17) == Flow::next);
        CHECK(Clock::now() - t0 < std::chrono::seconds(5));
        CHECK(h.log.refused >= 2 && h.log.refused <= 24 && h.log.windows_beside == 0);   // (a question asks the pool up to twice)
        CHECK(h.rt->bs[1].active);
    }
    {   // ... and once they have it, the chunk gives way to them again
        Harness h(1);
        h.reader->beside_rows = 1;
        h.reader->slices = 30, h.reader->slice_ms = 20;
        h.log.short_beside = true;
        h.log.on_beside = [&](int i) { if (i == 10) h.log.short_beside = false; };
        CHECK(h.read(17) == Flow::next);
        CHECK(h.log.refused >= 1 && h.log.windows_beside >= 4 && h.rt->bs[1].active);
    }

    if (g_fail) {
        std::printf("%d failures\n", g_fail);
        return 1;
    }
    std::printf("prompt_turn_test: ok\n");
    return 0;
}
