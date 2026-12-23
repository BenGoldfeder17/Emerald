// tests/program/prompt_turn_test.cpp - a prompt read beside a running slot by a session whose pass takes long and lets the slot's
// windows run inside it (PrefillRequest::others_turn): when they run, how the read is cut, and how it ends when one fails or
// has no room. Also a chunk read on a thread of its own beside the windows, when the host refuses either side memory.
// CPU only: a session that takes its time and records what runs.
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"

#include "basalt/platform/refused.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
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
    int refused = 0;
    std::atomic<int> beside{0};       // chunks on a thread of their own that are under way
    int threw = 0;                    // ... or had begun when a window of the writer was refused memory
};

struct FakeSession final : basalt::model::ModelSession {
    Log& log;
    bool writer;
    int steps = 0;                    // the pieces of 30 ms of a call
    int between = 0;                  // the parts beside running slots (0: the grid's, with a turn between two)
    bool asks = true;                 // it lets the windows in
    FakeSession(Log& l, bool w) : log(l), writer(w) {}

    int prefill_window_rows() const override { return 16; }
    int beside_rows = 1 << 30;        // from here on a chunk runs beside the windows
    bool no_memory = false;           // the host refuses this session an allocation in such a chunk, or in a window beside it
    int prefill_beside_rows() const override { return beside_rows; }
    int prefill_between_rows() const override { return between; }
    int prefill_rest_rows() const override { return 2; }
    int64_t prefill_first_turn_rows() const override { return 1000; }
    size_t running_bytes() const override { return 16; }
    uint64_t kv_room_wanted(int64_t) override { return writer && log.reading && log.short_inside && log.says_so ? 1 : 0; }
    basalt::model::Result kv_back(int64_t) override {
        if (!writer || !log.reading || !log.short_inside) return {};
        ++log.refused;
        return {basalt::model::Status::Refused, "a test's card is full"};
    }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>&, int64_t) override { return {}; }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        if (r.beside) {
            ++log.beside;
            for (int i = 0; i < 20; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                basalt::model::beside_credit().store(0);   // it has spent its share: a window is due
            }
            --log.beside;
            if (no_memory) throw std::bad_alloc();
            return {};
        }
        log.parts.push_back({r.pos, r.pos + r.n_tokens});
        log.tail_from.push_back(r.tail_from);
        log.turns.push_back(0), log.inside.push_back(0), log.behind.push_back(0);
        log.reading = true;
        for (int i = 0; i < steps; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            if (!asks || !r.others_turn) continue;
            ++log.turns.back();
            if (r.others_turn(false) == basalt::model::OthersTurn::Failed) {
                log.ended_early = true;
                break;
            }
        }
        log.reading = false;
        return {};
    }
    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState&) override {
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
        return req.execute();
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
    for (const int refused : {-1, 0, 1}) {   // a chunk beside the windows: nobody, the reader or the writer is refused an allocation
        Harness h(1);
        h.reader->beside_rows = 1;
        if (refused == 0) h.reader->no_memory = true;
        if (refused == 1) h.writer->no_memory = true;
        Flow flow = Flow::error;
        CHECK(basalt::platform::with_host_memory([&] { flow = h.read(17); }) == (refused < 0));   // else the engine says so and stops (run_requests)
        CHECK(refused >= 0 || (flow == Flow::next && h.log.windows > 0));
        CHECK(h.log.beside == 0 && h.log.threw == (refused == 1));   // the chunk's thread has ended
    }

    if (g_fail) {
        std::printf("%d failures\n", g_fail);
        return 1;
    }
    std::printf("prompt_turn_test: ok\n");
    return 0;
}
