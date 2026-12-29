// tests/program/slot_meets_test.cpp - Runtime::slot_meets and SlotMeet::turn (CPU only):
// a text prompt that keeps the latest kTurnEnd checkpoint below what a slot holds marks :turn;
// media prompts, full matches, root-only matches and checkpoints past the match do not.  A stride counts only
// where no other slot can take it.
// Runtime::mark_tight and match_line: a slot whose covered start no empty slot can copy without the experts giving
// room is named in the PMATCH reply's `tight=` word. Runtime::idle_yields: when an idle conversation leaves VRAM.
// Runtime::experts_lack_ram: when it leaves even though no tier keeps it.
#include "prompt_parts.hpp"
#include "state.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    uint64_t want = 0;   // what a slot backing a copy would be short of
    uint64_t kv_room_wanted(int64_t) override { return want; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    bool copies = false;
    bool checkpoint_copies(int, int64_t) const override { return copies; }
    Flow enc_command(const std::string&) override { return Flow::next; }
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

ConvCheckpoint make_cp(ConvCheckpoint::Source src, std::vector<int32_t> ids) {
    ConvCheckpoint c;
    c.source = src;
    c.ids = std::move(ids);
    return c;
}

void test_slot_meets_turn() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(3);

    // Slot 0: holds 6 tokens, root=2, latest turn=4
    rt.bs[0].cached = true;
    rt.bs[0].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[0].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
        make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}),
    };

    // Slot 1: holds 6 tokens, root=2, turn=4, plus a periodic checkpoint at 5 past match
    rt.bs[1].cached = true;
    rt.bs[1].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[1].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
        make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}),
        make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3, 4, 5}),
    };

    // Slot 2: holds 6 tokens, root=2 only (no turn checkpoint)
    rt.bs[2].cached = true;
    rt.bs[2].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[2].checks = {
        make_cp(ConvCheckpoint::kRoot, {1, 2}),
    };

    // 1. Text prompt continuing from turn checkpoint (4 < 6): only slot 0 gets turn=true
    auto m = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/false);
    CHECK(m.size() == 3);
    CHECK(m[0].match == 4 && m[0].held == 6 && m[0].turn);
    CHECK(m[1].match == 4 && m[1].held == 6 && !m[1].turn);
    CHECK(m[2].match == 2 && m[2].held == 6 && !m[2].turn);

    // 2. Media prompt with the same prefix: turn must stay false
    auto mm = rt.slot_meets({1, 2, 3, 4, 9}, /*media=*/true);
    CHECK(mm[0].match == 4 && mm[0].held == 6 && !mm[0].turn);

    // 3. Root-only match (2 < 4): turn must stay false
    auto mr = rt.slot_meets({1, 2, 9}, /*media=*/false);
    CHECK(mr[0].match == 2 && mr[0].held == 6 && !mr[0].turn);

    // 4. Full match (match == held == 6): turn is false (already a full cover)
    auto mf = rt.slot_meets({1, 2, 3, 4, 5, 6, 9}, /*media=*/false);
    CHECK(mf[0].match == 6 && mf[0].held == 6 && !mf[0].turn);

    // 5. The same document with another question (parts at the tail checkpoint, inside a message): the slot is named only where its
    // start cannot be copied into another one; a turn end and a root name it either way
    CHECK(rt.slot_meets({1, 2, 3, 4, 5, 9}, false)[1].match == 5);
    rt.copies = true;
    CHECK(rt.slot_meets({1, 2, 3, 4, 5, 9}, false)[1].match == 4);
    CHECK(rt.slot_meets({1, 2, 9}, false)[1].match == 2);
    rt.bs[1].checks.erase(rt.bs[1].checks.begin() + 1);
    CHECK(rt.slot_meets({1, 2, 3, 4, 5, 9}, false)[1].match == 2);
}

void test_tight() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(3);
    rt.bs[0].cached = true;   // slot 0 holds a conversation; slots 1 and 2 are empty
    rt.bs[0].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[0].checks = {make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4})};
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 9};

    // 1. a copy of the shared start fits an empty slot: nothing is tight, and the reply is the one of before
    auto m = rt.slot_meets(prompt, false);
    rt.mark_tight(m);
    CHECK(!m[0].tight && !m[1].tight && !m[2].tight);
    CHECK(Runtime::match_line(7, m) == "PMATCH 7 4:6:turn 0:0 0:0");

    // 2. every empty slot would take the experts' room for it: the slot that holds the start is tight
    rt.sess.want = 1 << 20;
    m = rt.slot_meets(prompt, false);
    rt.mark_tight(m);
    CHECK(m[0].tight && !m[1].tight && !m[2].tight);
    CHECK(Runtime::match_line(7, m) == "PMATCH 7 4:6:turn 0:0 0:0 tight=0");

    // 3. no empty slot: a copy would take the place of a conversation, not new cells
    rt.bs[1].cached = true;
    rt.bs[1].ids = {7, 7};
    rt.bs[2].cached = true;
    rt.bs[2].ids = {8, 8};
    m = rt.slot_meets(prompt, false);
    rt.mark_tight(m);
    CHECK(!m[0].tight);

    // 4. a running slot is no place for a copy either
    rt.bs[1].cached = false;
    rt.bs[1].ids.clear();
    rt.bs[1].active = true;
    m = rt.slot_meets(prompt, false);
    rt.mark_tight(m);
    CHECK(!m[0].tight);

    // 5. two slots hold the start and one is empty: both are named
    rt.bs[1].active = false;
    rt.bs[2].ids = {1, 2, 3, 4, 5, 6};
    rt.bs[2].checks = {make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4})};
    m = rt.slot_meets(prompt, false);
    rt.mark_tight(m);
    CHECK(m[0].tight && !m[1].tight && m[2].tight);
    CHECK(Runtime::match_line(7, m) == "PMATCH 7 4:6:turn 0:0 4:6:turn tight=0,2");
}

void test_idle_yields() {
    const uint64_t GiB = 1ull << 30;
    // past its grace an idle conversation leaves for the experts, as before
    CHECK(Runtime::idle_yields(Runtime::kParkAfterBusy, 0, 0, false));
    CHECK(Runtime::idle_yields(Runtime::kParkAfterBusy + 1, 8 * GiB, 4 * GiB, true));
    // inside it, it stays while the experts the grow moves off the card take no more than half of the RAM above the floor
    CHECK(!Runtime::idle_yields(1.0, 1 * GiB, 4 * GiB, true));
    CHECK(!Runtime::idle_yields(1.0, 2 * GiB, 4 * GiB, true));
    // and leaves at once when they would take more: RAM would end at the guard's floor, or under it
    CHECK(Runtime::idle_yields(1.0, 2 * GiB + 1, 4 * GiB, true));
    CHECK(Runtime::idle_yields(1.0, 4 * GiB, 4 * GiB, true));   // fits, with nothing left for a read or a tier
    CHECK(Runtime::idle_yields(1.0, 8 * GiB, 4 * GiB, true));
    CHECK(Runtime::idle_yields(0.0, 1, 0, true));
    // no reading of RAM, or no room wanted: the grace holds
    CHECK(!Runtime::idle_yields(1.0, 8 * GiB, 0, false));
    CHECK(!Runtime::idle_yields(1.0, 0, 0, true));
}

void test_experts_lack_ram() {
    const uint64_t GiB = 1ull << 30;
    // the experts a grow moves off the card may take half of the RAM free above the guard's floor, and no more
    CHECK(!Runtime::experts_lack_ram(2 * GiB, 4 * GiB, true));
    CHECK(Runtime::experts_lack_ram(2 * GiB + 1, 4 * GiB, true));
    CHECK(Runtime::experts_lack_ram(1, 0, true));
    CHECK(!Runtime::experts_lack_ram(0, 0, true));          // no room wanted
    CHECK(!Runtime::experts_lack_ram(8 * GiB, 0, false));   // no reading of RAM: nothing is dropped on a guess
    // the grace ends on the same test
    CHECK(Runtime::idle_yields(1.0, 3 * GiB, 4 * GiB, true) && Runtime::experts_lack_ram(3 * GiB, 4 * GiB, true));
    CHECK(!Runtime::idle_yields(1.0, 2 * GiB, 4 * GiB, true) && !Runtime::experts_lack_ram(2 * GiB, 4 * GiB, true));
}

// Another version of a long message parts from the held one past a stride.  Where another slot can take the start, the
// slot covers none of it, so the pick leaves the held version in place; else the slot itself goes on from the stride.
void test_slot_meets_stride() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto hold = [](auto& sl) {
        sl.cached = true;
        sl.ids = {1, 2, 3, 4, 5, 6, 7};
        sl.checks = {make_cp(ConvCheckpoint::kRoot, {1, 2}), make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3, 4}),
                     make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4, 5, 6})};
    };
    const std::vector<int32_t> other{1, 2, 3, 4, 8, 9}, first{1, 2, 3, 4, 5, 6, 7, 8};
    rt.bs.resize(2);
    rt.copies = true;
    hold(rt.bs[0]);
    auto m = rt.slot_meets(other, /*media=*/false);
    CHECK(m[0].match == 2 && m[0].held == 7 && !m[0].turn);   // the shared system prompt only
    CHECK(m[1].match == 0 && m[1].held == 0);
    m = rt.slot_meets(first, /*media=*/false);
    CHECK(m[0].match == 7);   // back to the first version: its own slot, whole

    TestRuntime one(opts, model_file, err_s, nv, pv);
    one.bs.resize(1);
    hold(one.bs[0]);
    m = one.slot_meets(other, /*media=*/false);
    CHECK(m[0].match == 4 && !m[0].turn);
}

// The strides are what the pool gives up, a park sets aside and a yield moves, and nothing goes while a write reads the chains.
void test_stride_room() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 2;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto state = [](ConvCheckpoint c) {
        c.state_a.resize(100);
        return c;
    };
    rt.bs.resize(1);
    rt.check_pool = 2;
    rt.check_bytes = 100;
    rt.checks = {state(make_cp(ConvCheckpoint::kRoot, {1})), state(make_cp(ConvCheckpoint::kPeriodic, {1, 2})),
                 state(make_cp(ConvCheckpoint::kPeriodic, {1, 2, 3})), state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3, 4}))};
    std::vector<ConvCheckpoint> chain = rt.checks;
    rt.checks_read = true;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 4);
    rt.checks_read = false;
    rt.trim_check_pool(/*strides_only=*/true);
    CHECK(rt.checks.size() == 2 && rt.checks[0].ids.size() == 1 && rt.checks[1].ids.size() == 4);
    rt.check_pool = 1;
    rt.trim_check_pool(/*strides_only=*/true);
    CHECK(rt.checks.size() == 2);   // a copy costs no root or turn end

    using basalt::program::serve::share_chain;
    using basalt::program::serve::StridesAside;
    const auto lens = [](const std::vector<ConvCheckpoint>& v) {
        std::vector<size_t> n;
        for (const ConvCheckpoint& c : v) n.push_back(c.ids.size());
        return n;
    };
    using L = std::vector<size_t>;
    const uint8_t* stride = chain[1].state_a.data();
    {
        StridesAside<ConvCheckpoint> aside(chain);
        CHECK(lens(chain) == L({1, 4}) && aside.bytes() >= 200);
    }
    CHECK(lens(chain) == L({1, 2, 3, 4}));   // a park without room for them costs the chain nothing
    std::vector<ConvCheckpoint> slot = share_chain(chain, Runtime::copy_check);
    CHECK(lens(slot) == L({1, 2, 3, 4}) && lens(chain) == L({1, 4}));
    CHECK(slot[1].state_a.data() == stride);   // moved: a read that gives way holds no stride twice
}

}  // namespace

/// A trim while write_beside reads the checkpoints where they lie waits until the write is over.
void test_trim_waits_for_read() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 2;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const auto state = [](ConvCheckpoint c) {
        c.state_a.resize(100);
        return c;
    };
    rt.bs.resize(1);
    rt.check_pool = 2;
    rt.check_bytes = 100;
    rt.checks = {state(make_cp(ConvCheckpoint::kRoot, {1})), state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2})),
                 state(make_cp(ConvCheckpoint::kTurnEnd, {1, 2, 3}))};
    for (size_t i = 0; i < rt.checks.size(); ++i) rt.checks[i].used = i + 1;
    const ConvCheckpoint* first = rt.checks.data();
    rt.checks_read = true;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 3 && rt.checks.data() == first);
    rt.checks_read = false;
    rt.trim_check_pool();
    CHECK(rt.checks.size() == 2);
}

/// The turn ends a slot holds past its two latest (conv_cache::slot_checkpoints) take only what the pool has free: a chat
/// that goes on turn after turn costs its neighbours no turn end and no tail.
void test_older_turns_leave_first() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 6;
    opts.batch = 4;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    const auto cp = [](ConvCheckpoint::Source source, int n, uint64_t used, int64_t read = 0) {
        ConvCheckpoint c = make_cp(source, std::vector<int32_t>((size_t) n, 1));
        c.state_a.resize(100);
        c.used = used;
        c.read_rows = read;
        return c;
    };
    using C = ConvCheckpoint;
    for (const bool tails : {false, true}) {
        TestRuntime rt(opts, model_file, err_s, nv, pv);
        rt.bs.resize(4);
        rt.check_bytes = 100;
        rt.check_pool = tails ? 19 : 13;   // the neighbours, and four of the busy chat's
        rt.check_clock = 100;
        for (int b = 1; b < 4; ++b) {   // three idle chats, used before every turn of the busy one
            rt.bs[(size_t) b].checks = {cp(C::kRoot, 10, (uint64_t) b), cp(C::kTurnEnd, 200, 10 + (uint64_t) b),
                                        cp(C::kTurnEnd, 300, 20 + (uint64_t) b)};
            if (!tails) continue;
            rt.bs[(size_t) b].checks.push_back(cp(C::kPeriodic, 100, 5, 90));
            rt.bs[(size_t) b].checks.push_back(cp(C::kPeriodic, 150, 5, 140));
        }
        std::vector<ConvCheckpoint>& busy = rt.bs[0].checks;
        busy = {cp(C::kRoot, 10, 4)};
        for (int t = 1; t <= 8; ++t) {   // as slot_turn_checkpoint does
            while (busy.size() >= basalt::program::conv_cache::slot_checkpoints(opts.prompt_cache))
                busy.erase(busy.begin() + (std::ptrdiff_t) slot_checkpoint_victim(busy));
            busy.push_back(cp(C::kTurnEnd, 10 + 100 * t, ++rt.check_clock));
            rt.trim_check_pool();
        }
        for (int b = 1; b < 4; ++b) CHECK(rt.bs[(size_t) b].checks.size() == (tails ? 5u : 3u));
        CHECK(busy.size() == 4 && busy[0].ids.size() == 10 && busy[1].ids.size() == 610 && busy[3].ids.size() == 810);
        // a request at work in a slot holds that slot's chain in `checks`, the solo session's stands aside
        Runtime::SoloBook book{};
        book.checks = {cp(C::kRoot, 10, 1), cp(C::kTurnEnd, 100, 2), cp(C::kTurnEnd, 200, 3), cp(C::kTurnEnd, 300, 3)};
        rt.checks = std::move(busy);
        busy.clear();
        rt.solo_out = &book;
        rt.check_pool += 3;
        rt.trim_check_pool();
        CHECK(book.checks.size() == 4 && rt.checks.size() == 3 && rt.bs[1].checks.size() == (tails ? 5u : 3u));
        rt.solo_out = nullptr;
    }
    // what leaves with a conversation is what a slot always kept
    std::vector<ConvCheckpoint> chain{cp(C::kRoot, 10, 1), cp(C::kTurnEnd, 100, 2), cp(C::kPeriodic, 150, 2), cp(C::kTurnEnd, 200, 3),
                                      cp(C::kTurnEnd, 300, 4), cp(C::kTurnEnd, 400, 5), cp(C::kTurnEnd, 500, 6)};
    chain[1].anchor = true;
    for (size_t i = 4; i < chain.size(); ++i) chain[i].imgs = {{250, 7}, {350, 8}};
    chain[4].imgs.resize(1);
    const auto lens = [](const std::vector<ConvCheckpoint>& v) {
        std::vector<size_t> n;
        for (const ConvCheckpoint& c : v) n.push_back(c.ids.size());
        return n;
    };
    using L = std::vector<size_t>;
    chain.push_back(cp(C::kTurnEnd, 600, 7));
    chain.back().imgs = {{250, 7}, {350, 8}};
    {
        TurnsAside<ConvCheckpoint> aside(chain);
        CHECK(lens(chain) == L({10, 100, 150, 400, 500, 600}));   // the anchor, the tail and the end of the last picture stay
    }
    CHECK(lens(chain) == L({10, 100, 150, 200, 300, 400, 500, 600}));
    drop_spare_turns(chain);
    CHECK(lens(chain) == L({10, 100, 150, 400, 500, 600}));
}

/// Four chats with a long document each, its three points (qwen4exp's tail_points) beside the root and two turn ends: a pool that
/// gets short gives up the farthest point of each document, then the middle ones, and no turn end.
void test_document_points_in_a_short_pool() {
    basalt::program::CommonOptions opts{};
    opts.prompt_cache = 6;
    opts.prompt_cache_tail = 3;
    opts.batch = 4;
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(4);
    rt.check_bytes = 100;
    const std::vector<int> doc{27808, 33952, 35744};
    for (size_t b = 0; b < 4; ++b) {
        for (const int n : {40, doc[0], doc[1], doc[2], 36000, 36100}) {
            const bool tail = std::find(doc.begin(), doc.end(), n) != doc.end();
            ConvCheckpoint c = make_cp(n == 40 ? ConvCheckpoint::kRoot : tail ? ConvCheckpoint::kPeriodic : ConvCheckpoint::kTurnEnd,
                                       std::vector<int32_t>((size_t) n, 1));
            c.state_a.resize(100);
            c.used = ++rt.check_clock;
            c.read_rows = tail ? n - 40 : 0;
            rt.bs[b].checks.push_back(std::move(c));
        }
    }
    const auto held = [&](size_t n) {   // every chat holds the root, both turn ends and its n nearest points
        for (const auto& sl : rt.bs) {
            if (sl.checks.size() != 3 + n || sl.checks.back().ids.size() != 36100) return false;
            for (size_t k = 0; k < n; ++k)
                if ((int) sl.checks[1 + k].ids.size() != doc[doc.size() - n + k]) return false;
        }
        return true;
    };
    for (const auto& [room, points] : {std::pair<size_t, size_t>{24, 3}, {20, 2}, {16, 1}, {12, 0}}) {
        rt.check_pool = room;
        rt.trim_check_pool();
        CHECK(held(points));
    }
}

void test_slot_meets_media_prefix() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    const std::string vocab_json =
        "{\"a\":1,\"b\":2,\"ab\":3,\"<end>\":4,\"\\n\":5,\"c\":6,\"<sys>\":10,\"hi\":11,\"<img_pad>\":12,\"<vid_pad>\":13}";
    const std::string types = "[1,1,1,1,1,1,1,1,1,1,1,1,3,3]";
    std::string err;
    if (!rt.text_tokenizer.load(vocab_json, "", types, err)) { std::printf("FAIL tokenizer: %s\n", err.c_str()); ++g_fail; }

    rt.bs.resize(3);
    // Slot 0: held text prefix (growth: "a","b" vs canonical "ab") with a turn checkpoint
    rt.bs[0].cached = true;
    rt.bs[0].ids = {10, 11, 1, 2};
    rt.bs[0].checks = {
        make_cp(ConvCheckpoint::kRoot, {10}),
        make_cp(ConvCheckpoint::kTurnEnd, {10, 11}),
    };
    // Slot 1: held text prefix (shrink: "ab" vs canonical "a","b")
    rt.bs[1].cached = true;
    rt.bs[1].ids = {10, 11, 3};
    // Slot 2: holds images (not a text prefix)
    rt.bs[2].cached = true;
    rt.bs[2].ids = {10, 11, 1, 2};
    rt.bs[2].imgs = {{2, 77}};

    // 1. No recognizable pad configured: stay conservative.
    {
        auto m = rt.slot_meets({10, 11, 3, 12, 5, 6}, /*media=*/true);
        CHECK(m[0].match == 2 && m[0].held == 4 && !m[0].turn);
        CHECK(m[2].match == 0 && m[2].held == 4 && !m[2].turn);
    }

    opts.image_pad_id = 12;
    opts.video_pad_id = 13;

    // 2. Growth before image pad: text slot matches with no turn flag; image-holding slot stays conservative.
    {
        auto m = rt.slot_meets({10, 11, 3, 12, 5, 6}, /*media=*/true);
        CHECK(m[0].match == 4 && m[0].held == 4 && !m[0].turn);
        CHECK(m[1].match == 3 && m[1].held == 3 && !m[1].turn);
        CHECK(m[2].match == 0 && m[2].held == 4 && !m[2].turn);
    }

    // 3. Shrink before video pad: slot 1 matches with no turn flag.
    {
        auto m = rt.slot_meets({10, 11, 1, 2, 13, 5, 6}, /*media=*/true);
        CHECK(m[1].match == 3 && m[1].held == 3 && !m[1].turn);
    }

    // 4. Media pad present earlier than meet.resume: rejected.
    {
        auto m = rt.slot_meets({10, 11, 12, 4, 5, 6}, /*media=*/true);
        CHECK(m[0].match == 2 && m[0].held == 4 && !m[0].turn);
    }

    // 5. Media flag set, but prompt contains no recognizable pad token: stay conservative.
    {
        auto m = rt.slot_meets({10, 11, 3, 4, 5, 6}, /*media=*/true);
        CHECK(m[0].match == 2 && m[0].held == 4 && !m[0].turn);
    }

    // 6. Exact prefix on a media prompt stays unchanged.
    {
        auto m = rt.slot_meets({10, 11, 3, 12, 5, 6}, /*media=*/true);
        CHECK(m[1].match == 3);
        auto me = rt.slot_meets({10, 11, 1, 2, 12, 5, 6}, /*media=*/true);
        CHECK(me[0].match == 4 && me[0].held == 4 && !me[0].turn);
    }

    // 7. Held text introducing a configured pad token is rejected.
    {
        opts.image_pad_id = 1;   // ordinary token "a" in slot 0's held={10, 11, 1, 2}
        opts.video_pad_id = 13;
        auto m = rt.slot_meets({10, 11, 3, 13, 5, 6}, /*media=*/true);
        CHECK(m[0].match == 2 && m[0].held == 4 && !m[0].turn);
    }
}

int main() {
    test_slot_meets_turn();
    test_tight();
    test_idle_yields();
    test_experts_lack_ram();
    test_slot_meets_stride();
    test_stride_room();
    test_trim_waits_for_read();
    test_older_turns_leave_first();
    test_document_points_in_a_short_pool();
    test_slot_meets_media_prefix();
    if (g_fail) return 1;
    std::printf("slot_meets_test: ok\n");
    return 0;
}
