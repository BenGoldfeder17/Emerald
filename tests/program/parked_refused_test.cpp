// tests/program/parked_refused_test.cpp - a parked conversation comes back while the KV pool has no room for it (CPU only,
// over a session whose pool refuses past a limit): the request continues from what fits, a copy that could not be mounted
// stays parked, a damaged one goes, and a preempted request that is stopped leaves its conversation in the RAM tier, or
// in the disk tier under it. No model and no GPU memory, but the copy of a running state waits for the device's stream:
// without a card the test is skipped.
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr int32_t kEos = 2;
constexpr size_t kCellBytes = 8;

struct PoolSession final : basalt::model::ModelSession {
    int64_t room = 1 << 20;        // the positions the pool backs for this session
    bool state_backs = false;      // running_state asks the pool too, as mistral5's and nemotronh's do
    std::vector<int64_t> asked;    // the positions of every restore_cells
    int64_t first_read = -1;       // the position the last request's read began at

    basalt::model::Result back(int64_t positions) const {
        if (positions <= room) return {};
        return {basalt::model::Status::Refused, "the caches cannot grow to " + std::to_string(positions) + " positions"};
    }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState&) override {
        return !save && state_backs ? back(pos) : basalt::model::Result{};
    }
    size_t cells_bytes(int64_t positions) const override { return (size_t) positions * kCellBytes; }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        kv.resize(1);
        kv[0].page_size = 1;
        kv[0].cells = positions;
        kv[0].k.resize((size_t) positions * kCellBytes);
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        asked.push_back(positions);
        if (kv.size() != 1 || kv[0].cells < positions || kv[0].k.size() < (size_t) positions * kCellBytes)
            return {basalt::model::Status::Error, "a parked conversation has other cells"};
        return back(positions);
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result set_history(const int32_t*, int64_t) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        if (first_read < 0) first_read = r.pos;
        return {};
    }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (first_read < 0) first_read = r.pos;
        if (r.next_token) *r.next_token = kEos;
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
    PoolSession* sess = nullptr;
    std::unique_ptr<SessionRuntime> rt;

    explicit Harness(int slots = 1) {
        opts.max_context = 4096;
        opts.prompt_cache = 4;
        opts.eos_ids = {kEos};
        started.model = std::make_unique<FakeModel>();
        auto s = std::make_unique<PoolSession>();
        sess = s.get();
        started.sessions.push_back(std::move(s));
        for (int i = 1; i < slots; ++i) started.sessions.push_back(std::make_unique<PoolSession>());
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->policy.emplace(1, 0.03, false, false);
        rt->conversations = basalt::core::ConversationCache(64 << 20, 4);
    }

    Flow run(const std::vector<int32_t>& ids) {
        sess->first_read = -1;
        rt->admit_slot = rt->solo_slot = -1;   // (as dispatch sets them for a request of its own)
        rt->line = "GEN 1 ";
        for (size_t i = 0; i < ids.size(); ++i) rt->line += (i > 0 ? "," : "") + std::to_string(ids[i]);
        SessionRequest req(*rt);
        return req.execute();
    }
    /// The live tokens of the conversations in the RAM tier.
    std::vector<size_t> parked() const {
        std::vector<size_t> out;
        rt->conversations->each_live_ids(0, [&](const std::vector<int32_t>& ids) { out.push_back(ids.size()); });
        return out;
    }
};

std::vector<int32_t> tokens(int n) {
    std::vector<int32_t> ids;
    for (int i = 0; i < n; ++i) ids.push_back(12 + i % 40);
    return ids;
}

// another conversation of `n` tokens, which shares no first token with tokens()
std::vector<int32_t> others(int n) {
    std::vector<int32_t> ids;
    for (int i = 0; i < n; ++i) ids.push_back(4 + i % 7);
    return ids;
}

std::vector<int32_t> then(std::vector<int32_t> ids, std::initializer_list<int32_t> more) {
    ids.insert(ids.end(), more);
    return ids;
}

// a parked conversation of `n` tokens with a turn's checkpoint at each of `turns`
basalt::core::SavedConversation image_of(int n, std::initializer_list<int> turns) {
    basalt::core::SavedConversation image;
    image.live.ids = tokens(n);
    for (const int t : turns) {
        ConvCheckpoint c;
        c.ids = tokens(t);
        image.checkpoints.push_back(std::move(c));
    }
    basalt::core::ConversationKv k;
    k.page_size = 1;
    k.cells = n;
    k.k.resize((size_t) n * kCellBytes);
    image.kv.push_back(std::move(k));
    return image;
}

// The pool takes none of it: the prompt is read, the copy stays, and a later turn continues it.
void whole_refused(bool state_backs, bool from_slot) {
    Harness h;
    h.sess->state_backs = state_backs;
    if (from_slot) h.rt->bs.resize(1);   // (the tier keeps as many idle slots as the server has)
    if (from_slot) (void) h.rt->conversations->put_slot(image_of(300, {200}), 4);
    else CHECK(h.rt->conversations->put(image_of(300, {200})));
    h.sess->room = 100;
    const std::vector<int32_t> next = then(tokens(300), {5, 6, 7});
    CHECK(h.run(next) == Flow::next);
    CHECK(h.sess->first_read == 0);
    CHECK(h.parked() == std::vector<size_t>{300});
    CHECK(h.rt->conversations->slot_size() == (from_slot ? 1u : 0u));
    h.sess->room = 1 << 20;
    h.rt->live_ok = false;   // (the session went on to something else)
    h.rt->live.clear();
    h.rt->checks.clear();
    CHECK(h.run(next) == Flow::next);
    CHECK(h.sess->first_read == 300);
}

// A copy this build cannot mount is dropped, room or not.
void damaged() {
    Harness h;
    auto image = image_of(300, {});
    image.live.state_a.resize(16);   // a running state of another layout
    CHECK(h.rt->conversations->put(std::move(image)));
    CHECK(h.run(then(tokens(300), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 0 && h.parked().empty() && h.sess->asked.empty());
    image = image_of(300, {});
    image.kv[0].cells = 10;
    CHECK(h.rt->conversations->put(std::move(image)));
    h.rt->live_ok = false;
    CHECK(h.run(then(tokens(300), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 0 && h.parked().empty() && h.sess->asked.size() == 1);
}

// The prompt leaves the conversation at its last turn (the reply's reasoning is gone from the history): the cells up to
// there fit where the whole conversation does not.
void last_turn(bool state_backs) {
    Harness h;
    h.sess->state_backs = state_backs;
    CHECK(h.rt->conversations->put(image_of(300, {40, 100})));
    h.sess->room = 150;
    CHECK(h.run(then(tokens(100), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 100);
    CHECK(h.parked().empty());                  // it goes on in the session
    CHECK(h.rt->live.size() >= 103 && h.rt->live.size() < 110);
    CHECK(!h.sess->asked.empty() && h.sess->asked.back() == 100);
}

// The prompt leaves it at an earlier turn: it continues from there, and the other branch stays parked, whole.
void earlier_turn(bool state_backs) {
    Harness h;
    h.sess->state_backs = state_backs;
    CHECK(h.rt->conversations->put(image_of(300, {40, 100, 250})));
    h.sess->room = 150;
    CHECK(h.run(then(tokens(100), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 100);
    CHECK(h.parked() == std::vector<size_t>{300});
    h.sess->room = 1 << 20;
    CHECK(h.run(then(tokens(300), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 300);
}

// With room the whole conversation comes back, once.
void with_room() {
    Harness h;
    CHECK(h.rt->conversations->put(image_of(300, {40, 100})));
    CHECK(h.run(then(tokens(100), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 100 && h.parked().empty());
    CHECK(h.sess->asked == std::vector<int64_t>{300});
}

// A preempted slot's request is stopped before the pool has room for it again: its conversation goes to the RAM tier.
void preempted_and_stopped() {
    Harness h;
    h.rt->bs.resize(1);
    auto& sl = h.rt->bs[0];
    sl.active = true;
    sl.ids = tokens(300);
    sl.p = 300;
    CHECK(h.rt->swap_out(0));
    CHECK(sl.swapped);
    h.rt->end_slot(0, "cancel");
    CHECK(!sl.active && !sl.cached && !sl.swapped && sl.swap.empty());
    CHECK(h.parked() == std::vector<size_t>{300});
    CHECK(h.run(then(tokens(300), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 300);
}

// Slot 0 runs a request on `ids`, is preempted and then stopped.
void stop_preempted(Harness& h, const std::vector<int32_t>& ids) {
    h.rt->bs.resize(1);
    auto& sl = h.rt->bs[0];
    sl.active = true;
    sl.ids = ids;
    sl.p = (int64_t) ids.size();
    CHECK(h.rt->swap_out(0));
    h.rt->end_slot(0, "cancel");
}

// The harness with a RAM tier of `ram` bytes and a disk tier under it, in a folder that goes with it.
struct TierHarness : Harness {
    std::string dir;
    explicit TierHarness(size_t ram) {
        static int n = 0;
        dir = (std::filesystem::temp_directory_path() /
               ("parked_refused_" + std::to_string((long long) basalt::platform::process_id()) + "_" + std::to_string(n++))).string();
        rt->o.conversation_cache_disk_min_tokens = 0;
        rt->conversations = basalt::core::ConversationCache(ram, 4);
        rt->conversations->set_spill(true);
        std::string e;
        CHECK(rt->disk.open(dir, 7, 1ull << 30, e));
    }
    ~TierHarness() {
        rt.reset();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    bool on_disk(const std::vector<int32_t>& ids) { return rt->disk.holds(ids, {}, 0); }   // (0: no adapter)
};

// What the stopped request's conversation evicts from the RAM tier goes to the disk tier, and comes back from there.
void stopped_evicts() {
    TierHarness h(8000);
    CHECK(h.rt->conversations->put(image_of(300, {})));
    stop_preempted(h, others(600));
    CHECK(h.parked() == std::vector<size_t>{600});
    CHECK(h.on_disk(tokens(300)));
    CHECK(h.rt->conversations->take_spilled().empty());
    CHECK(h.run(then(tokens(300), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 300);
}

// One larger than the RAM tier goes to the disk tier, and so does one on a server without a RAM tier.
void stopped_too_big(size_t ram) {
    TierHarness h(ram);
    stop_preempted(h, others(600));
    CHECK(h.parked().empty() && h.on_disk(others(600)));
    CHECK(h.run(then(others(600), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 600);
}

// Neither tier takes it, and one below the disk tier's shortest: it goes, and nothing is left between the tiers.
void stopped_no_tier() {
    TierHarness h(4000);
    h.rt->o.conversation_cache_disk_min_tokens = 1000;
    stop_preempted(h, others(600));
    CHECK(h.parked().empty() && !h.on_disk(others(600)) && h.rt->conversations->take_spilled().empty());
}

// A copy the pool refused goes back beside the outgoing conversation, which had to leave room for it (park_current): both
// are kept, one in each tier.
void refused_beside_outgoing() {
    TierHarness h(8000);
    CHECK(h.run(others(500)) == Flow::next);   // the outgoing conversation, live in the session
    const size_t live = h.rt->live.size();
    CHECK(h.rt->conversations->put(image_of(600, {})));
    h.sess->room = 550;
    CHECK(h.run(then(tokens(600), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 0);
    CHECK(h.parked() == std::vector<size_t>{600});
    CHECK(h.rt->conversations->take_spilled().empty());
    h.sess->room = 1 << 20;
    CHECK(h.run(then(others(500), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read > 0 && h.sess->first_read <= (int64_t) live);
}

ConvCheckpoint mark(std::vector<int32_t> ids, ConvCheckpoint::Source source) {
    ConvCheckpoint c;
    c.source = source;
    c.read_rows = source == ConvCheckpoint::kPeriodic ? (int64_t) ids.size() : 0;
    c.ids = std::move(ids);
    return c;
}

bool holds_mark(const std::vector<ConvCheckpoint>& checks, size_t at, ConvCheckpoint::Source source) {
    return std::any_of(checks.begin(), checks.end(), [&](const ConvCheckpoint& c) { return c.ids.size() == at && c.source == source; });
}

// A chat that read a document gives its session up to another request: its tail checkpoint goes along to the RAM tier, also when
// another conversation has to leave for it, or to the disk tier, and a new chat with the document resumes there.
void document_leaves(Harness& h) {
    CHECK(h.run(others(200)) == Flow::next);
    h.rt->checks = {mark(others(150), ConvCheckpoint::kPeriodic), mark(others(180), ConvCheckpoint::kTurnEnd)};
    CHECK(h.run(std::vector<int32_t>(50, 60)) == Flow::next);
    h.rt->disk.flush();
    CHECK(h.run(then(others(150), {60, 61})) == Flow::next);
    CHECK(h.sess->first_read == 150);
}
void document_to_full_ram() {
    Harness h;
    h.rt->conversations = basalt::core::ConversationCache(9000, 4);
    CHECK(h.rt->conversations->put(image_of(600, {})));   // leaves too little room for the next one beside it
    document_leaves(h);
}
void document_to_disk() {
    TierHarness h(0);
    document_leaves(h);
}

// The RAM tier could never hold it with its tail checkpoints, and there is no disk tier: it goes without them.
void document_too_large() {
    Harness h;
    h.rt->conversations = basalt::core::ConversationCache(4300, 4);
    CHECK(h.run(others(200)) == Flow::next);
    h.rt->checks = {mark(others(180), ConvCheckpoint::kTurnEnd), mark(others(185), ConvCheckpoint::kPeriodic),
                    mark(others(190), ConvCheckpoint::kPeriodic)};
    CHECK(h.run(std::vector<int32_t>(50, 60)) == Flow::next);
    CHECK(h.parked().size() == 1);
    CHECK(h.run(then(others(180), {60, 61})) == Flow::next);
    CHECK(h.sess->first_read == 180);
}

// On a server of several slots a chat that goes on takes its parked copy whole: the tail checkpoint is in its chain again and no
// second copy stays. One that only shares the start is lent it: the copy stays whole, and the points up to there come along. So
// is one that goes on while another request waits with the same start.
void document_comes_back() {
    const auto parked_document = [] {
        auto image = image_of(300, {});
        image.checkpoints = {mark(tokens(40), ConvCheckpoint::kRoot), mark(tokens(60), ConvCheckpoint::kPeriodic),
                             mark(tokens(80), ConvCheckpoint::kPeriodic), mark(tokens(100), ConvCheckpoint::kTurnEnd)};
        return image;
    };
    Harness h(4);
    h.rt->bs.resize(4);
    (void) h.rt->conversations->put_slot(parked_document(), 4);
    CHECK(h.run(then(tokens(100), {5, 6, 7})) == Flow::next);
    CHECK(h.sess->first_read == 100 && h.parked().empty());
    CHECK(holds_mark(h.rt->checks, 60, ConvCheckpoint::kPeriodic) && holds_mark(h.rt->checks, 80, ConvCheckpoint::kPeriodic));
    Harness g(4);
    g.rt->bs.resize(4);
    (void) g.rt->conversations->put_slot(parked_document(), 4);
    CHECK(g.run(then(tokens(80), {5, 6, 7})) == Flow::next);
    CHECK(g.sess->first_read == 80 && g.parked() == std::vector<size_t>{300});
    CHECK(holds_mark(g.rt->checks, 60, ConvCheckpoint::kPeriodic) && holds_mark(g.rt->checks, 80, ConvCheckpoint::kPeriodic));
    Harness w(4);
    w.rt->bs.resize(4);
    (void) w.rt->conversations->put_slot(parked_document(), 4);
    Runtime::HeldPrompt waiting;
    waiting.ids = then(tokens(100), {8, 9});
    (void) w.rt->hold_prompt(std::move(waiting));
    CHECK(w.run(then(tokens(100), {5, 6, 7})) == Flow::next);
    CHECK(w.sess->first_read == 100 && w.parked() == std::vector<size_t>{300});
    CHECK(holds_mark(w.rt->checks, 60, ConvCheckpoint::kPeriodic) && holds_mark(w.rt->checks, 80, ConvCheckpoint::kPeriodic));
}

}  // namespace

int main() {
    if (int n = 0; cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("parked_refused_test: skipped, no GPU\n");
        return 0;
    }
    const struct { const char* what; std::function<void()> run; } cases[] = {
        {"no room for a parked conversation", [] { whole_refused(false, false); }},
        {"no room, the state backs its cells", [] { whole_refused(true, false); }},
        {"no room for an idle slot's", [] { whole_refused(false, true); }},
        {"a damaged copy", damaged},
        {"room up to the last turn", [] { last_turn(false); }},
        {"room up to the last turn, the state backs its cells", [] { last_turn(true); }},
        {"room up to an earlier turn", [] { earlier_turn(false); }},
        {"room up to an earlier turn, the state backs its cells", [] { earlier_turn(true); }},
        {"room for all of it", with_room},
        {"a preempted request stopped", preempted_and_stopped},
        {"... its conversation evicts another", stopped_evicts},
        {"... larger than the RAM tier", [] { stopped_too_big(4000); }},
        {"... no RAM tier", [] { stopped_too_big(0); }},
        {"... no tier for it", stopped_no_tier},
        {"a refused copy and the outgoing conversation", refused_beside_outgoing},
        {"a document's tail checkpoint into a full RAM tier", document_to_full_ram},
        {"... to the disk tier", document_to_disk},
        {"... too large for the RAM tier", document_too_large},
        {"... back on a server of several slots", document_comes_back},
    };
    for (const auto& c : cases) {
        const int before = g_fail;
        c.run();
        std::printf("%s: %s\n", c.what, g_fail == before ? "ok" : "FAILED");
    }
    if (g_fail) return 1;
    std::printf("parked_refused_test: ok\n");
    return 0;
}
