// tests/program/refused_memory_test.cpp - a host allocation refused in the serving core (Windows refuses one once RAM plus
// page file is used up): a park, a checkpoint, a preemption, a restore and a picture are given up, and the engine serves
// on (CPU only; the refusals are injected).
#include "input_reader.hpp"
#include "program/serving_session_fixture.hpp"
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// The next allocation of `g_refuse` bytes (up to 64 more, which a library adds to align a large block) is refused.
std::atomic<size_t> g_refuse{0};
std::atomic<size_t> g_refuse_over{0};   // every allocation of that many bytes or more, until it is 0 again
thread_local long t_nth = -1, t_seen = 0;   // this thread's allocation number `t_nth` is refused, whatever its size
thread_local bool t_all = false;            // or every one
void* take(size_t n) {
    if (t_all || (t_nth >= 0 && t_seen++ == t_nth)) throw std::bad_alloc();
    if (const size_t over = g_refuse_over.load(); over != 0 && n >= over) throw std::bad_alloc();
    size_t want = g_refuse.load();
    if (want != 0 && n >= want && n < want + 64 && g_refuse.compare_exchange_strong(want, 0)) throw std::bad_alloc();
    if (void* p = std::malloc(n != 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void give(void* p) { std::free(p); }
void* (*volatile taker)(size_t) = take;   // (volatile: the compiler pairs neither with a new or delete it sees)
void (*volatile giver)(void*) = give;

constexpr int32_t kEos = 2;
constexpr int32_t kImagePad = 10;
constexpr int32_t kEmbd = 4;
constexpr size_t kStateBytes = 54321;    // a running state's bytes: no other allocation has that size
constexpr size_t kCellBytes = 98765;     // a parked layer's bytes

struct FakeSession final : basalt::model::ModelSession {
    size_t state_bytes = 0;        // the running state (0: none kept)
    bool refuse_save = false, refuse_restore = false, refuse_image = false, no_thread = false;
    int images_done_calls = 0, restores = 0, decode_calls = 0;
    int64_t first_read = -1;       // the position the last request's read began at

    size_t running_bytes() const override { return state_bytes; }
    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState& s) override {
        s.head.assign(state_bytes, 7);
        return {};
    }
    size_t cells_bytes(int64_t) const override { return kCellBytes; }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t) override {
        if (refuse_save) throw std::bad_alloc();
        kv.resize(1);
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override {
        ++restores;
        if (refuse_restore) throw std::bad_alloc();
        return {};
    }
    basalt::model::Result encode_image(const uint8_t*, size_t, std::vector<float>& rows, int& n_rows,
                                       basalt::model::ImageGrid&) override {
        if (refuse_image) throw std::bad_alloc();
        if (no_thread) throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        n_rows = 2;
        rows.assign((size_t) n_rows * kEmbd, 1.0f);
        return {};
    }
    void images_done() override { ++images_done_calls; }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result set_history(const int32_t*, int64_t) override { return {}; }
    basalt::model::Result prefill_embeddings(const float*, int, int64_t, basalt::model::ImageGrid,
                                             const basalt::model::PrefillCallbacks&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        if (first_read < 0) first_read = r.pos;
        return {};
    }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (first_read < 0) first_read = r.pos;
        ++decode_calls;
        if (r.next_token) *r.next_token = kEos;
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() {
        d.n_vocab = 64;
        d.n_embd = kEmbd;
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
    FakeSession* sess = nullptr;
    std::unique_ptr<SessionRuntime> rt;

    Harness() {
        opts.max_context = 4096;
        opts.prompt_cache = 4;
        opts.vision = true;
        opts.image_pad_id = kImagePad;
        opts.eos_ids = {kEos};
        started.model = std::make_unique<FakeModel>();
        auto s = std::make_unique<FakeSession>();
        sess = s.get();
        started.sessions.push_back(std::move(s));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->policy.emplace(1, 0.03, false, false);
        rt->conversations = basalt::core::ConversationCache(64 << 20, 4);
    }

    void live(int64_t n) {
        for (int64_t i = 0; i < n; ++i) rt->live.push_back((int32_t) (12 + i % 40));
        rt->live_ok = true;
    }

    Flow run(const std::string& line) {
        sess->first_read = -1;
        rt->admit_slot = rt->solo_slot = -1;   // (as dispatch sets them for a request of its own)
        rt->line = line;
        SessionRequest req(*rt);
        return req.execute();
    }
};

std::string gen_line(const std::vector<int32_t>& ids) {
    std::string line = "GEN 1 ";
    for (size_t i = 0; i < ids.size(); ++i) line += (i > 0 ? "," : "") + std::to_string(ids[i]);
    return line;
}

// a parked conversation of `ids` whose only layer holds kCellBytes
basalt::core::SavedConversation image_of(const std::vector<int32_t>& ids) {
    basalt::core::SavedConversation image;
    image.live.ids = ids;
    basalt::core::ConversationKv k;
    k.page_size = 1;
    k.cells = (int64_t) ids.size();
    k.k.resize(kCellBytes / ids.size() * ids.size());
    image.kv.push_back(std::move(k));
    return image;
}

// The outgoing conversation has no memory to be parked in: the request goes on, and the conversation is read again later.
void park() {
    Harness h;
    h.sess->state_bytes = kStateBytes;
    h.live(300);
    g_refuse = kStateBytes;
    CHECK(h.rt->park_current(0, 0));
    CHECK(g_refuse == 0);
    CHECK(h.rt->conversations->size() == 0 && h.rt->live.size() == 300);
    g_refuse = 0;
}

// An idle conversation that RAM refuses stays where it is.
void idle_park() {
    Harness h;
    h.sess->state_bytes = kStateBytes;
    h.live(300);
    g_refuse = kStateBytes;
    CHECK(!h.rt->pool_park(-1, /*yield=*/true));
    CHECK(g_refuse == 0);
    CHECK(h.rt->conversations->size() == 0 && h.rt->live_ok && h.rt->live.size() == 300 && h.rt->active_slot() == 0);
    g_refuse = 0;
}

// A checkpoint without memory is not kept, on the solo chain and on a slot's.
void checkpoint() {
    Harness h;
    h.sess->state_bytes = kStateBytes;
    const std::vector<int64_t> prompt(300, 5);
    g_refuse = kStateBytes;
    CHECK(h.rt->checkpoint_at(200, ConvCheckpoint::kTurnEnd, prompt));
    CHECK(g_refuse == 0 && h.rt->checks.empty());
    h.rt->bs.resize(1);
    h.rt->bs[0].ids.assign(300, 5);
    h.rt->bs[0].p = 300;
    g_refuse = kStateBytes;
    CHECK(h.rt->slot_turn_checkpoint(0));
    CHECK(g_refuse == 0 && h.rt->bs[0].checks.empty());
    g_refuse = 0;
    // a chain that takes over another's checkpoint goes on without it
    ConvCheckpoint c;
    c.ids.assign(100, 5);
    c.state_a.resize(kStateBytes);
    std::vector<ConvCheckpoint> chain;
    g_refuse = kStateBytes;
    CHECK(!Runtime::copy_check(c, chain) && chain.empty());
    CHECK(Runtime::copy_check(c, chain) && chain.size() == 1 && chain[0].state_a == c.state_a);
    g_refuse = 0;
}

// A running slot whose cells RAM does not take is not preempted.
void preempt() {
    Harness h;
    h.sess->refuse_save = true;
    h.rt->bs.resize(1);
    h.rt->bs[0].active = true;
    h.rt->bs[0].p = 50;
    CHECK(!h.rt->swap_out(0));
    CHECK(!h.rt->bs[0].swapped && h.rt->bs[0].active && h.rt->bs[0].swap.empty());
}

// A parked conversation that cannot be restored: the request reads its prompt from the start and answers.
void restore_from_ram() {
    Harness h;
    std::vector<int32_t> ids;
    for (int i = 0; i < 300; ++i) ids.push_back(12 + i % 40);
    CHECK(h.rt->conversations->put(image_of(ids)));
    h.sess->refuse_restore = true;
    ids.insert(ids.end(), {5, 6, 7});
    CHECK(h.run(gen_line(ids)) == Flow::next);
    CHECK(h.sess->restores == 1 && h.sess->first_read == 0 && h.sess->decode_calls == 1);
}

// A start shared by way of the RAM tier: without memory for the image the copy is given up, and the caller reads the prompt.
// What had to leave the RAM tier for the image is in the disk tier then, not between the two.
void shared_start(const std::string& dir) {
    Harness h;
    h.started.sessions.clear();   // (moved into the runtime: a new pair for a server of two slots)
    h.started.sessions.push_back(std::make_unique<FakeSession>());
    auto two = std::make_unique<FakeSession>();
    FakeSession* source = two.get();
    h.started.sessions.push_back(std::move(two));
    h.rt = std::make_unique<SessionRuntime>(h.opts, h.model_file, h.err, h.started);
    h.rt->conversations = basalt::core::ConversationCache(64 << 20, 4);
    h.rt->host_memory = [] { return std::optional(basalt::platform::commit_limited_memory(20ull << 30, 40ull << 30)); };
    h.rt->bs.resize(2);
    h.rt->bs[1].active = true;
    h.rt->bs[1].ids.assign(300, 5);
    ConvCheckpoint c;
    c.ids.assign(100, 5);
    c.state_a.resize(kStateBytes);
    h.rt->bs[1].checks.push_back(std::move(c));
    std::string why;
    source->refuse_save = true;                         // the cells
    CHECK(!h.rt->copy_from_slot(1, &h.rt->bs[1].checks[0], why) && why == Runtime::kHostRefused);
    source->refuse_save = false;
    g_refuse = kStateBytes;                             // the running state
    CHECK(!h.rt->copy_from_slot(1, &h.rt->bs[1].checks[0], why) && why == Runtime::kHostRefused);
    CHECK(g_refuse == 0 && h.rt->conversations->size() == 0);
    CHECK(h.rt->bs[1].active && h.rt->bs[1].checks.size() == 1 && h.rt->bs[1].checks[0].state_a.size() == kStateBytes);
    g_refuse = 0;
    const std::vector<int32_t> other(300, 9);
    h.rt->conversations = basalt::core::ConversationCache(250000, 4);   // room for one of the two
    h.rt->conversations->set_spill(true);
    h.opts.conversation_cache_disk_min_tokens = 1;
    CHECK(h.rt->disk.open(dir, 77, 1ull << 30, why));
    CHECK(h.rt->conversations->put(image_of(other)));
    source->refuse_save = true;
    CHECK(!h.rt->copy_from_slot(1, &h.rt->bs[1].checks[0], why) && why == Runtime::kHostRefused);
    CHECK(h.rt->conversations->size() == 0 && h.rt->conversations->take_spilled().empty());
    CHECK(h.rt->disk.holds(other, {}, 0));
}

// The same from the disk tier, whose read is refused its memory: the files stay for a later request.
void restore_from_disk(const std::string& dir) {
    Harness h;
    std::vector<int32_t> ids;
    for (int i = 0; i < 300; ++i) ids.push_back(12 + i % 40);
    std::string err;
    CHECK(h.rt->disk.open(dir, 77, 1ull << 30, err));
    CHECK(h.rt->disk.put(image_of(ids), 1ull << 30));
    h.rt->disk.flush();
    CHECK(h.rt->disk.stats().files == 1);
    h.opts.conversation_cache_disk_min_tokens = 1;
    std::vector<int32_t> prompt = ids;
    prompt.insert(prompt.end(), {5, 6, 7});
    g_refuse = kCellBytes / ids.size() * ids.size();
    CHECK(h.run(gen_line(prompt)) == Flow::next);
    CHECK(g_refuse == 0);
    CHECK(h.sess->restores == 0 && h.sess->first_read == 0 && h.sess->decode_calls == 1);
    CHECK(h.rt->disk.stats().files == 1);
    g_refuse = 0;
}

// A picture without memory ends its own command, and the next one is read.
void picture(const std::filesystem::path& dir) {
    Harness h;
    const auto in = dir / "in.bin", out = dir / "out.sve";
    { std::ofstream(in, std::ios::binary) << "picture"; }
    const std::string cmd = "ENC " + in.generic_string() + " " + out.generic_string();
    h.sess->refuse_image = true;
    h.rt->enc_command(cmd);
    CHECK(h.sess->images_done_calls == 1 && !std::filesystem::exists(out));
    h.sess->refuse_image = false;
    h.sess->no_thread = true;   // (a thread's stack is memory too)
    h.rt->enc_command(cmd);
    CHECK(h.sess->images_done_calls == 2 && !std::filesystem::exists(out));
    h.sess->no_thread = false;
    h.rt->enc_command(cmd);
    CHECK(h.sess->images_done_calls == 3 && std::filesystem::exists(out));

    // the prompt that holds it: its rows are refused, and the request after it runs
    const auto rows = dir / "rows.sve";
    constexpr int32_t kRows = 700;
    {
        std::ofstream f(rows, std::ios::binary);
        const int32_t hdr[5] = {kEmbeddingsMagic, kRows, 0, 0, kEmbd};
        f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
        const std::vector<float> v((size_t) kRows * kEmbd, 1.0f);
        f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) (v.size() * sizeof(float)));
    }
    std::string line = "GENI 1 " + rows.generic_string() + " 1";
    for (int i = 0; i < kRows; ++i) line += "," + std::to_string(kImagePad);
    line += ",4,5";
    g_refuse = (size_t) kRows * kEmbd * sizeof(float);
    CHECK(h.run(line) == Flow::next);
    CHECK(g_refuse == 0 && h.sess->decode_calls == 0);
    g_refuse = 0;
    CHECK(h.run(line) == Flow::next);
    CHECK(h.sess->decode_calls == 1);
}

// A command the input thread has no memory for is read to its end, so the one after it begins where it begins.
void input_in_step() {
    using Got = InputReader::Got;
    const std::string much(300000, '7');
    const std::string in = "PROMPT 50000\n" + std::string(50000, 'p') + "one\n" +
                           "PROMPTI 1," + much + "\ntwo\n" +
                           "GENT 4 temperature=0 7 plain=0:1," + much + "\npayloadthree\n" +   // the length comes before what is lost
                           "PROMPT 0\nfour\n" +
                           "BGENT 1 4 grammar=" + much + " 7\npayloadlost\n";                   // and here behind it
    size_t at = 0, piece = 1;
    InputReader input([&](char* to, size_t n) -> std::ptrdiff_t {
        n = std::min({n, in.size() - at, piece = piece % 4099 + 61});
        std::memcpy(to, in.data() + at, n);
        at += n;
        return (std::ptrdiff_t) n;
    });
    std::string l, text;
    CHECK(input.line(l) == Got::whole && l == "PROMPT 50000");
    g_refuse_over = 40000;
    CHECK(payload_bytes(l.c_str(), text_lead("PROMPT")) == 50000 && input.bytes(50000, text) == Got::refused && text.empty());
    CHECK(input.line(l) == Got::whole && l == "one");
    CHECK(input.line(l) == Got::refused && l == "PROMPTI" && input.refused_text() == -1);
    CHECK(input.line(l) == Got::whole && l == "two");
    CHECK(input.line(l) == Got::refused && l == "GENT" && input.refused_text() == 7 && input.drop(7));
    CHECK(input.line(l) == Got::whole && l == "three");
    CHECK(input.line(l) == Got::whole && l == "PROMPT 0" && input.bytes(0, text) == Got::whole && text.empty());
    CHECK(input.line(l) == Got::whole && l == "four");
    CHECK(input.line(l) == Got::refused && l == "BGENT" && input.refused_text() == -1);   // (the engine then ends in order)
    g_refuse_over = 0;
    CHECK(payload_bytes("GENT 4 temperature=0.5 12 plain=3:4", 2) == 12 && payload_bytes("SGENT 1 4 12", 3) == 12);
    CHECK(payload_bytes("GENT 4", 2) == -1 && payload_bytes("GENT 4 -3", 2) == -1 && payload_bytes("PROMPT 12x sp=0", 1) == -1);
}

// `work` with its first allocation refused, then with its second alone, and so on through all of them; `check` after each. What
// leaves `work` is refused_out.
bool refused_out = false;
void each_refused(const std::function<std::function<void()>()>& prepare, const std::function<void(long)>& check) {
    for (long nth = 0, seen = 0; nth <= seen; ++nth) {
        const std::function<void()> work = prepare();
        t_seen = 0;
        t_nth = nth;
        refused_out = !basalt::platform::with_host_memory(work);
        t_nth = -1;
        seen = t_seen;
        check(nth);
    }
}

std::vector<int32_t> chat(int seed, int n = 3000) {
    std::vector<int32_t> ids;
    for (int i = 0; i < n; ++i) ids.push_back(1 + i * (seed + 3) % 190);
    return ids;
}

using serving_session_test::Fixture;

void idle_chat(Fixture& f, int b, const std::vector<int32_t>& ids) {
    CHECK(f.sessions[(size_t) b]->feed(ids.data(), (int) ids.size(), 0).ok());
    auto& sl = f.runtime->bs[(size_t) b];
    sl.cached = true;
    sl.ids = ids;
    sl.p = (int64_t) ids.size();
}

ConvCheckpoint checkpoint_of(const std::vector<int32_t>& ids, size_t n) {
    ConvCheckpoint c;
    c.ids.assign(ids.begin(), ids.begin() + (std::ptrdiff_t) n);
    c.state_a.resize(16);
    return c;
}

void enough_ram(Runtime& rt) {
    rt.host_memory = [] { return std::optional(basalt::platform::commit_limited_memory(20ull << 30, 40ull << 30)); };
}

// The park of a slot's idle chat, refused at any point: the chat is whole in the slot or in the RAM tier, its checkpoints with it.
// Slot 0 takes along what the solo chain holds of it.
void slot_park(bool pool) {
    const std::vector<int32_t> ids = chat(0);
    for (const int b : {1, 0}) {
        std::unique_ptr<Fixture> f;
        int stayed = 0, left = 0;
        each_refused(
            [&]() -> std::function<void()> {
                f = std::make_unique<Fixture>(false, 4u << 20, 2);
                enough_ram(*f->runtime);
                idle_chat(*f, b, ids);
                f->runtime->bs[(size_t) b].checks.push_back(checkpoint_of(ids, 1000));
                if (b == 0) f->runtime->checks.push_back(checkpoint_of(ids, 500));
                return [&f, b, pool] { (void) (pool ? f->runtime->pool_park(b, /*yield=*/true) : f->runtime->park_idle_slot(b)); };
            },
            [&](long nth) {
                Runtime& rt = *f->runtime;
                const auto holds = [](const std::vector<ConvCheckpoint>& cks, size_t n) {
                    return std::any_of(cks.begin(), cks.end(), [&](const ConvCheckpoint& c) { return c.ids.size() == n && c.state_a.size() == 16; });
                };
                const auto& sl = rt.bs[(size_t) b];
                const bool slot = sl.cached && sl.ids == ids;
                bool whole = slot && holds(sl.checks, 1000) && (b != 0 || holds(sl.checks, 500) || holds(rt.checks, 500));
                for (auto& s : rt.conversations->size() > 0 ? std::vector<size_t>{0} : std::vector<size_t>{}) {
                    const auto image = rt.conversations->take(s);
                    whole = whole || (image.live.ids == ids && holds(image.checkpoints, 1000) && (b != 0 || holds(image.checkpoints, 500)));
                }
                const bool husks = std::any_of(rt.checks.begin(), rt.checks.end(), [](const ConvCheckpoint& c) { return c.ids.empty(); });
                if (!whole || husks) std::printf("slot %d, allocation %ld refused%s\n", b, nth, slot ? ", the chat stays in its slot" : "");
                CHECK(whole && !husks);
                ++(slot ? stayed : left);
            });
        CHECK(stayed > 0 && left > 0);
    }
}

// The engine ends with a chat in the RAM tier and two in idle slots. One refusal costs one chat at most, and with every
// allocation refused the engine still ends in order.
void last_save(const std::filesystem::path& dir) {
    const std::vector<std::vector<int32_t>> chats = {chat(1), chat(2), chat(5)};
    std::unique_ptr<Fixture> f;
    const auto prepare = [&] {
        std::error_code ec;
        f.reset();
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
        f = std::make_unique<Fixture>(false, 8u << 20, 3);
        f->options.conversation_cache_disk_min_tokens = 1;
        f->options.conversation_cache_disk_queue_mib = 64;
        enough_ram(*f->runtime);
        std::string err;
        CHECK(f->runtime->disk.open(dir.string(), 7, 1ull << 30, err));
        idle_chat(*f, 1, chats[0]);
        idle_chat(*f, 2, chats[1]);
        CHECK(f->runtime->conversations->put(f->image(chats[2])));
    };
    const auto kept = [&] {
        f->runtime->disk.flush();
        int n = 0;
        for (const auto& ids : chats) n += f->runtime->disk.holds(ids, {}, 0);
        return n;
    };
    int most = 0;
    each_refused(
        [&]() -> std::function<void()> {
            prepare();
            return [&f] { f->runtime->spill_to_disk(/*at_exit=*/true, SIZE_MAX); };
        },
        [&](long nth) {
            const int n = kept();
            if (refused_out || n < 2) std::printf("allocation %ld refused: %d of 3 chats on disk%s\n", nth, n, refused_out ? ", and the save was left" : "");
            CHECK(!refused_out && n >= 2);
            most = std::max(most, n);
        });
    CHECK(most == 3);
    prepare();
    t_all = true;
    refused_out = !basalt::platform::with_host_memory([&] { f->runtime->spill_to_disk(true, SIZE_MAX); });
    t_all = false;
    CHECK(!refused_out);
}

// A request that ends frees its prompt on the input thread, whatever memory there is; the slot that waited for it hears of it.
void prompt_free() {
    Fixture f(false, 1u << 20, 2);
    Runtime& rt = *f.runtime;
    for (int round = 0; round < 3; ++round) {
        std::vector<std::string> lines;
        for (int i = 0; i < 12; ++i) lines.push_back("PFREE " + std::to_string(f.hold(chat(i, 20))));
        auto& sl = rt.bs[1];
        sl.partial = true;
        sl.partial_owner = std::strtoull(lines.back().c_str() + 6, nullptr, 10);
        sl.ids = chat(11, 20);
        t_all = true;
        const bool freed = basalt::platform::with_host_memory([&] {
            for (const std::string& l : lines) rt.prompt_free_input(l);
        });
        t_all = false;
        CHECK(freed && rt.prompts.empty());
        rt.drain_partial_releases();
        CHECK(!sl.partial);
    }
}

}  // namespace

void* operator new(std::size_t n) { return taker(n); }
void operator delete(void* p) noexcept { giver(p); }
void operator delete(void* p, std::size_t) noexcept { giver(p); }

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "basalt_refused_memory_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    const struct { const char* what; std::function<void()> run; } cases[] = {
        {"a park", park}, {"an idle park", idle_park}, {"a checkpoint", checkpoint}, {"a preemption", preempt},
        {"a restore from RAM", restore_from_ram}, {"a shared start", [&] { shared_start((dir / "shared").string()); }},
        {"a restore from disk", [&] { restore_from_disk((dir / "store").string()); }},
        {"a picture", [&] { picture(dir); }}, {"a command", input_in_step},
        {"a slot's park", [] { slot_park(false); }}, {"a slot's park for the pool", [] { slot_park(true); }},
        {"the last save", [&] { last_save(dir / "last"); }}, {"a prompt's end", prompt_free},
    };
    for (const auto& c : cases) {
        const int before = g_fail;
        try {
            c.run();
        } catch (const std::exception& e) {
            std::printf("FAIL %s: %s reached the serve loop, which ends the engine\n", c.what, e.what());
            ++g_fail;
        }
        g_refuse = g_refuse_over = 0;
        t_nth = -1;
        t_all = false;
        std::printf("%s without memory: %s\n", c.what, g_fail == before ? "ok" : "FAILED");
    }
    std::filesystem::remove_all(dir, ec);
    if (g_fail) return 1;
    std::printf("refused_memory_test: ok\n");
    return 0;
}
