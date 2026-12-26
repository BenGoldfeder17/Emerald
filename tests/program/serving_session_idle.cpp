// What an engine without a request does with its idle conversations, and what a refused prompt read leaves behind.
#include "serving_session_fixture.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <filesystem>
#include <thread>

using namespace serving_session_test;

namespace {
std::vector<int32_t> tokens_of(int seed, size_t n) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = 1 + (int32_t) ((i * 31 + i / 1000 * (size_t) seed + (size_t) seed * 77) % 199);
    return ids;
}

struct Folder {
    std::filesystem::path path;
    Folder() : path(std::filesystem::path(reinterpret_cast<const char8_t*>(basalt::platform::temp_dir().c_str())) /
                    ("basalt-serving-idle-" + std::to_string(basalt::platform::process_id()))) { clear(); }
    ~Folder() { clear(); }
    void clear() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    std::string text() const {
        const auto s = path.u8string();
        return {reinterpret_cast<const char*>(s.data()), s.size()};
    }
};

enum class Way { Queued, OverQueue, ShortOfRam };

void idle_engine(Fixture& f, Way way) {
    f.options.conversation_cache_disk_min_tokens = 1;
    f.options.conversation_cache_disk_queue_mib = way == Way::OverQueue ? 0 : 256;
    f.runtime->host_memory = [] { return std::optional(basalt::platform::commit_limited_memory(20ull << 30, 40ull << 30)); };
    if (way == Way::ShortOfRam) f.runtime->disk_floor = basalt::core::ConversationFloor::exact(21ull << 30);
}

void idle_chat(Fixture& f, int slot, const std::vector<int32_t>& ids, bool checkpoint) {
    auto& session = *f.sessions[(size_t) slot];
    auto& sl = f.runtime->bs[(size_t) slot];
    if (checkpoint) {
        check(session.feed(ids.data(), (int) ids.size() - 4, 0).ok(), "the idle chat's history is read");
        ConvCheckpoint c;
        c.ids.assign(ids.begin(), ids.end() - 4);
        c.state_a.resize(sizeof(Session::Head));
        std::memcpy(c.state_a.data(), &session.state, sizeof session.state);
        sl.checks.push_back(std::move(c));
        check(session.feed(ids.data() + ids.size() - 4, 4, (int64_t) ids.size() - 4).ok(), "the idle chat's turn is read");
    } else {
        check(session.feed(ids.data(), (int) ids.size(), 0).ok(), "the idle chat is read");
    }
    sl.cached = true;
    sl.ids = ids;
    sl.p = (int64_t) ids.size();
    sl.idle_busy = 1 + slot;
}

// The writes of an engine that nothing disturbs, as its idle loop makes them: until a step has nothing left to write.
int writes_until_rest(Fixture& f) {
    int n = 0;
    while (n < 40 && f.runtime->spill_to_disk(/*at_exit=*/false, 1) > 0) {
        ++n;
        f.runtime->disk.flush();
    }
    return n;
}

void idle_chats_over_the_budget(Way way) {
    constexpr size_t n = 150000;   // 0.6 MB of cells and as much of tokens
    Folder folder;
    uint64_t one = 0;
    {
        Fixture f(false, 0, 2);
        idle_engine(f, way);
        check(f.runtime->disk.open(folder.text(), 7, 1ull << 30, f.error), "the idle engine's disk tier opens");
        idle_chat(f, 1, tokens_of(9, n), true);
        check(writes_until_rest(f) == 1, "an idle chat is written once");
        one = std::max<uint64_t>(f.runtime->disk.stats().bytes, f.image(tokens_of(9, n)).bytes());
    }
    folder.clear();
    Fixture f(false, 0, 4);
    idle_engine(f, way);
    check(f.runtime->disk.open(folder.text(), 7, one * 3 / 2, f.error), "the small disk tier opens");
    for (int slot = 0; slot < 4; ++slot) idle_chat(f, slot, tokens_of(slot + 1, n), true);
    check(writes_until_rest(f) == 4, "idle chats that do not all fit the budget are written once each, not in turn for ever");
    check(f.runtime->disk.stats().evicted == 3 && f.runtime->disk.stats().files == 1, "the budget keeps the last one written");
    check(writes_until_rest(f) == 0, "the next idle spell does not write them again");
    // a chat that has gone on is another matter
    const auto more = [&] {
        auto ids = f.runtime->bs[1].ids;
        ids.insert(ids.end(), {5, 6, 7});
        return ids;
    }();
    f.options.max_context = 2 * (int64_t) n;
    check(f.admit(1, f.hold(more)) > 0, "the chat's next turn goes on from its slot");
    f.finish();
    check(writes_until_rest(f) == 1, "a chat is written again after its next turn");
    check(f.runtime->disk_has(f.runtime->bs[1].ids, {}, f.runtime->bs[1].checks, 0), "the chat used last is the one on the disk");
}

void idle_chats_without_checkpoints() {
    Folder folder;
    Fixture f(false, 0, 3);
    idle_engine(f, Way::Queued);
    check(f.runtime->disk.open(folder.text(), 7, 1ull << 30, f.error), "the disk tier opens");
    const std::vector<std::vector<int32_t>> chats = {tokens_of(1, 9000), tokens_of(2, 9000), tokens_of(3, 9000)};
    for (int slot = 0; slot < 3; ++slot) idle_chat(f, slot, chats[(size_t) slot], slot == 2);
    check(!f.runtime->disk_has(chats[0], {}, {}, 0), "nothing is on the disk yet");
    check(writes_until_rest(f) == 3, "a chat without a checkpoint is written once, and the ones after it too");
    for (const auto& ids : chats) check(f.runtime->disk.holds(ids, {}, 0) || !f.runtime->bs[2].checks.empty(), "every chat is on the disk");
    check(f.runtime->disk_has(chats[0], {}, {}, 0), "the disk tier knows a chat that it holds word for word");
    check(!f.runtime->disk_has(chats[0], {}, {}, 1), "but not as another adapter's");
}

// The chat used last sits in the first slot, or in the solo session, and an older one behind it: the budget has room for one.
void chat_used_last_stays(bool solo, bool at_exit, Way way) {
    constexpr size_t n = 150000;
    Folder folder;
    Fixture f(false, 0, 3);
    idle_engine(f, way);
    const uint64_t one = f.image(tokens_of(1, n)).bytes();
    check(f.runtime->disk.open(folder.text(), 7, one * 7 / 4, f.error), "a disk tier with room for one chat opens");
    auto& rt = *f.runtime;
    for (int slot = 0; slot < 3; ++slot) idle_chat(f, slot, tokens_of(slot + 1, n), true);
    rt.bs[0].idle_busy = 9;
    if (solo) {
        rt.live = std::move(rt.bs[0].ids);
        rt.checks = std::move(rt.bs[0].checks);
        rt.bs[0] = {};
        rt.live_ok = true;
        rt.solo_idle_busy = 9;
    }
    const auto on_disk = [&](int slot) {
        return slot == 0 && solo ? rt.disk_has(rt.live, {}, rt.checks, 0) : rt.disk_has(rt.bs[(size_t) slot].ids, {}, rt.bs[(size_t) slot].checks, 0);
    };
    if (at_exit) {
        // the engine ends before its idle time has written more than the chat used last
        rt.bs[1].partial = rt.bs[2].partial = true;
        check(writes_until_rest(f) == 1 && on_disk(0), "the chat used last is on the disk");
        rt.bs[1].partial = rt.bs[2].partial = false;
        rt.spill_to_disk(true, SIZE_MAX);
    } else {
        check(writes_until_rest(f) == 3, "each idle chat is written once");
    }
    check(rt.disk.stats().files == 1, "the budget keeps one chat");
    check(on_disk(0) && !on_disk(1) && !on_disk(2), "the one it keeps is the chat used last, whichever slot it is in");
}

// The engine's own idle loop, until `writes` chats are written, or for 8 seconds.
void idle_loop(Fixture& f, size_t writes) {
    auto& rt = *f.runtime;
    std::thread client([&] {
        for (int i = 0; i < 80 && rt.disk.stats().written < writes; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        std::lock_guard<std::mutex> lock(rt.in_mu);
        rt.in_lines.push_back("BYIELD 0");
        rt.in_cv.notify_one();
    });
    (void) rt.dispatch();
    client.join();
    rt.disk.flush();
}

// A chat that finds no room because the one before it is still being written is asked again.
void idle_loop_waits_for_the_writer() {
    constexpr size_t n = 1000000;
    Folder folder;
    Fixture f(false, 0, 2);
    idle_engine(f, Way::Queued);
    auto& rt = *f.runtime;
    check(rt.disk.open(folder.text(), 7, f.image(tokens_of(1, n)).bytes() * 7 / 4, f.error), "a disk tier with room for one chat opens");
    for (int slot = 0; slot < 2; ++slot) idle_chat(f, slot, tokens_of(slot + 1, n), true);
    rt.bs[0].idle_busy = 9;
    idle_loop(f, 2);
    check(rt.disk.stats().written == 2, "an idle engine writes the second chat when the first one is written");
    check(rt.disk_has(rt.bs[0].ids, {}, rt.bs[0].checks, 0), "and the chat used last is the one on the disk");
}

// A large chat between two small ones, with room for it alone: refused behind the first, it is not passed over for the
// chat used last, which it would push out of the folder a moment later.
void idle_loop_keeps_the_order() {
    constexpr size_t small = 400000, large = 1200000;
    Folder folder;
    Fixture f(false, 0, 3);
    idle_engine(f, Way::Queued);
    auto& rt = *f.runtime;
    check(rt.disk.open(folder.text(), 7, f.image(tokens_of(1, large)).bytes() * 9 / 8, f.error), "a disk tier with room for the large chat opens");
    for (int slot = 0; slot < 3; ++slot) idle_chat(f, slot, tokens_of(slot + 1, slot == 1 ? large : small), true);
    idle_loop(f, 3);
    check(rt.disk.stats().written == 3, "each of the three is written once");
    check(rt.disk_has(rt.bs[2].ids, {}, rt.bs[2].checks, 0), "the chat used last stays on the disk beside a large older one");
}

// A read refused in its middle in slot 0: what it had read is an idle conversation, whose cells a running reply can have.
void refused_read_leaves_a_conversation(bool beside) {
    Fixture f(false);
    const auto prompt = tokens_of(4, 9001);
    auto other = prompt;
    other[4096] = other[4096] % 199 + 1;
    f.hold(other);   // a second request with the same start: the read stops there for a checkpoint
    if (beside) f.admit(1, f.hold(tokens_of(6, 40)), false, 6);
    const auto handle = f.hold(prompt);
    f.sessions[0]->refuse_reads_from = 4096;
    f.admit(0, handle);
    check(!f.runtime->bs[0].active && f.runtime->admit_slot == -1, "the refused read has no slot");
    check(f.runtime->checks.size() == 1 && f.runtime->checks[0].ids.size() == 4096, "its checkpoint stays");
    check(f.runtime->live_ok && f.runtime->live == f.runtime->checks[0].ids, "the part it had read is the live conversation");
    const auto idle = f.runtime->pool_idle(1, true);
    check(idle.size() == 1 && idle[0].second == -1, "a running reply that needs room is offered its cells");
    f.sessions[0]->refuse_reads_from = -1;
    f.finish();
    check(f.admit(0, handle) == 4096, "asked again, it goes on from there");
    f.finish();
}
}  // namespace

void serving_session_idle() {
    for (const Way way : {Way::Queued, Way::OverQueue, Way::ShortOfRam}) idle_chats_over_the_budget(way);
    idle_chats_without_checkpoints();
    for (const bool solo : {false, true})
        for (const bool at_exit : {true, false})
            for (const Way way : {Way::Queued, Way::OverQueue, Way::ShortOfRam}) chat_used_last_stays(solo, at_exit, way);
    idle_loop_waits_for_the_writer();
    idle_loop_keeps_the_order();
    for (const bool beside : {true, false}) refused_read_leaves_a_conversation(beside);
}
