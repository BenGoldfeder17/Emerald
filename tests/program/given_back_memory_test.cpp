// tests/program/given_back_memory_test.cpp - RAM the serving core takes only when it is needed and gives back: checkpoint
// blocks, also those of the conversations that leave RAM, and the image encoder's weights (CPU only; the free RAM and the
// encoder are stand-ins).
#include "session_runtime.hpp"

#include "basalt/core/checkpoint_pool.hpp"
#include "basalt/core/lent_memory.hpp"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;

namespace {

using Floor = basalt::core::ConversationFloor;
using Alloc = basalt::core::CheckpointBytes::allocator_type;
constexpr size_t kBlock = size_t(4) << 20;

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    uint64_t weights = 0;
    uint64_t image_weights_held() const override { return weights; }
    void image_weights_release() override { weights = 0; }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }
    basalt::model::Result set_history(const int32_t*, int64_t) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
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
        started.model = std::make_unique<FakeModel>();
        auto s = std::make_unique<FakeSession>();
        sess = s.get();
        started.sessions.push_back(std::move(s));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->conversations = basalt::core::ConversationCache(64 << 20, 4);
    }
};

ConvCheckpoint checkpoint(uint64_t used) {
    ConvCheckpoint c;
    c.ids.assign(10, (int32_t) used);
    c.state_a.resize(kBlock);
    c.used = used;
    return c;
}

bool g_room = true;

// The pool may still grow, but the RAM is not there: the oldest checkpoints make the room, never a chain's first one.
void room_for_a_checkpoint() {
    Harness h;
    Alloc::set_growth({kBlock, 8, nullptr, [](uint64_t) { return g_room; }});
    h.rt->check_bytes = kBlock;
    h.rt->check_pool = 7;
    h.rt->bs.resize(1);
    for (const uint64_t u : {1, 6, 4}) h.rt->checks.push_back(checkpoint(u));
    for (const uint64_t u : {2, 3, 7}) h.rt->bs[0].checks.push_back(checkpoint(u));
    CHECK(Alloc::reserved_bytes() == 6 * kBlock);
    h.rt->check_room(kBlock);   // RAM is there: a block more, and every checkpoint stays
    CHECK(Alloc::reserved_bytes() == 7 * kBlock && h.rt->checks.size() == 3 && h.rt->bs[0].checks.size() == 3);
    const basalt::core::CheckpointBytes taken = [] { basalt::core::CheckpointBytes b; b.resize(kBlock); return b; }();
    g_room = false;
    h.rt->check_room(kBlock);   // now the least recently used one that no chain begins with
    CHECK(Alloc::reserved_bytes() == 7 * kBlock);
    CHECK(h.rt->checks.size() == 3 && h.rt->bs[0].checks.size() == 2 && h.rt->bs[0].checks[1].used == 7);
    h.rt->check_room(kBlock);   // its block is free: nothing more goes
    CHECK(h.rt->checks.size() == 3 && h.rt->bs[0].checks.size() == 2);
    h.rt->checks_read = true;   // while a chain's bytes are read where they lie, none goes
    basalt::core::CheckpointBytes second;
    second.resize(kBlock);
    h.rt->check_room(kBlock);
    CHECK(h.rt->checks.size() == 3 && h.rt->bs[0].checks.size() == 2);
    h.rt->checks_read = false;
    h.rt->checks.resize(1);
    h.rt->bs[0].checks.resize(1);
    CHECK(Alloc::release_free(0) == 3 * kBlock);
    h.rt->check_room(kBlock);   // only the first ones are left: they stay, and the save takes ordinary memory
    CHECK(h.rt->checks.size() == 1 && h.rt->bs[0].checks.size() == 1);
    g_room = true;
}

// What was promised is not lent to a parked conversation.
void parks_leave_the_promise() {
    Harness h;
    Alloc::set_growth({});
    static const int owner = 0;
    CHECK(h.rt->capture_admit(1 << 20, Floor::exact(0)));
    basalt::platform::promise_ram(&owner, 1ull << 50);
    basalt::core::Admission why;
    CHECK(!h.rt->capture_admit(1 << 20, Floor::exact(0), &why) && why.check == basalt::core::AdmitCheck::Short);
    CHECK(h.rt->park_recycle_limit() == 0);
    basalt::platform::promise_ram(&owner, 0);
    CHECK(h.rt->capture_admit(1 << 20, Floor::exact(0)));
}

// A page file that cannot grow and a loaded model: little commit charge is left while RAM is free. Parks go on, up to the
// commit charge's own small reserve.
void little_commit_charge() {
    using basalt::platform::commit_limited_memory;
    constexpr uint64_t kGiB = 1ull << 30;
    Harness h;
    Alloc::set_growth({});
    h.rt->host_memory = [] { return std::optional(commit_limited_memory(9 * kGiB, 3 * kGiB)); };
    basalt::core::Admission why;
    CHECK(h.rt->capture_admit(132 << 20, Floor::exact(4 * kGiB), &why));
    CHECK(!h.rt->capture_admit(3 * kGiB, Floor::exact(4 * kGiB), &why) && why.commit);
    CHECK(h.rt->park_recycle_limit() == 2 * kGiB + kGiB / 2);
    h.rt->host_memory = [] { return std::optional(commit_limited_memory(9 * kGiB, 600 << 20)); };
    CHECK(!h.rt->capture_admit(132 << 20, Floor::exact(4 * kGiB), &why) && why.commit && why.available == (600 << 20));
    h.rt->host_memory = [] { return std::optional(commit_limited_memory(4 * kGiB, 40 * kGiB)); };
    CHECK(!h.rt->capture_admit(132 << 20, Floor::exact(4 * kGiB), &why) && !why.commit);
}

// Device memory lent until somebody wants it (the n-gram table's part) is charged to the commit charge too: a park that lacks
// charge gets it from there, before a conversation is refused.
void lent_memory_goes_first() {
    using basalt::core::LentMemory;
    using basalt::platform::commit_limited_memory;
    constexpr uint64_t kGiB = 1ull << 30;
    Harness h;
    Alloc::set_growth({});
    static uint64_t charge = 2 * kGiB;
    static int asked = 0;
    h.rt->host_memory = [] { return std::optional(commit_limited_memory(20 * kGiB, charge)); };
    const uint64_t conversation = 3 * kGiB;
    CHECK(!h.rt->capture_admit(conversation, Floor::exact(4 * kGiB)));
    int holder = 0;
    LentMemory::get().set_holder([](void*, uint64_t bytes, basalt::core::LentAsk how) {
        ++asked;
        CHECK(how == basalt::core::LentAsk::Host && bytes > charge);
        LentMemory::get().sub(bytes - charge);
        charge = bytes;
    }, &holder);
    LentMemory::get().add(5 * kGiB);
    CHECK(h.rt->capture_admit(1 * kGiB, Floor::exact(4 * kGiB)) && asked == 0);   // it fits beside the lent memory
    CHECK(h.rt->capture_admit(conversation, Floor::exact(4 * kGiB)) && asked == 1);
    CHECK(charge == conversation + kGiB / 2 && LentMemory::get().bytes() == 3 * kGiB + kGiB / 2);
    CHECK(!h.rt->capture_admit(12 * kGiB, Floor::exact(4 * kGiB)) && asked == 1);   // all of it would not be enough: none goes
    LentMemory::get().clear_holder(&holder);
    LentMemory::get().sub(LentMemory::get().bytes());
}

// Unused blocks and the encoder's weights go back at once under the RAM guard, the weights also when no picture comes.
void given_back() {
    Harness h;
    CHECK(!h.rt->expire_image_weights());   // nothing held, nothing to look at again
    h.sess->weights = 100 << 20;
    h.rt->last_picture = Clock::now();
    CHECK(h.rt->expire_image_weights() && h.sess->weights != 0);
    *h.rt->last_picture -= std::chrono::seconds((int) Runtime::kImageWeightsIdle + 1);
    CHECK(!h.rt->expire_image_weights() && h.sess->weights == 0);
    h.sess->weights = 100 << 20;
    Alloc::set_growth({kBlock, 8, nullptr, nullptr});
    std::vector<basalt::core::CheckpointBytes> held(3);
    for (auto& b : held) b.resize(kBlock);
    held.clear();
    const size_t before = Alloc::reserved_bytes();
    CHECK(before >= 3 * kBlock);
    CHECK(h.rt->release_unused() == (100 << 20) + before - kBlock);
    CHECK(h.sess->weights == 0 && Alloc::reserved_bytes() == kBlock);   // one stays for the next save
    h.rt->grow_checks_ahead();
    CHECK(Alloc::reserved_bytes() == 2 * kBlock);
}

// Three parked conversations of three checkpoint blocks each and one for their state.
void park_three(Harness& h) {
    for (int c = 1; c <= 3; ++c) {
        basalt::core::SavedConversation image;
        image.live.ids.assign(100, c);
        image.live.state_a.resize(kBlock);
        for (int k = 1; k <= 3; ++k) {
            ConvCheckpoint p;
            p.ids.assign(10 * k, c);
            p.state_a.resize(kBlock);
            image.checkpoints.push_back(std::move(p));
        }
        CHECK(h.rt->conversations->put(std::move(image)));
    }
    CHECK(h.rt->conversations->size() == 3);
}

// The conversations that leave RAM give back the blocks their checkpoints were in: all but the one kept for the next save.
void conversations_give_their_blocks() {
    using basalt::platform::commit_limited_memory;
    Alloc::set_growth({kBlock, 16, nullptr, nullptr});
    (void) Alloc::release_free(0);
    CHECK(Alloc::reserved_bytes() == 0);
    {
        Harness h;
        park_three(h);
        CHECK(Alloc::reserved_bytes() == 12 * kBlock);
        h.rt->clear_conversation_cache();
        CHECK(h.rt->conversations->size() == 0 && Alloc::reserved_bytes() == kBlock);
    }
    // from here on the guard reads low: no machine has this much RAM
    basalt::platform::set_ram_reserve(1ull << 50);
    basalt::platform::start_ram_guard(1ull << 50);
    for (int i = 0; i < 100 && basalt::platform::ram_guard_level() == basalt::platform::RamLevel::Ok; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(basalt::platform::ram_guard_level() != basalt::platform::RamLevel::Ok);
    {
        Harness h;
        park_three(h);
        { const std::vector<ConvCheckpoint> spare = [] { std::vector<ConvCheckpoint> v; for (int i = 0; i < 4; ++i) v.push_back(checkpoint(1)); return v; }(); }
        CHECK(Alloc::reserved_bytes() == 16 * kBlock);
        // the unused blocks bring the RAM back: the conversations stay, also at the calls before the guard looks again
        h.rt->host_memory = [] { return std::optional(commit_limited_memory(1ull << 52, 1ull << 52)); };
        for (int i = 0; i < 3; ++i) {
            h.rt->shed_if_low();
            CHECK(h.rt->conversations->size() == 3 && Alloc::reserved_bytes() == 13 * kBlock);
        }
        // the RAM stays low: they go, and their blocks with them
        h.rt->host_memory = [] { return std::optional(commit_limited_memory(1ull << 30, 1ull << 52)); };
        basalt::core::CheckpointBytes writing;   // a block the disk writer still holds
        writing.resize(kBlock);
        h.rt->shed_if_low();
        CHECK(h.rt->conversations->size() == 0 && Alloc::reserved_bytes() == 2 * kBlock);
        basalt::core::CheckpointBytes().swap(writing);
        CHECK(Alloc::reserved_bytes() == 2 * kBlock);
        h.rt->shed_if_low();   // the same drop
        CHECK(Alloc::reserved_bytes() == kBlock);
    }
    basalt::platform::ram_guard_pause(true);
}

}  // namespace

int main() {
    room_for_a_checkpoint();
    parks_leave_the_promise();
    little_commit_charge();
    lent_memory_goes_first();
    given_back();
    conversations_give_their_blocks();
    std::printf("%s\n", g_fail == 0 ? "given_back_memory_test: PASS" : "given_back_memory_test: FAIL");
    return g_fail == 0 ? 0 : 1;
}
