// tests/program/resume_yield_test.cpp - a preempted slot's resume offer (CPU only): pool_back's force-yield parks no
// idle conversation when the pool already backs the positions, parks eligible idle conversations one at a time until
// the back fits, next_batch_window offers the pool to a younger swapped slot even when an older one cannot fit, and a
// swapped slot that cannot resume ends its request with `room` after its grace instead of spinning silently. A drained
// batch resets that grace so the next swapped batch gets its own and a pending PFREE inside it can still free room.
// A reply that runs is offered the room a model keeps for a next prompt once no idle conversation is left; an admission is not.
// While another request reads its prompt no reply without room ends, swapped or not, and a round without work is short.
#include "session_runtime.hpp"

#include <chrono>
#include <cstdio>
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

struct Shared {
    int parks = 0;
    int kv_back_calls = 0;
    int room_take_calls = 0;
    int parks_needed = 0;
    int small_limit = 0;   // >0: kv_back fits only up to this many positions
    int last_limit = 0;    // >0: kv_back_last fits up to this many
    int last_calls = 0;
    int parks_at_last = 0;
    int windows = 0;
    bool no_windows = false;   // a window fails: the round ends once every slot has asked for its room
    std::vector<int> restore_calls;
};

struct FakeSession final : basalt::model::ModelSession {
    Shared* sh = nullptr;
    int slot = 0;

    FakeSession(Shared* s, int b) : sh(s), slot(b) {}
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override {
        ++sh->windows;
        return sh->no_windows ? basalt::model::Result{basalt::model::Status::Error, "a window that fails"} : basalt::model::Result{};
    }
    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState&) override { return {}; }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>&, int64_t) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result kv_back(int64_t positions) override {
        ++sh->kv_back_calls;
        if (sh->small_limit > 0)
            return positions <= sh->small_limit ? basalt::model::Result{}
                                                : basalt::model::Result{basalt::model::Status::Refused, "no room"};
        return sh->parks >= sh->parks_needed ? basalt::model::Result{}
                                            : basalt::model::Result{basalt::model::Status::Refused, "no room"};
    }
    basalt::model::Result kv_back_last(int64_t positions) override {
        ++sh->last_calls;
        sh->parks_at_last = sh->parks;
        return positions <= sh->last_limit ? basalt::model::Result{} : ModelSession::kv_back_last(positions);
    }
    void kv_trim(int64_t positions) override {
        if (positions == 0) ++sh->parks;
    }
    void kv_room_take() override { ++sh->room_take_calls; }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override {
        sh->restore_calls.push_back(slot);
        return {basalt::model::Status::Error, "test seam: stop before the device copy"};
    }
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
    std::unique_ptr<SessionRuntime> rt;
    std::shared_ptr<Shared> sh = std::make_shared<Shared>();

    /// `windows`: the slots can run windows of 1 row, else a round that reaches one is outside this harness.
    explicit Harness(int slots, bool windows = false) {
        opts.batch = slots;
        opts.max_context = 4096;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_slots = 0;
        opts.conversation_cache_min_tokens = 1000;   // keep=false: park drops without touching the RAM/disk tier
        opts.conversation_idle_seconds = 1;
        opts.suffix_draft = 0;
        auto model = std::make_unique<FakeModel>();
        model->d.n_vocab = 64, model->d.n_embd = 4;
        started.model = std::move(model);
        for (int b = 0; b < slots; ++b)
            started.sessions.push_back(std::make_unique<FakeSession>(sh.get(), b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
        if (windows) CHECK(rt->init_before_input() == 0);
    }

    void idle(int b) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = false;
        sl.swapped = false;
        sl.cached = true;
        sl.partial = false;
        sl.ids = {1, 2};
        sl.idle_busy = -20.0;
        sl.idle_wall = Clock::now() - std::chrono::seconds(20);
    }

    void running(int b, int64_t p) {
        swapped(b, p);
        rt->bs[(size_t) b].swapped = false;
        rt->bs[(size_t) b].x = 9;
        rt->bs[(size_t) b].max_new = 100;
    }

    void swapped(int b, int64_t p) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = true;
        sl.swapped = true;
        sl.p = p;
        sl.ids.assign((size_t) p, 1);
        sl.t0 = Clock::now() - std::chrono::seconds(30 - b);
    }
};

void test_force_yield_no_idle_when_the_back_already_fits() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->room_take_calls == 0);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_force_yield_parks_one_when_one_is_enough() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.rt->bs[2].idle_busy = -10.0;   // slot 1 is the older idle conversation
    h.sh->parks_needed = 1;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 1);
    CHECK(h.sh->kv_back_calls == 2);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached);
    CHECK(h.rt->bs[2].cached);
}

void test_force_yield_parks_two_when_two_are_needed() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 2;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 2);
    CHECK(h.sh->kv_back_calls == 3);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached && !h.rt->bs[2].cached);
}

void test_normal_back_does_not_force_idle_when_experts_want_no_room() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;   // kv_back fits; FakeSession::kv_room_wanted stays 0
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/false);
    CHECK(r.ok());
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit() {
    Harness h(2);
    h.swapped(0, 1000);   // cannot fit
    h.swapped(1, 100);    // smaller: the pool can back it
    h.sh->small_limit = 500;
    const bool ok = h.rt->next_batch_window();
    CHECK(ok);
    CHECK(h.sh->restore_calls == std::vector<int>{1});   // slot 1 was offered the pool; slot 0 was refused
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // both wait through the bounded grace
    CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);   // grace over: the escape ends the newest
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // slot 0 keeps waiting
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);  // slot 1 could not restore: its request ended with `room`
}

void test_swapped_slot_that_cannot_resume_ends_instead_of_spinning() {
    Harness h(1);
    h.swapped(0, 1000);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);   // bounded grace first, not an immediate `room`
    CHECK(h.sh->restore_calls.empty());                  // the pool refused before the device copy
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[0].active);
    CHECK(!h.rt->bs[0].swapped);
    CHECK(h.rt->pool_waiting() == 0);
}

void test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());                     // the first batch starts its grace
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());                     // expired grace: newest slot ends with `room` first
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);   // same batch keeps the expired timer for the cascade
    CHECK(h.rt->next_batch_window());                     // the remaining slot ends with `room` without another grace
    CHECK(!h.rt->bs[0].active && !h.rt->bs[0].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() == 0);   // the drained batch leaves no stale timer
    // New batch on the same runtime, already swapped, with a fresh partial holder and a transient PFREE inside its grace.
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;
    h.rt->bs[2].partial_owner = owner;
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // fresh grace, not the previous batch's expired timer
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // the release inside the fresh grace re-offers both slots
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

void test_release_inside_the_grace_offers_the_swapped_slots_again() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;   // a held partial read the pool cannot offer yet
    h.rt->bs[2].partial_owner = owner;
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.sh->restore_calls == std::vector<int>{1});
    // The request that held the partial leaves and its cells free enough room inside the grace.
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));   // both were offered the pool again, not ended with `room`
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

// A long read preempted three slots, and two of their requests are cancelled more than the grace apart. Each stop runs a round
// between two chunks; the third request waits for the read's end all the same, and has a grace of its own after it.
void test_a_read_in_progress_ends_no_swapped_slot() {
    Harness h(4);
    for (int b = 0; b < 3; ++b) h.swapped(b, 1000);
    h.sh->small_limit = 500;
    const auto long_ago = [] { return Clock::now() - std::chrono::seconds(10); };
    h.rt->swapped_room_since_ = long_ago();              // a grace that ran out before the read began
    {
        const SessionRuntime::InRead in_read(*h.rt);
        h.rt->bs[1].stop = true;
        CHECK(h.rt->next_batch_window());
        CHECK(!h.rt->bs[1].active && h.rt->bs[0].active && h.rt->bs[2].active);
        CHECK(h.rt->swapped_room_since_.time_since_epoch().count() == 0);   // no grace runs during the read
        h.rt->bs[2].stop = true;
        CHECK(h.rt->next_batch_window());
        CHECK(!h.rt->bs[2].active && h.rt->bs[0].active && h.rt->bs[0].swapped);
    }
    CHECK(h.rt->next_batch_window());                     // after the read: a fresh grace, not `room` at once
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);
    h.rt->swapped_room_since_ = long_ago();
    CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[0].active);
}

// The same for a reply that still has its cells and is refused the next ones between two parts of the read: it came first.
void test_a_read_in_progress_ends_no_reply_without_room() {
    Harness h(3);
    h.running(0, 1000);
    h.running(1, 1000);
    h.sh->small_limit = 500;
    {
        const SessionRuntime::InRead in_read(*h.rt);
        for (int i = 0; i < 3; ++i) CHECK(h.rt->next_batch_window());
        CHECK(h.rt->bs[0].active && h.rt->bs[1].active);
        h.rt->bs[1].stop = true;                          // a stop needs no room
        CHECK(h.rt->next_batch_window());
        CHECK(h.rt->bs[0].active && !h.rt->bs[1].active);
        CHECK(h.rt->pool_waiting() == 1);
    }
    CHECK(h.rt->next_batch_window());                     // no read is under way and nothing can give room: as before
    CHECK(!h.rt->bs[0].active);
}

void test_the_last_room_goes_to_a_running_reply_after_the_idle_ones() {
    Harness h(3);
    h.running(0, 1000);
    h.idle(1);
    h.sh->parks_needed = 100;                             // kv_back alone never fits
    h.sh->last_limit = 2000;
    CHECK(h.rt->pool_back(0, 1001, true).status == basalt::model::Status::Refused);
    CHECK(h.sh->last_calls == 0 && h.sh->parks == 1);     // a plain back moves the idle one out and asks for no more
    h.idle(1);
    CHECK(h.rt->pool_back(0, 1001, true, false, /*last_resort=*/true).ok());
    CHECK(h.sh->last_calls == 1 && h.sh->parks == 2 && h.sh->parks_at_last == 2);   // the idle one leaves first
    const auto r = h.rt->pool_back(0, 3000, true, false, true);
    CHECK(r.status == basalt::model::Status::Refused && r.message == "no room");   // the refusal keeps its reason
    h.sh->last_calls = 0;
    CHECK(h.rt->pool_admit(2, 100).status == basalt::model::Status::Refused);
    CHECK(h.sh->last_calls == 0);                         // an admission waits, as before
}

void test_the_last_room_brings_a_swapped_slot_back() {
    Harness h(2);
    h.swapped(0, 1000);
    h.sh->parks_needed = 100;
    h.sh->last_limit = 2000;
    {   // the room a prompt being read may still need is not offered to a whole conversation
        const SessionRuntime::InRead in_read(*h.rt);
        CHECK(h.rt->next_batch_window());
        CHECK(h.sh->last_calls == 0 && h.sh->restore_calls.empty() && h.rt->bs[0].active);
    }
    CHECK(h.rt->next_batch_window());
    CHECK(h.sh->restore_calls == std::vector<int>{0});
}

// Between two parts of a read a refused reply takes it as well, and the newer one is not swapped out for it.
void test_the_last_room_comes_before_a_preemption() {
    Harness h(2, true);
    h.running(0, 1000);
    h.running(1, 100);
    h.sh->no_windows = true;
    h.sh->parks_needed = 100;
    h.sh->last_limit = 2000;
    const SessionRuntime::InRead in_read(*h.rt);
    CHECK(!h.rt->next_batch_window());
    CHECK(h.sh->windows == 1);
    CHECK(h.rt->preempted_total_ == 0 && h.sh->last_calls == 2);
}

// A stopped reply ends without asking for its next cells: no idle conversation leaves VRAM for it, no newer reply is swapped out,
// and the room kept for a next prompt stays.
void test_a_stopped_reply_asks_for_no_room() {
    for (const int slots : {1, 2}) {
        Harness h(3, true);
        for (int b = 0; b < slots; ++b) h.running(b, 1000 - 900 * b);
        h.idle(2);
        h.rt->bs[0].stop = true;
        h.sh->no_windows = true;
        h.sh->small_limit = 500;                          // the newer one has its room, the stopped one has not
        h.sh->last_limit = 2000;
        CHECK(h.rt->next_batch_window() == (slots == 1));
        CHECK(!h.rt->bs[0].active && h.rt->bs[1].active == (slots == 2) && !h.rt->bs[1].swapped);
        CHECK(h.rt->preempted_total_ == 0 && h.rt->bs[2].cached && h.sh->parks == 0 && h.sh->last_calls == 0);
        CHECK(h.sh->windows == slots - 1);
    }
    // its room serves the other reply in the same round
    Harness h(2, true);
    h.running(0, 1000);
    h.running(1, 1000);
    h.rt->bs[1].stop = true;
    h.sh->no_windows = true;
    h.sh->parks_needed = 1;
    CHECK(!h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && !h.rt->bs[1].active && h.sh->windows == 1);
    CHECK(h.rt->preempted_total_ == 0 && h.sh->parks == 1 && h.sh->last_calls == 0);
}

// A read that gave way holds cells nobody may move out. Before a reply ends for want of room that part becomes an idle conversation.
void test_a_paused_read_gives_its_room_before_a_reply_ends() {
    for (const bool swapped : {false, true}) {
        Harness h(3, true);
        const auto paused = [&] {
            h.idle(1);
            h.rt->bs[1].partial = true;
            h.rt->bs[1].partial_prompt.assign(200, 1);
        };
        if (swapped) h.swapped(0, 1000);
        else h.running(0, 1000);
        paused();
        h.sh->no_windows = true;
        h.sh->parks_needed = 1;                           // its cells are what is missing
        h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
        CHECK(h.rt->next_batch_window());
        CHECK(h.rt->bs[0].active && !h.rt->bs[1].partial && !h.rt->round_stalled());
        (void) h.rt->next_batch_window();
        CHECK((swapped || h.sh->parks == 1) && !h.rt->bs[1].cached);   // (this harness restores no cells: a swapped one ends after its offer)
        CHECK(swapped ? h.sh->restore_calls == std::vector<int>{0} : h.rt->bs[0].active && h.sh->windows == 1);
    }
    Harness h(3, true);                                   // beside a read that is under way it keeps its part, and the reply waits
    h.running(0, 1000);
    h.idle(1);
    h.rt->bs[1].partial = true;
    h.sh->parks_needed = 100;
    {
        const SessionRuntime::InRead in_read(*h.rt);
        CHECK(h.rt->next_batch_window());
        CHECK(h.rt->bs[0].active && h.rt->bs[1].partial);
    }
    for (int i = 0; i < 2; ++i) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[0].active);                           // that part was not enough either: it ends, as before
}

// The grace is a wait, not two seconds of asking without a pause.
void test_the_grace_does_not_spin() {
    Harness h(1);
    h.swapped(0, 1000);
    h.sh->small_limit = 500;
    const auto until = Clock::now() + std::chrono::milliseconds(60);
    int rounds = 0;
    for (; Clock::now() < until; ++rounds) CHECK(h.rt->next_batch_window());
    CHECK(rounds >= 1 && rounds <= 20);
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);
}

}  // namespace

int main() {
    test_force_yield_no_idle_when_the_back_already_fits();
    test_force_yield_parks_one_when_one_is_enough();
    test_force_yield_parks_two_when_two_are_needed();
    test_normal_back_does_not_force_idle_when_experts_want_no_room();
    test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit();
    test_swapped_slot_that_cannot_resume_ends_instead_of_spinning();
    test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains();
    test_release_inside_the_grace_offers_the_swapped_slots_again();
    test_a_read_in_progress_ends_no_swapped_slot();
    test_a_read_in_progress_ends_no_reply_without_room();
    test_the_last_room_goes_to_a_running_reply_after_the_idle_ones();
    test_the_last_room_brings_a_swapped_slot_back();
    test_the_last_room_comes_before_a_preemption();
    test_a_stopped_reply_asks_for_no_room();
    test_a_paused_read_gives_its_room_before_a_reply_ends();
    test_the_grace_does_not_spin();
    if (g_fail) return 1;
    std::printf("resume_yield_test: ok\n");
    return 0;
}
