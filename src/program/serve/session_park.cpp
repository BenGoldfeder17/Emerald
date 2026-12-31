// src/program/serve/session_park.cpp - the session server's idle conversations: which leave VRAM, and their way to the
// disk tier.
#include "park_checkpoints.hpp"
#include "park_due.hpp"
#include "session_runtime.hpp"

namespace basalt::program::serve {

size_t SessionRuntime::spill_to_disk(bool at_exit, size_t limit) {
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    size_t written = 0;
    bool stored_one = false;   // the last conversation asked for was stored or queued
    const auto alone = [](auto&& save) {   // memory refused for one conversation does not cost the ones after it
        if (!basalt::platform::with_host_memory(save))
            basalt::log::warn("basalt serve", "conversation cache: a conversation is not written to disk: %s", kHostRefused);
    };
    if (at_exit)
        while (conversations->size() > 0)
            alone([&] {
                // the oldest first: over its budget the disk tier drops what was written first
                basalt::core::SavedConversation s = conversations->take(0);
                if (disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.adapter)) return;
                disk.flush();   // each alone in the writer's queue, so none is lost to the ones ahead of it
                // its RAM is taken already: the queue's cap does not turn it away (0, no queue, still does)
                const uint64_t cap = disk_queue_cap();
                const uint64_t room = cap > 0 ? std::max<uint64_t>(cap, s.bytes()) : 0;
                if (disk.put(std::move(s), room)) ++written;
            });
    // At the engine's end only the RAM guard's floor: the image is held until it is written, and after that all of the
    // engine's memory is free. Between requests the usual one, a GiB above it.
    const auto floor = at_exit ? guard_park_floor() : basalt::core::ConversationFloor::combine(
        basalt::core::ConversationFloor::exact((uint64_t) o.conversation_cache_min_free_mib << 20), disk_floor);
    const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, uint64_t adapter) {
        if (at_exit) disk.flush();   // one image in RAM at a time
        const int64_t positions = (int64_t) ids.size();
        const uint64_t snapshot = session().running_bytes() + session().cells_bytes(positions) +
                                  ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey) +
                                  park_checkpoint_bytes(cks, false).image;
        const uint64_t cap = disk_queue_cap();
        const auto write_from_session = [&](bool* refused_out) {
            const auto t0 = Clock::now();
            std::string se;
            bool refused_before = false;
            const bool stored = write_streamed(ids, imgs, cks, adapter, guard_park_floor(),
                                               "disk write", se, true, nullptr, &refused_before);
            if (refused_out != nullptr) *refused_out = refused_before;
            if (stored) {
                stored_one = true;
                // between requests the caller goes on while one was written: only what it will not find to write again
                if (at_exit || disk_has(ids, imgs, cks, adapter)) ++written;
                if (!at_exit)
                    basalt::log::info("basalt serve", "conversation cache: %zu tokens to disk between requests "
                                      "(written from the session in %.0f ms)", ids.size(),
                                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
            return stored;
        };
        // Over the writer's queue cap, short on RAM, or --conversation-cache-park-mode stream: written from the
        // session, with no image of it in RAM; the writer's queue holds none of it, so its cap does not apply
        // (write_streamed asks the disk tier whether it takes it)
        const bool stream_tried = chosen_park_route(session().streams_cells(), snapshot > cap,
                                                    capture_admit(snapshot, floor)) ==
                                  basalt::program::serve::ParkRoute::Stream;
        if (stream_tried) {
            bool refused_before = false;
            const bool stored = write_from_session(&refused_before);
            if (stored || !basalt::program::serve::park_asks_other_route(stored, refused_before)) return;
            // refused before it began: the image route below is the one the routes of auto would have offered
        }
        if (!disk.fits(snapshot, cap)) return;   // no copy the writer drops
        if (!disk.takes(snapshot, cap)) return;   // nor one its queue refuses now (the next idle spell asks again)
        if (!admit_parking(snapshot, floor, "disk write", ids.size(), snapshot, /*shed=*/at_exit)) return;
        basalt::core::SavedConversation image;
        std::string se;
        if (!capture(image, ids, imgs, cks, adapter, se)) {
            basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", se.c_str());
            return;
        }
        if (basalt::program::serve::spill_streams_after_capture(
                park_mode_route(), session().streams_cells(), stream_tried, image.bytes(), cap)) {
            image = {};
            write_from_session(nullptr);
            return;
        }
        if (disk.put(std::move(image), cap)) ++written, stored_one = true;
    };
    // Idle conversations over the budget push one another out of the folder.  Each is written once after its turn, so
    // that they do not take turns for as long as the engine is idle; one the writer thread failed to write may go again.
    bool refused = false;
    const auto once = [&](SpillNote& note, double since, auto&& save) {
        const size_t failed = disk.stats().dropped;
        if (!at_exit && note.since == since && note.failed == failed) return;
        stored_one = false;
        save();
        if (stored_one) note = {since, failed};
        else refused = true;
    };
    const RestoreActive restore_active{*this};
    const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
    // The solo conversation (-1) and the slots', the one used last at the end: over the budget what was written first
    // leaves the folder.  Found one by one, since a list would ask for memory that may be refused here.
    const auto idle_since = [&](int b) { return b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy; };
    const auto is_idle = [&](int b) {
        if (b < 0) return live_ok && !live.empty() && !slot0_cached;
        const BSlot& sl = bs[(size_t) b];
        return sl.cached && !sl.active && !sl.partial;
    };
    std::pair<double, int> asked{-1, -1};
    while (written < limit) {
        std::optional<std::pair<double, int>> next;
        for (int b = -1; b < (int) bs.size(); ++b)
            if (const std::pair<double, int> at{idle_since(b), b}; is_idle(b) && at > asked && (!next || at < *next)) next = at;
        if (!next) break;
        asked = *next;
        const int b = asked.second;
        const bool behind = !at_exit && disk.queued_bytes() > 0;
        refused = false;
        alone([&] {
            const auto save = [&](SpillNote& note, const auto& ids, const auto& imgs, const auto& cks, uint64_t adapter) {
                if (disk_has(ids, imgs, cks, adapter)) return;
                once(note, asked.first, [&] {
                    set_active(std::max(b, 0));
                    spill(ids, imgs, cks, adapter);
                });
            };
            if (b < 0) return save(solo_spilled, live, live_imgs, checks, adapter_cached);
            BSlot& sl = bs[(size_t) b];
            std::optional<TurnsAside<ConvCheckpoint>> spare;   // (slot 0's went along before, from the solo chain)
            if (b > 0) spare.emplace(sl.checks);
            save(sl.spilled, sl.ids, sl.imgs, sl.checks, sl.adapter);
        });
        // It may only lack the room of the one being written.  The ones used later wait for it: written now, they would
        // leave the folder again when it is asked once more.
        if (behind && refused) break;
    }
    if (at_exit) disk.flush();
    // the disk tier's figures leave the engine on report_conversations()'s line and nowhere else: a conversation
    // this wrote from the session is otherwise counted in the store and absent from every figure outside it.
    if (written > 0) (void) basalt::platform::with_host_memory([&] { report_conversations(); });
    return written;
}

// Idle sessions holding elastic KV past their start base, oldest-idle first (batch slot >= 0, or -1 for solo).
std::vector<std::pair<double, int>> SessionRuntime::idle_slots(int exclude_session, bool any) const {
    std::vector<std::pair<double, int>> idle;
    const double now = busy_now();
    auto holds = [&](int idx, double since) {
        return idx != exclude_session && (any || now - since >= kParkAfterBusy) &&
               sessions_[(size_t) idx]->kv_above_base();
    };
    const bool solo = solo_out != nullptr ? solo_out->live_ok && !solo_out->live.empty()
                                          : !solo_busy && live_ok && !live.empty();
    for (int b = 0; b < (int) bs.size(); ++b) {
        const BSlot& sl = bs[(size_t) b];
        if (b == 0 && slot0_solo() && !sl.cached && (solo || solo_busy)) continue;
        if (!sl.active && !sl.partial && b != park_keep && holds(b, sl.idle_busy))
            idle.emplace_back(sl.idle_busy, b);
    }
    if (solo && !(slot0_solo() && !bs.empty() && (bs[0].cached || bs[0].active || park_keep == 0)) &&
        holds(0, solo_idle_busy))
        idle.emplace_back(solo_idle_busy, -1);
    std::sort(idle.begin(), idle.end());
    return idle;
}

// The earliest conversation that could be parked but is not ripe yet: the `kParkAfterBusy` grace still running on
// the least-idle candidate.  0 when something is ripe and `park_idle_engine` would not take it (the tiers refused
// it, or its KV is no more than its base), which is no reason to keep the idle wait open.
double SessionRuntime::next_park_due() const {
    return park_due_after(idle_slots(-1, /*any=*/true), busy_now(), kParkAfterBusy);
}

bool SessionRuntime::put_parked_slot(basalt::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                                     std::vector<ConvCheckpoint>& cks, bool merge_solo, size_t keep, size_t& bytes,
                                     basalt::core::ConversationCache::LockFigures* lock) {
    const bool put = basalt::platform::with_host_memory([&] {
        image.checkpoints = std::move(cks);
        if (merge_solo) {
            merge_prefix_checkpoints(
                solo_checks(), image.checkpoints, ids, imgs,
                [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                [](const int32_t* a, size_t n_ids, const int32_t* d) {
                    return basalt::core::conversation_ids_equal(a, n_ids, d);
                });
        }
        bytes = image.bytes();
        const auto figures = conversations->put_slot(std::move(image), keep);
        if (lock) *lock = figures;
    });
    if (put || image.live.ids.empty()) return true;   // (the tier took the image and was refused something after that)
    cks = std::move(image.checkpoints);
    // (what the solo chain had handed over by then goes with the slot's)
    if (merge_solo) std::erase_if(solo_checks(), [](const ConvCheckpoint& c) { return c.ids.empty(); });
    return false;
}

// Move an idle elastic-KV session's conversation out of VRAM (to RAM, or disk if already stored) and trim its KV to base.
bool SessionRuntime::park_idle_slot(int b) {
    ckd_finish();
    const int idx = b >= 0 ? b : 0;
    const RestoreActive restore_active{*this};
    set_active(idx);

    std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : solo_out != nullptr ? solo_out->live : live;
    std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : solo_out != nullptr ? solo_out->live_imgs : live_imgs;
    std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : solo_out != nullptr ? solo_out->checks : checks;
    std::optional<TurnsAside<ConvCheckpoint>> spare;   // keep spare turn ends if parking is refused; drop once committed
    if (b > 0) (void) basalt::platform::with_host_memory([&] { spare.emplace(cks); });
    const uint64_t adapter = b >= 0 ? bs[(size_t) b].adapter : solo_out != nullptr ? solo_out->adapter : adapter_cached;
    const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
    const auto t0 = Clock::now();

    const bool has_conv = b >= 0 ? (bs[(size_t) b].cached && !ids.empty()) : !ids.empty();
    const int64_t positions = has_conv ? (int64_t) ids.size() : 0;
    const size_t cell_est = has_conv ? (session().running_bytes() + session().cells_bytes(positions) +
                            ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey)) : 0;
    const auto floor = basalt::core::ConversationFloor::combine(
        untiered_park_floor(), disk.enabled() ? disk_floor : basalt::core::ConversationFloor{});
    const bool keep = has_conv && (o.conversation_cache_min_tokens <= 0 || positions >= o.conversation_cache_min_tokens);
    const bool disk_can_stream = disk.enabled() && positions >= disk_min_floor() && session().streams_cells();
    // --conversation-cache-park-mode stream: the disk tier takes the park when it can stream this conversation, so no
    // RAM is asked for its image first. An idle slot's park is outside the RAM tier's byte budget, so only the mode
    // keeps it out of RAM here.
    const bool stream_park = basalt::program::serve::idle_slot_prefers_stream(park_mode_route(), disk_can_stream);
    const bool merge_solo = b == 0 && slot0_solo() && solo_adapter() == adapter;
    basalt::core::Admission ram_why;
    size_t bytes = 0;
    enum class RamPark { Refused, Stored, Abort };
    auto park_to_ram = [&]() -> RamPark {
        if (!keep || !conversations->enabled()) return RamPark::Refused;
        const size_t wc = park_warm_credit(positions, active_slot());
        bool fits = slot_park_fits(cell_est, cks, merge_solo, wc) &&
                    capture_admit(cell_est - std::min(cell_est, wc) + park_prefault_inflight_bytes(), floor, &ram_why);
        if (!fits) {
            shed_park_pool();
            fits = slot_park_fits(cell_est, cks, merge_solo) &&
                   capture_admit_shedding(cell_est + park_prefault_inflight_bytes(), floor, &ram_why);
        }
        if (!fits) return RamPark::Refused;
        const auto no_memory = [&] {
            basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM: allocation failed", who.c_str());
            return RamPark::Abort;
        };
        const auto take = [&]() -> RamPark {
            basalt::core::SavedConversation image;
            const std::vector<ConvCheckpoint> none;
            std::string se;
            if (!capture(image, ids, imgs, none, adapter, se)) {
                basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
                return RamPark::Abort;
            }
            if (const auto after = basalt::core::host_admission(true, 0, host_memory(), 0, floor); !after) {
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %s below the %llu MiB floor "
                                  "after its capture", who.c_str(), after.commit ? "commit charge (RAM plus page file)" : "RAM",
                                  (unsigned long long) (after.floor >> 20));
                return RamPark::Abort;
            }
            if (!slot_park_fits(image.bytes(), cks, merge_solo)) return RamPark::Refused;
            if (!put_parked_slot(image, ids, imgs, cks, merge_solo, std::max<size_t>(bs.size(), 1), bytes)) return no_memory();
            // `cks` now belongs to the parked image; clear `spare` before anything else can fail so ~TurnsAside won't re-insert
            if (spare) spare->turns.clear();
            (void) basalt::platform::with_host_memory([&] { (void) hand_spilled(); });
            // the park's evictions and sheds freed host memory the allocator holds; hand it to the OS once
            // for the round, so an idle engine's RSS follows the parked set down without waiting for the
            // RAM guard's shed to notice (#2568)
            release_park_heap();
            return RamPark::Stored;
        };
        RamPark r = RamPark::Abort;
        return basalt::platform::with_host_memory([&] { r = take(); }) ? r : no_memory();
    };
    bool to_ram = false;
    if (!stream_park) {
        const RamPark r = park_to_ram();
        if (r == RamPark::Abort) return false;
        to_ram = r == RamPark::Stored;
    }
    double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
    const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
    bool on_disk = keep && !to_ram && disk.enabled() && positions >= disk_min_floor() &&
                   disk_has(ids, imgs, cks, adapter);
    // RAM does not admit its image: the disk tier takes it from the session
    bool written = false;
    size_t written_bytes = 0;
    // Why the disk tier was never asked for it. Said with the RAM figure: without it a conversation that stayed
    // because its model copies its cells, or one under the tier's token floor, reads as a shortage of RAM.
    std::string why_disk;
    if (keep && !to_ram && !on_disk) {
        if (!disk.enabled()) why_disk = "there is no disk tier";
        else if (positions < disk_min_floor()) why_disk = "its conversation is below the disk tier's token floor";
        else if (!session().streams_cells())
            why_disk = "this model copies its cells rather than writing them a piece at a time";
    }
    if (keep && !to_ram && !on_disk && disk_can_stream) {
        std::string se;
        written_bytes = least_written(positions);
        bool refused_before = false;
        written = write_streamed(ids, imgs, cks, adapter, guard_park_floor(), "disk write", se,
                                 noted != since, nullptr, &refused_before);
        on_disk = written;
        if (!written && why_disk.empty()) why_disk = se.empty() ? "the disk tier would not take it" : se;
        if (basalt::program::serve::idle_slot_asks_ram_after_stream(stream_park, written, refused_before)) {
            // refused before it began: the RAM tier is asked for the image it would have held had the park not been
            // routed through the session, which is the park auto would have made
            const RamPark r = park_to_ram();
            if (r == RamPark::Abort) return false;
            to_ram = r == RamPark::Stored;
        }
    }
    if (!to_ram && !on_disk && keep) {
        if (noted != since) {
            const uint64_t shown_floor = ram_why.floor > 0 ? ram_why.floor : floor.host;
            if (why_disk.empty())
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor", who.c_str(), cell_est >> 20, (unsigned long long) (shown_floor >> 20));
            else
                basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                  "the %llu MiB floor, and the disk tier does not keep it: %s", who.c_str(),
                                  cell_est >> 20, (unsigned long long) (shown_floor >> 20), why_disk.c_str());
        }
        noted = since;
        return false;
    }

    if (b >= 0) bs[(size_t) b].cached = false;
    else if (solo_out != nullptr) solo_out->live_ok = false;
    else live_ok = false;
    if (spare) spare->turns.clear();
    ids.clear();
    imgs.clear();
    cks.clear();
    if (b == 0 && slot0_solo()) clear_solo_book();

    const int64_t freed = session().trim_kv(0);
    char where[96];
    if (!has_conv) std::snprintf(where, sizeof where, "uncached");
    else if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB, %llu MiB of the tier page-locked)",
                                   (double) bytes / 1048576.0, (unsigned long long) (conversations->locked_bytes() >> 20));
    else if (written) std::snprintf(where, sizeof where, "to disk from the session (%.0f MiB)", (double) written_bytes / 1048576.0);
    else if (on_disk) std::snprintf(where, sizeof where, "kept on disk only");
    else std::snprintf(where, sizeof where, "dropped, below the %d token minimum", o.conversation_cache_min_tokens);
    basalt::log::info("basalt serve", "%s's idle conversation, %lld tokens, %s in %.0f ms: %lld KV cells back",
                      who.c_str(), (long long) positions, where,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) freed);
    if (to_ram || written) report_conversations();   // the tier's figures leave the engine only on this line
    return freed > 0;
}

void SessionRuntime::park_idle_for(int exclude_session, int64_t kv_need) {
    if (kv_need <= 0) return;
    while (true) {
        const int64_t ceil = sessions_[(size_t) exclude_session]->kv_ceiling();
        if (ceil < 0 || kv_need <= ceil) break;
        // no grace here: this runs only once the ceiling is already short of what the request needs, so an idle conversation
        // goes rather than the request being refused; the cells it frees cannot come from anywhere else
        const auto cand = idle_slots(exclude_session, /*any=*/true);
        bool parked = false;
        for (const auto& it : cand) {
            if (park_idle_slot(it.second)) {
                kv_ceiling_note();
                parked = true;
                break;
            }
        }
        if (!parked) break;
    }
}

bool SessionRuntime::park_idle_engine(std::string&) {
    const auto cand = idle_slots(-1, /*any=*/false);
    if (cand.empty()) return false;
    const auto slots_now = [&]() -> int64_t {
        const auto cards = sessions_[0]->experts_by_card();
        return cards.empty() ? -1 : cards[0].slots;
    };
    const int64_t before = slots_now();
    for (const auto& it : cand) {
        if (park_idle_slot(it.second)) {
            const int64_t after = slots_now();
            if (before >= 0 && after >= 0)
                basalt::log::info("basalt serve", "idle: the expert cache %lld -> %lld slots",
                                  (long long) before, (long long) after);
            kv_ceiling_note();
            return true;
        }
    }
    return false;
}

void SessionRuntime::kv_ceiling_note() {
    const int64_t n = sessions_[0]->kv_ceiling();
    if (n < 0 || n == kv_ceiling_sent_) return;
    kv_ceiling_sent_ = n;
    std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
    std::fflush(stdout);
}

LookupCounts SessionRuntime::lookup_counts() {
    const basalt::model::ModelSession::ExpertCounts c = sessions_[0]->expert_counts();
    return {c.hits, c.lookups, c.offloaded, c.files, c.peer};
}

}  // namespace basalt::program::serve
