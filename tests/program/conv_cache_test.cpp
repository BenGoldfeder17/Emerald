// tests/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (src/program/serve): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim;
//   6. a pool shared by every chain: sized by its bytes, never past what the chains can hold, and its victim the least
//      recently used checkpoint across the chains, a chain's root only when nothing else is left.
#include "basalt/core/conversation_memory.hpp"
#include "basalt/program/conv_cache.hpp"
#include "program/serve/park_checkpoints.hpp"
#include "program/serve/prompt_parts.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::conv_cache::pool_checkpoints;
using basalt::program::conv_cache::pool_most;
using basalt::program::conv_cache::pool_victim;
using basalt::program::conv_cache::pool_only_fits_roots;
using basalt::program::conv_cache::slot_checkpoints;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int run_conv_cache_test() {
    std::printf("conv_cache_test\n");
    {
        using namespace basalt::core;
        using basalt::program::serve::can_handoff_checkpoints;
        using basalt::program::serve::handoff_checkpoints;
        using basalt::program::serve::park_checkpoint_bytes;
        using basalt::program::serve::put_ram_image;
        std::vector<ConversationCheckpoint> checks(2);
        checks.reserve(8);
        checks[0].source = ConversationCheckpoint::kRoot;
        checks[0].ids = {7};
        checks[0].state_a.assign(1024, 1);
        checks[1].ids = {7, 8};
        checks[1].state_a.assign(1024, 2);
        checks[1].used = 42;
        checks[1].anchor = true;
        check(can_handoff_checkpoints(checks, 0) && !can_handoff_checkpoints(checks, 1),
              "only a full switch may hand off the chain");
        const auto* root = checks[0].state_a.data();
        const auto* turn = checks[1].state_a.data();
        SavedConversation copied;
        copied.checkpoints = checks;
        const auto moved = park_checkpoint_bytes(checks, true);
        const auto copy = park_checkpoint_bytes(checks, false);
        const size_t entries = checks.size() * sizeof(ConversationCheckpoint);
        const size_t payload = checks[0].bytes() + checks[1].bytes();
        check(moved.image == copied.bytes() && moved.allocation == entries,
              "handoff charges the full image but allocates only the checkpoint entries");
        check(copy.image == payload && copy.allocation == payload, "copy keeps its payload estimate");
        constexpr size_t floor = 4096, capture = 1024;
        const size_t free_ram = floor + capture + entries;
        check(conversation_memory_admit(free_ram, capture + moved.allocation, floor) &&
              !conversation_memory_admit(free_ram - 1, capture + moved.allocation, floor) &&
              !conversation_memory_admit(free_ram, capture + copy.allocation, floor),
              "an exact RAM fit admits a handoff without another copy of the payload");
        {
            auto with_stride = checks;
            with_stride[1].source = ConversationCheckpoint::kPeriodic;
            basalt::program::serve::StridesAside<ConversationCheckpoint> aside(with_stride);
            const auto root_only = park_checkpoint_bytes(with_stride, true);
            const auto stride = park_checkpoint_bytes(aside.strides, true);
            check(root_only.image + stride.image == moved.image && root_only.allocation + stride.allocation == entries &&
                  root_only.allocation == sizeof(ConversationCheckpoint),
                  "optional strides add their payload to the image and only their entries to fresh RAM");
        }
        ConversationCache cache(copied.bytes(), 1);
        size_t bytes = 0;
        check(!put_ram_image(cache, {}, 1, &checks, bytes) && cache.size() == 0 && checks.size() == 2 &&
              checks[0].state_a.data() == root && checks[1].state_a.data() == turn,
              "a held byte over budget returns both buffers to the live chain");
        check(put_ram_image(cache, {}, 0, &checks, bytes) && checks.empty() &&
              bytes == copied.bytes() && bytes == cache.bytes(),
              "the park fits the copy budget despite spare live chain capacity");
        const auto match = cache.best(std::vector<int32_t>{7, 8, 9}, {}, 0);
        check(!match.live && match.tokens == 2, "a parked turn still matches its continuation");
        if (cache.size()) {
            auto image = cache.take(0);
            checks = std::move(image.checkpoints);
            check(checks.size() == 2 && checks[0].source == ConversationCheckpoint::kRoot &&
                  checks[0].state_a.data() == root && checks[1].state_a.data() == turn &&
                  checks[1].state_a == copied.checkpoints[1].state_a && checks[1].used == 42 && checks[1].anchor,
                  "restore keeps both allocations in order with their stamps and anchor");
            ConversationCache untiered(0, 0);
            SavedConversation slot;
            handoff_checkpoints(checks, slot.checkpoints);
            untiered.put_slot(std::move(slot), 1);
            const auto saved = untiered.take(0);
            check(checks.empty() && saved.checkpoints.size() == 2 && saved.checkpoints[1].state_a.data() == turn,
                  "the single untiered park takes the same buffers");
        }
        auto& chain = copied.checkpoints;
        chain[1].stage_parts.emplace_back();
        check(!can_handoff_checkpoints(chain, 0), "a split state stays on the copy path");
        chain.resize(1);
        chain[0].ids.reserve(32);
        check(!can_handoff_checkpoints(chain, 0), "a buffer with spare capacity stays on the copy path");
    }
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {
        const uint64_t mib = 1ull << 20;
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 64) == 31, "a 4 GiB pool of 128 MiB checkpoints: 32 fit, one for the save");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 0) == 6, "one chain: never past --prompt-cache");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 1) == 9, "one slot: the solo chain and slot 0's three, no chain set aside");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 2) == 18, "two slots: two chains of --prompt-cache, three per slot");
        check(slot_checkpoints(1) == 3 && slot_checkpoints(6) == 6 && slot_checkpoints(12) == 12,
              "a slot keeps at least three checkpoints, and up to --prompt-cache");
        check(pool_most(6, 0) == 6 && pool_most(6, 1) == 9 && pool_most(6, 2) == 18 && pool_most(0, 1) == 0,
              "the chains' limit: more slots never hold fewer, and a slot's longer chain does not raise it");
        check(pool_checkpoints(200 * mib, 128 * mib, 6, 8) == 0, "a pool of fewer than two checkpoints: 0");
        check(pool_checkpoints(0, 0, 6, 4) == 24, "checkpoints of no bytes: the chains' own limit");
        check(pool_checkpoints(4096 * mib, 128 * mib, 0, 4) == 0, "--prompt-cache 0: none");
    }
    {
        const std::vector<std::vector<uint64_t>> chains = {{1, 9, 12}, {}, {2, 5}, {3}};
        const auto v = pool_victim(chains);
        check(v.first == 2 && v.second == 1, "across chains: the least recently used checkpoint that is no root");
        const std::vector<std::vector<uint64_t>> roots = {{4}, {}, {2}, {3}};
        const auto r = pool_victim(roots);
        check(r.first == 2 && r.second == 0, "only roots left: the least recently used root");
        const auto e = pool_victim({{}, {}});
        check(e.first == 2, "every chain empty: none");
    }
    {
        const uint64_t stamps[]{3, 1, 2, 4};
        check(eviction_victim(stamps, 4, 3, 1, 0) == 2,
              "the system root and an earlier anchor survive while turn ends rotate");
        check(eviction_victim(stamps, 4, 2, 1, 0) == 2,
              "a two-checkpoint budget still protects the declared system root");
        const uint64_t two[]{1, 2, 3};
        check(eviction_victim(two, 3, 2, 1, 0) == 0,
              "a two-checkpoint budget gives the system root priority over the early anchor");
        check(pool_victim({{1, 0, 3}, {2}}, {1, 0}) == std::pair<size_t, size_t>{0, 0},
              "global pool pressure evicts an early anchor before a declared system root");
    }
    {
        const uint64_t mib = 1ull << 20;
        const size_t pool = pool_checkpoints(4096 * mib, 800 * mib, 6, 4);
        check(pool == 4 && pool_only_fits_roots(pool, 4), "one root per slot can fill the reserved pool");
        const auto v = pool_victim({{1}, {2}, {3}, {4, 5}});
        check(v.first == 3 && v.second == 1, "four roots leave the newest turn as the only victim");
        const size_t room = pool_checkpoints(4800 * mib, 800 * mib, 6, 4);
        check(room == 5 && !pool_only_fits_roots(room, 4), "one turn fits past the roots and the save block");
        check(pool_only_fits_roots(3, 4) && !pool_only_fits_roots(2, 1) && !pool_only_fits_roots(0, 4),
              "a smaller active pool can fill with roots; solo and disabled pools stay quiet");
    }
    {
        // Default two-slot pool bound (18 checkpoints for prompt-cache 6) stays unchanged, while a slot uses spare
        // capacity up to slot_checkpoints(6) so shortening an older message still finds an earlier turn checkpoint.
        const uint64_t mib = 1ull << 20;
        const size_t pool_cap = pool_checkpoints(4096 * mib, 41 * mib, 6, 2);
        const size_t per_slot = slot_checkpoints(6);
        check(pool_cap == 18 && per_slot == 6, "default two-slot pool stays 18 while a slot may keep up to 6");
        std::vector<std::vector<uint64_t>> chains = {{1}, {2}};   // two roots, plenty of spare room inside pool_cap
        uint64_t stamp = 3;
        const auto total = [&] {
            size_t n = 0;
            for (const auto& c : chains) n += c.size();
            return n;
        };
        for (int turn = 0; turn < 5; ++turn) {
            while (chains[1].size() >= per_slot)
                chains[1].erase(chains[1].begin() + (std::ptrdiff_t) eviction_victim(chains[1].data(), chains[1].size(), (int64_t) per_slot));
            chains[1].push_back(stamp++);
            while (total() > pool_cap) {
                const auto [vc, vi] = pool_victim(chains);
                chains[vc].erase(chains[vc].begin() + (std::ptrdiff_t) vi);
            }
        }
        // Shorten history three turns back (dropping the 3 newest turn ends): an earlier turn end remains past root.
        check(chains[1].size() == 6 && chains[1].size() - 3 > 1, "slot keeps earlier turns inside spare pool capacity");
        // Under a tight cap (e.g. 5 checkpoints total), pool_victim still holds the total at or below the cap.
        std::vector<std::vector<uint64_t>> tight = {{1}, {2}};
        const size_t tight_cap = 5;
        for (int turn = 0; turn < 5; ++turn) {
            while (tight[1].size() >= per_slot)
                tight[1].erase(tight[1].begin() + (std::ptrdiff_t) eviction_victim(tight[1].data(), tight[1].size(), (int64_t) per_slot));
            tight[1].push_back(stamp++);
            size_t tn = tight[0].size() + tight[1].size();
            while (tn > tight_cap) {
                const auto [vc, vi] = pool_victim(tight);
                tight[vc].erase(tight[vc].begin() + (std::ptrdiff_t) vi);
                --tn;
            }
        }
        check(tight[0].size() + tight[1].size() == tight_cap && tight[1].size() == 4,
              "under a capped pool the slot uses spare room without exceeding the cap");
    }
    {
        // A client that shortens old messages (issue 4371): a chat of 40 tool calls, 460 tokens each, their outputs 600; at every
        // turn one call more, and the output of eight turns ago becomes one line.
        using basalt::program::serve::edited_from;
        using basalt::program::serve::edited_point;
        using Ck = basalt::core::ConversationCheckpoint;
        constexpr int32_t kTurn = 9;
        const auto prompt = [&](int calls) {
            std::vector<int32_t> ids(2400, 1);   // the system prompt
            for (int i = 0; i < calls; ++i) {
                ids.push_back(kTurn);
                ids.insert(ids.end(), 460, 1000 + i);
                ids.push_back(kTurn);
                ids.insert(ids.end(), i < calls - 8 ? 6 : 600, i < calls - 8 ? 2 : 5000 + i);
            }
            ids.push_back(kTurn);   // the reply's header
            return ids;
        };
        const auto ck = [](const std::vector<int32_t>& ids, int64_t n, Ck::Source source) {
            Ck c;
            c.source = source;
            c.ids.assign(ids.begin(), ids.begin() + n);
            return c;
        };
        const auto replay = [&](bool keep, int64_t grid) {   // the most tokens a turn reads again, the first two aside
            std::vector<Ck> chain;
            std::vector<int32_t> held;
            int64_t most = 0;
            for (int t = 0; t < 14; ++t) {
                const std::vector<int32_t> ids = prompt(40 + t);
                const int64_t turn = (int64_t) ids.size() - 1, parted = keep ? edited_from(held, chain, ids) : 0;
                std::erase_if(chain, [&](const Ck& c) { return !std::equal(c.ids.begin(), c.ids.end(), ids.begin()); });
                int64_t from = 0;
                for (const Ck& c : chain) from = std::max(from, (int64_t) c.ids.size());
                if (from == 0) chain.push_back(ck(ids, 2400, Ck::kRoot));
                const int64_t at = edited_point(parted, std::max<int64_t>(from, 2400), turn, grid);
                if (at > 0) chain.push_back(ck(ids, at, Ck::kTurnEnd));
                while (chain.size() >= slot_checkpoints(6))
                    chain.erase(chain.begin() + (std::ptrdiff_t) basalt::program::serve::slot_checkpoint_victim(chain));
                chain.push_back(ck(ids, turn, Ck::kTurnEnd));
                if (t > 1) most = std::max(most, turn - from);
                held = ids;
                held.insert(held.end(), 30, 3);   // the reply
            }
            return most;
        };
        check(replay(false, 0) > 26000, "without a point past the change every turn reads the chat again from its system prompt");
        check(replay(true, 0) < 11000, "with it a turn reads what follows the change, and up to about 2,000 tokens more");
        check(replay(true, 2048) < 12500, "on a grid of 2,048 tokens up to a grid step more");
        const std::vector<int32_t> a = prompt(40), b = prompt(41);
        std::vector<Ck> chain{ck(a, 2400, Ck::kRoot), ck(a, (int64_t) a.size() - 1, Ck::kTurnEnd)};
        const int64_t parted = 2400 + 32 * 468 + 462;   // where the output of call 32 stood
        check(edited_from(a, chain, b) == parted && edited_point(parted, 2400, (int64_t) b.size() - 1, 0) == parted &&
                  edited_point(parted, 2400, (int64_t) b.size() - 1, 2048) == parted / 2048 * 2048,
              "parted at the shortened output: the state is kept there, or at the grid point before it");
        std::vector<int32_t> live = a, on = a;
        live.insert(live.end(), 50, 3);
        on.insert(on.end(), 900, 4);
        check(edited_from(live, chain, on) == 0 && edited_from(live, std::vector<Ck>{}, b) == 0 && edited_from({}, chain, b) == 0,
              "a chat that goes on from its last turn end, whatever its reply became, was not changed");
        std::vector<int32_t> doc(6000, 1), other(6000, 1);   // the same document, and two questions of 3,000 tokens
        doc.insert(doc.end(), 3000, 7);
        other.insert(other.end(), 3000, 8);
        check(edited_from(doc, std::vector<Ck>{ck(doc, 9000, Ck::kTurnEnd)}, other) == 0,
              "nor is another question about the same document a changed history");
        check(edited_point(parted, parted - 900, (int64_t) b.size() - 1, 0) == -1 && edited_point(parted, 2400, parted + 1000, 0) == -1 &&
                  edited_point(0, 0, 9000, 0) == -1, "none close to the read's start or to the turn, nor without a change");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
