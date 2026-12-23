// tests/core/checkpoint_pool_test.cpp - the checkpoint blocks a server makes as they are needed (CheckpointBytes' growth):
// a few at the start, more while the RAM is there, back to the OS when nothing uses them, their RAM promised until then
// (CPU only).
#include "basalt/core/checkpoint_pool.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::core;
using Alloc = CheckpointBytes::allocator_type;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int g_pins = 0, g_unpins = 0;
bool g_room = true;
const HostPin kPin{[](void*, size_t) { ++g_pins; return true; }, [](void*) { ++g_unpins; }};
bool admit(uint64_t) { return g_room; }

constexpr size_t kBlock = (size_t(4) << 20) + 4096;

CheckpointBytes state(size_t n) {
    CheckpointBytes b;
    b.resize(n);
    return b;
}

}  // namespace

int main() {
    using basalt::platform::promised_ram;
    CHECK(promised_ram() == 0);
    CHECK(Alloc::reserve(kBlock, kCheckpointStart, &kPin));
    CHECK(Alloc::release_free(0) == 0 && Alloc::reserved_bytes() == 3 * kBlock);   // without a growth they stay
    Alloc::set_growth({kBlock, 6, &kPin, admit});
    CHECK(Alloc::reserved_bytes() == 3 * kBlock && promised_ram() == 3 * kBlock);

    std::vector<CheckpointBytes> held;
    for (int i = 0; i < 3; ++i) held.push_back(state(kBlock));
    CHECK(g_pins == 3);
    held.push_back(state(kBlock));   // the fourth is made for it, page-locked as the others
    CHECK(g_pins == 4 && Alloc::reserved_bytes() == 4 * kBlock && Alloc::locked_bytes() == 4 * kBlock);
    CHECK(promised_ram() == 2 * kBlock);

    g_room = false;   // no RAM: the pool says so before a checkpoint is taken, and makes nothing
    CHECK(!Alloc::ready(kBlock) && !Alloc::grow_ahead(2) && g_pins == 4);
    CHECK(Alloc::ready(100));   // small states never come from it
    held.pop_back();            // a dropped checkpoint makes the room
    CHECK(Alloc::ready(kBlock));
    held.push_back(state(kBlock));
    CHECK(g_pins == 4);
    g_room = true;

    CHECK(Alloc::grow_ahead(1) && g_pins == 5);   // made ahead, once
    CHECK(!Alloc::grow_ahead(1));
    CHECK(Alloc::ready(kBlock) && g_pins == 5);
    held.push_back(state(kBlock));
    CHECK(Alloc::ready(kBlock) && g_pins == 6);   // the last one the growth allows
    held.push_back(state(kBlock));
    CHECK(promised_ram() == 0);
    CHECK(!Alloc::grow_ahead(2));
    CHECK(Alloc::ready(kBlock));                  // full: the caller's own limit decides, as with a pool made whole
    {
        const CheckpointBytes past = state(kBlock);
        CHECK(g_pins == 6 && Alloc::reserved_bytes() == 6 * kBlock);
    }
    CHECK(Alloc::release_pooled() == kBlock);

    CHECK(Alloc::release_free(0) == 0);   // every block holds a checkpoint
    held.resize(2);
    CHECK(Alloc::release_free(1) == 3 * kBlock && g_unpins == 3);
    CHECK(Alloc::reserved_bytes() == 3 * kBlock && Alloc::locked_bytes() == 3 * kBlock && promised_ram() == 3 * kBlock);

    // short states share a block; a block goes back only when all of it is free
    CheckpointBytes a = state(kBlock / 4), b = state(kBlock / 4);
    a[0] = 1, b[0] = 2;
    CHECK(Alloc::reserved_bytes() == 3 * kBlock && a.data() + kBlock / 4 <= b.data() + 4096);
    a = CheckpointBytes();
    CHECK(Alloc::release_free(0) == 0 && b[0] == 2);
    b = CheckpointBytes();
    CHECK(Alloc::release_free(0) == kBlock);
    held.clear();
    CHECK(Alloc::release_free(0) == 2 * kBlock);
    CHECK(Alloc::reserved_bytes() == 0 && Alloc::locked_bytes() == 0 && g_unpins == g_pins);
    CHECK(promised_ram() == 6 * kBlock);
    held.push_back(state(kBlock));   // and they come again
    CHECK(Alloc::reserved_bytes() == kBlock && g_pins == 7);
    std::printf("%s\n", g_fail == 0 ? "checkpoint_pool_test: PASS" : "checkpoint_pool_test: FAIL");
    return g_fail == 0 ? 0 : 1;
}
