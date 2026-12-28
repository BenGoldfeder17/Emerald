// tests/core/expert_tier_beside_test.cpp - ExpertTierSpec::lone_copies and beside_segment on a small pack with experts in the file:
// refills, promotions and swaps between the card and RAM, slots closed in part and opened again between them. After every step each
// expert the tier says it holds is compared byte for byte, and no layer holds an expert in fewer places than it says.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 4, kExperts = 64, kDim = 512, kQ4K = 12;
constexpr int kHomes = 16, kRam = 10, kTotal = 40;   // a layer: 16 homes, 10 RAM places, up to 24 slots beside the homes, the rest in the file

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

struct Pack {
    std::string path;
    std::vector<uint8_t> data;
    uint64_t blob = 0;
    const uint8_t* at(int l, int e) const { return data.data() + ((size_t) l * kExperts + (size_t) e) * (size_t) blob; }
};

// The free card memory at moments where the tier holds the same. Windows' desktop and other programs take and free some at any time, 8 to
// 32 MiB at once, and the tier goes by what it finds, as it should. The checks here know what it finds only while nobody else does that.
struct Steady {
    int64_t low = INT64_MAX, high = INT64_MIN;
    void at(uint64_t bytes) { low = std::min(low, (int64_t) bytes), high = std::max(high, (int64_t) bytes); }
    int64_t moved() const { return high < low ? 0 : high - low; }
};

// Every place the tier names holds the expert's bytes; [card, RAM, either] counts over the layers.
void verify(core::ExpertTier& tier, const Pack& p, int (&n)[3]) {
    std::vector<uint8_t> got((size_t) p.blob);
    n[0] = n[1] = n[2] = 0;
    int wrong = 0;
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source s = tier.locate(l, e);
            const uint8_t* ram = tier.pinned_blob(l, e);
            if (s.dev) {
                CHECK(cudaMemcpy(got.data(), s.dev, (size_t) p.blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                wrong += std::memcmp(got.data(), p.at(l, e), (size_t) p.blob) != 0;
                ++n[0];
            }
            if (ram) {
                wrong += std::memcmp(ram, p.at(l, e), (size_t) p.blob) != 0;
                ++n[1];
            }
            n[2] += s.dev || ram;
            CHECK(tier.host_blob(l, e) != nullptr);
        }
    CHECK(wrong == 0);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1 || cudaSetDevice(0) != cudaSuccess || !core::vmm::supported()) {
        std::printf("expert_tier_beside_test: no GPU with virtual memory management, skipped\n");
        return 77;
    }
    Pack p;
    p.blob = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim).bytes;
    p.path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_beside_test.bin";
    p.data.resize((size_t) kLayers * kExperts * (size_t) p.blob);
    Lcg rng{4711};
    for (uint8_t& b : p.data) b = (uint8_t) rng.next();
    {
        std::ofstream f(p.path, std::ios::binary | std::ios::trunc);
        f.write((const char*) p.data.data(), (std::streamsize) p.data.size());
    }
    const int fd = platform::open_fd_utf8(p.path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;
    float* h_rows = nullptr;
    CHECK(cudaMallocHost((void**) &h_rows, (size_t) kDim * sizeof(float)) == cudaSuccess);
    const uint64_t one_each = (uint64_t) kLayers * ((p.blob + 255) / 256 * 256);
    const uint64_t granule = core::vmm::granularity();

    const auto round = [&](bool lone, Steady& held, bool& other_plan) -> int {
        core::ExpertTierSpec sp;
        sp.area = "basalt test";
        sp.name = lone ? "beside-lone" : "beside-twice";
        sp.n_layers = kLayers;
        sp.n_expert = kExperts;
        sp.top_k = 2;
        sp.n_embd = kDim;
        sp.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) sp.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * p.blob, p.blob, 0.f});
        sp.path = p.path;
        sp.fd = fd;
        sp.range = core::FileRange(p.path, 0, p.data.size());
        sp.diag_tier_ram = kRam;
        sp.diag_tier_vram = kTotal;
        sp.keep_homes = true;
        sp.admit_uses = 2;
        sp.claims_per_row = 128;
        sp.victim_half_life = 64;
        sp.admit_margin = 2;
        sp.refill_from_view = true;
        sp.lone_copies = lone;
        sp.beside_segment = granule;
        sp.beside_keep = 0;
        uint64_t commit = ~uint64_t{0};
        sp.commit_room = [&commit] { return commit; };
        sp.gpus.mode = program::GpuMode::One;
        sp.gpus.cards.push_back({});
        sp.gpus.cards.back().device = 0;
        core::ExpertTier tier(std::move(sp));
        uint64_t free_b = 0, total_b = 0;
        std::string why, err;
        CHECK(core::settle_allocations(why) && core::device_memory(-1, free_b, total_b, why));
        const uint64_t base_room = (uint64_t) kHomes * one_each + one_each / 2;
        if (free_b <= base_room + (uint64_t) (kTotal + 8) * one_each + 64 * granule) {
            std::printf("expert_tier_beside_test: %llu MiB free is too little, skipped\n", (unsigned long long) (free_b >> 20));
            return 77;
        }
        core::ExpertTier::Reserve res;
        res.homes = free_b - base_room;
        res.beside_homes = free_b - base_room - 8 * one_each;   // a tier that closes them whole would open about 8 of the 24
        res.beside_elastic = 0;
        core::LoadPlan plan;
        CHECK(tier.open(res, h_rows, plan, err));
        core::Loader ld;
        CHECK(ld.run(plan, err) && tier.attach(err));
        if (g_fail) {
            std::fprintf(stderr, "open: %s\n", err.c_str());
            return 1;
        }
        tier.set_refill_fence([](int) {});
        // 7 or 8 rows stay when the plan found the free memory that was read above
        const int64_t stay = kTotal - kHomes - (int64_t) (tier.beside_past() / one_each);
        other_plan = stay < 6 || stay > 9;
        const auto read = [&] {
            const bool ok = core::device_memory(-1, free_b, total_b, why);
            held.at(free_b + tier.ext_bytes());
            return ok;
        };
        CHECK(core::settle_allocations(why) && read());
        CHECK(tier.elastic() && tier.main_card_homes() == kHomes && tier.slots() == kLayers * kTotal);
        int n[3];
        tier.settle();
        verify(tier, p, n);
        // 26 of 64 experts a layer have a home or a RAM place, and the slots beside the homes start with copies of the RAM tier's
        CHECK(n[0] == kLayers * (kHomes + kRam) && n[1] == kLayers * kRam && n[2] == kLayers * (kHomes + kRam));

        // a stream of lookups that likes some experts more than others and moves on after a while, as text does
        core::ExpertTier::Lookup lk;
        int most = 0;
        const auto window = [&](int step, int width) {
            tier.begin_token(1);
            for (int l = 0; l < kLayers; ++l) {
                std::vector<int32_t> ids;
                while ((int) ids.size() < width) {
                    const int r = (int) (rng.next() % 100);
                    const int e = r < 70 ? (int) ((step / 60 * 7 + 20 + rng.next() % 24) % kExperts) : (int) (rng.next() % kExperts);
                    if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
                }
                CHECK(tier.lookup(l, ids.data(), width, lk, err));
                for (int i = 0; i < lk.k; ++i)
                    if (lk.reading[i]) lk.fetched[i] = true;   // as a model with a refill fence does (TierExperts::learn)
                tier.promote(l, lk);
            }
            tier.settle();
        };
        for (int step = 0; step < 240; ++step) {
            window(step, 6);
            if (step % 40 != 39) continue;
            verify(tier, p, n);
            CHECK(n[1] == kLayers * kRam);
            most = std::max(most, n[2]);
        }
        // alone, the copies are experts of their own: RAM's places and the card's together; twice, the card repeats the RAM tier
        if (lone) CHECK(most >= kLayers * (kTotal + kRam) - 4 * kLayers);
        const int full = most;

        // a prompt closes some rows: the room is there, what stays is whole, and as many experts as slots went
        const int64_t slots = tier.slots();
        const uint64_t before = tier.ext_bytes();
        CHECK(core::settle_allocations(why) && read());
        const uint64_t ask = free_b - tier.free_floor() + 5 * one_each;
        CHECK(tier.yield_beside(ask, 0));
        CHECK(read());
        CHECK(free_b >= ask + tier.free_floor());
        CHECK(tier.slots() < slots && tier.slots() >= slots - kLayers * (int64_t) (6 + granule / one_each + 1) && tier.ext_bytes() < before);
        verify(tier, p, n);
        CHECK(n[1] == kLayers * kRam);
        if (lone) CHECK(n[2] >= full - (int) (slots - tier.slots()) - 2 * kLayers);
        for (int step = 240; step < 300; ++step) window(step, 6);   // windows with fewer slots
        verify(tier, p, n);

        // a prompt leaves the experts it chose most in RAM: those with no place at all take places, and nobody else's bytes change hands
        for (int l = 0; l < kLayers; ++l) {
            std::vector<int32_t> count((size_t) kExperts, 0);
            int nowhere = 0;
            for (int e = 0; e < kExperts && nowhere < 5; ++e)
                if (!tier.locate(l, e).dev && !tier.pinned_blob(l, e)) count[(size_t) e] = 100 + e, ++nowhere;
            std::vector<core::ExpertTier::Taken> taken;
            tier.take_places(l, count.data(), taken);
            CHECK((int) taken.size() == (lone ? nowhere : 0));
            for (const auto& t : taken) std::memcpy(t.to, p.at(l, t.expert), (size_t) p.blob);
        }
        verify(tier, p, n);
        CHECK(n[1] == kLayers * kRam);
        if (lone) {   // one whose bytes did not come: its place stays empty until a refill takes it
            for (int e = 0; e < kExperts; ++e)
                if (tier.pinned_blob(1, e)) {
                    tier.void_place(1, e);
                    break;
                }
            verify(tier, p, n);
            CHECK(n[1] == kLayers * kRam - 1);
            for (int step = 0; step < 40; ++step) window(step, 6);
            verify(tier, p, n);
            CHECK(n[1] == kLayers * kRam);
        }

        // closed whole, then opened again
        tier.shrink();
        CHECK(!tier.has_ext() && tier.slots() == kLayers * kHomes && tier.ext_bytes() == 0);
        verify(tier, p, n);
        for (int step = 300; step < 330; ++step) window(step, 6);
        tier.grow();
        CHECK(tier.slots() == slots);
        verify(tier, p, n);
        CHECK(n[0] >= kLayers * (kHomes + kRam) - kLayers);   // every RAM expert has a copy again, but one a home gave its place to
        for (int step = 330; step < 420; ++step) window(step, 6);
        verify(tier, p, n);
        if (lone) CHECK(n[2] >= kLayers * (kTotal + kRam) - 6 * kLayers);

        // a floor above what is free: nothing opens past it, and a later grow takes the rest
        tier.shrink();
        CHECK(core::settle_allocations(why) && read());
        tier.set_free_floor((int64_t) ((free_b - 10 * one_each) >> 20));
        tier.grow();
        CHECK(tier.slots() < slots);
        CHECK(read() && free_b >= tier.free_floor());
        verify(tier, p, n);
        tier.set_free_floor(-1);
        tier.grow();
        CHECK(tier.slots() == slots);
        for (int step = 420; step < 460; ++step) window(step, 6);
        verify(tier, p, n);
        // the commit charge short: the rows past those a tier that closes them whole would hold go back, and no others open
        CHECK(read());
        CHECK(tier.beside_owed(free_b) == 0);
        commit = core::policy::kBesideCommitShort - 1;
        const uint64_t owed = tier.beside_owed(free_b);
        CHECK(owed > 0 && owed % one_each == 0 && owed < (uint64_t) (slots / kLayers - kHomes) * one_each);
        CHECK(tier.give_beside(owed));
        verify(tier, p, n);
        tier.grow();
        const int64_t first = tier.slots();
        CHECK(first == slots - (int64_t) (owed / one_each) * kLayers && first > kLayers * kHomes);
        CHECK(read() && tier.beside_owed(free_b) == 0);
        commit = 0;   // and those stay whatever is left
        CHECK(tier.beside_owed(free_b) == 0);
        tier.shrink();
        tier.grow();
        CHECK(tier.slots() == first);
        verify(tier, p, n);
        commit = ~uint64_t{0};
        tier.grow();
        CHECK(tier.slots() == slots);
        verify(tier, p, n);
        CHECK(tier.check_places(err) == kLayers * kRam);
        // sleep and wake
        tier.lend_all();
        CHECK(tier.reclaim(err, true));
        tier.grow();
        CHECK(tier.slots() == slots);
        verify(tier, p, n);
        CHECK(!tier.tier_failed());
        std::printf("  %s: at most %d of %d experts in memory (%d homes, %d RAM places, %d slots beside a layer)\n", lone ? "alone" : "twice", most,
                    kLayers * kExperts, kHomes, kRam, kTotal - kHomes);
        return 0;
    };
    for (const bool lone : {true, false})
        for (int turn = 1;; ++turn) {
            const int before = g_fail;
            Steady empty, held;
            bool other_plan = false;
            const auto read = [&] {
                uint64_t free_b = 0, total_b = 0;
                std::string why;
                CHECK(core::settle_allocations(why) && core::device_memory(-1, free_b, total_b, why));
                empty.at(free_b);
            };
            read();
            if (const int rc = round(lone, held, other_plan); rc == 77) return rc;
            read();
            // a failure counts, unless others moved the memory meanwhile: then the round is run again
            const int64_t moved = std::max(empty.moved(), held.moved());
            if (g_fail == before || turn == 20 || (moved < (2 << 20) && !other_plan)) break;
            std::printf("  others moved the card's memory during this round (%.1f MiB%s): once more\n", (double) moved / (1 << 20),
                        other_plan ? ", also before the plan" : "");
            g_fail = before;
        }
    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_beside_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
