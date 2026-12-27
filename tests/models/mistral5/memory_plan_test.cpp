// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {
constexpr uint64_t GiB = 1ull << 30;
constexpr int layers = 28, experts = 512;
constexpr uint64_t blob = 3342336;   // two MXFP4 matrices of 768 x 4096
constexpr uint64_t unit = layers * blob;
uint64_t available = 50 * GiB;
// On Windows the tier refills from its mapped view (ExpertTierSpec::refill_from_view): the reserve alone stays free, and a
// given budget is taken whole, with no file cache beside it.
#if defined(_WIN32)
constexpr bool from_view = true;
#else
constexpr bool from_view = false;
#endif
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = h.available = h.pinnable = available;
    return true;
}
uint64_t total_physical_memory() { return 64 * GiB; }
uint64_t ram_reserve() { return 2 * GiB; }
}  // namespace basalt::platform

namespace basalt::core {
uint64_t ram_padded(uint64_t) { std::abort(); }
void PeerExperts::set_capacity(int64_t) {}
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
}  // namespace basalt::core

// The single-card and peer dry runs must never enter the tensor-mode path.
namespace basalt::kernels {
bool mx_screen_supported(int) noexcept { std::abort(); }
size_t mx_screen_bytes(int, int64_t) { std::abort(); }
size_t mx_vproxy_bytes(int, int64_t) { std::abort(); }
size_t mx_vhead_scratch_bytes() { std::abort(); }
bool mx_vhead_supported(int, int, int) { std::abort(); }
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
TpSlotSplit tp_split_slots(const int64_t[2], int, int, int, bool, int, const std::vector<float>&) { std::abort(); }
std::vector<float> tp_layer_slot_weights(int) { std::abort(); }
uint64_t tp_cache_side_bytes(uint64_t, uint64_t, int, int, int) { std::abort(); }
int verify_window_rows(const model::LoadRequest&, int) { std::abort(); }
uint64_t tp_slot_bytes(const Geometry&, bool, int) { std::abort(); }
uint64_t batch_bytes(const Geometry&, int, int, int64_t, bool, bool, bool) { std::abort(); }

/// The dense tensors of a pack with one block of each kind and the drafter, by the names the start loads (model.cpp).
std::vector<std::string> dense_names() {
    std::vector<std::string> out{"output", "output_norm", "readout"};
    const auto ports = [&](const std::string& b) {
        for (const char* k : {"_read", "_write", "_retain"}) out.push_back(b + k);
    };
    const auto sdsa = [&](const std::string& b) {
        for (const char* k : {"attn_qkv", "attn_out", "idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"}) out.push_back(b + k);
    };
    const auto moe = [&](const std::string& b) {
        for (const char* k : {"moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router", "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down"})
            out.push_back(b + k);
    };
    for (const std::string b : {"blk.0.", "blk.2."}) {   // a DeltaProduct, a sparse attention, each with experts behind it
        out.push_back(b + "attn_norm"), ports(b + "attn");
        if (b == "blk.2.") {
            sdsa(b);
        } else {
            for (const char* k : {"gdp_in", "gdp_out", "gdp_ab", "gdp_conv", "gdp_a_log", "gdp_dt_bias", "gdp_norm"}) out.push_back(b + k);
        }
        out.push_back(b + "ffn_norm"), ports(b + "ffn"), out.push_back(b + "moe_read"), moe(b);
    }
    out.push_back("blk.4.ffn_norm"), ports("blk.4.ffn"), out.push_back("blk.4.ffn_up"), out.push_back("blk.4.ffn_down");
    for (const char* k : {"enorm", "hnorm", "norm", "attn_norm", "ffn_norm", "eh_proj"}) out.push_back(std::string("mtp.") + k);
    sdsa("mtp."), moe("mtp.");
    return out;
}

bool open_pack(const std::string& path, Pack& p, std::string&) {
    p.geo.n_moe = layers;
    p.geo.n_expert = experts;
    p.geo.n_used = 10;
    p.geo.context_length = 262144;
    p.experts.assign(layers, ExpertLayer{39, 39, 0, blob});
    if (path != "metadata") {   // a pack of blocks: each tensor a size of its own past 1 MiB; "without NAME" lacks one
        p.geo.mtp_layers = 1;
        p.geo.blocks = {{0, 0, Kind::Gdp, 0}, {2, 1, Kind::Sdsa, 1}, {4, 1, Kind::Mlp, -1}};
        uint64_t bytes = (1ull << 20) + 1;
        for (const std::string& name : dense_names())
            if (path != "without " + name) p.tensors[name].bytes = bytes += 4099;
        return true;
    }
    for (const char* name : {"output", "output_norm", "readout"}) p.tensors[name].bytes = 4096;
    return true;
}

Sizing size_start(const Geometry&, KvFmt, bool, int, int64_t, const model::LoadRequest&,
                  const std::vector<ExpertLayer>&, uint64_t) { return {}; }
uint64_t vhead_bytes(const Geometry&, const std::vector<ExpertLayer>&, const Sizing&, int, uint64_t, uint64_t) { return 0; }
core::ExpertTier::Reserve tier_reserve(const Sizing&) {
    core::ExpertTier::Reserve r;
    r.copies = GiB;
    r.homes = r.beside_homes = 6 * GiB;   // no extra slots past the homes
    return r;
}
uint64_t cell_bytes(const Geometry&, KvFmt, bool) { return 0; }
uint64_t scratch_bytes(const Geometry&, int, int, int64_t, bool) { return 0; }
uint64_t ImageEncoder::staged_bytes(const Geometry&) { return 0; }
uint64_t draft_head_bytes(const Geometry&, size_t) { return 0; }
std::string read_draft_ids(int, std::vector<int32_t>&, std::string&, std::string&) { return {}; }
}  // namespace basalt::models::mistral5

int main() {
    basalt::model::MemoryAsk ask;
    ask.req.paths = {"metadata"};
    ask.req.vram_reserve_given = true;
    ask.req.vram_reserve_mib = 512;
    ask.cards = {{0, 0, 14 * GiB, 16 * GiB}};
    ask.context = 32768;
    ask.kv = "fp8";
    int failures = 0;
    const auto check = [&](uint64_t budget, int ram, int gpu, int cache = 0, int peer = 0) {
        ask.req.resident_budget = budget;
        ask.req.expert_cache = cache;
        ask.host_available = available;
        basalt::model::MemoryPlan p;
        basalt::models::mistral5::plan_memory(ask, p);
        // A spill here needs the 4 GiB floor (two full layers are smaller), except from the view with a budget. Count the spare
        // and its pins too.
        const uint64_t pinned = p.host.expert_bytes + unit;
        const uint64_t reserve = basalt::platform::ram_reserve();
        const uint64_t used = (from_view ? reserve : basalt::core::plan_reserve(reserve)) + pinned +
                              basalt::core::pin_tracking_bytes(pinned);
        const uint64_t floor = from_view && budget > 0 ? 0 : basalt::core::kMinFileCacheBytes;
        const bool cache_fits = ram + gpu + peer >= experts || used + floor <= available;
        if (p.reason.empty() && p.why.empty() && p.cards.size() == (peer ? 2u : 1u) && p.cards[0].experts == gpu * layers &&
            (!peer || p.cards[1].experts == peer * layers) && p.host.expert_bytes == ram * unit &&
            p.host.experts == (experts - gpu - peer) * layers && cache_fits) return;
        std::fprintf(stderr, "budget %llu cache %d: got %llu RAM bytes and %lld/%lld card slots, wanted %llu and %d/%d. %s%s %s\n",
                     (unsigned long long) budget, cache, (unsigned long long) p.host.expert_bytes,
                     p.cards.empty() ? -1LL : (long long) p.cards[0].experts,
                     p.cards.size() < 2 ? 0LL : (long long) p.cards[1].experts, (unsigned long long) (ram * unit),
                     gpu * layers, peer * layers, cache_fits ? "" : "cache floor lost. ", p.reason.c_str(), p.why.c_str());
        ++failures;
    };
    // The card holds 143 copies per layer or 86 homes. One byte short of full RAM coverage switches to homes.
    check(GiB, 11, 86);
    check(30 * GiB, 344, 86);
    check(unit - 1, 0, 86);
    check(experts * unit - 1, experts - 86, 86);
    check(experts * unit, experts, 143);
    check(64 * GiB, experts, 143);
    check(0, experts, 143);
    check(0, experts, 16, 448);
    check(30 * GiB, 344, 16, 448);

    // Keep the file cache beside both reserves, pin tracking and one spare, even with a large cap. From the view a budget keeps
    // no cache, and nothing keeps the late allowance.
    available = 12 * GiB;
    check(0, from_view ? 65 : 43, 86);
    check(GiB, 11, 86);
    check(4 * GiB, from_view ? 45 : 43, 86);   // 45 slots fit the cap alone
    check(30 * GiB, from_view ? 110 : 43, 86);

    // A second card holds another 86 experts per layer. The resident cap still applies to the remaining experts.
    ask.req.gpus.mode = basalt::program::GpuMode::Peer;
    ask.req.gpus.cards = {{0, {}, 0, "main", 14 * GiB}, {1, {}, 1, "peer", 8 * GiB}};
    ask.req.peer_reserve_mib = 512;
    ask.cards.push_back({1, 1, 8 * GiB, 8 * GiB});
    check(0, from_view ? 65 : 43, 86, 0, 86);
    check(GiB, 11, 86, 0, 86);
    check(4 * GiB, from_view ? 45 : 43, 86, 0, 86);

    // The dense weights lie side by side in one allocation, at 256-byte steps: only its end is rounded to a 2 MiB page.
    available = 50 * GiB;
    ask.req.gpus = {};
    ask.cards.resize(1);
    ask.req.resident_budget = 0;
    const auto weights = [&](const std::string& pack, int spec, std::string& reason) {
        ask.reads = std::make_shared<basalt::model::PackReads>();
        ask.req.paths = {pack};
        ask.req.spec = spec;
        basalt::model::MemoryPlan p;
        basalt::models::mistral5::plan_memory(ask, p);
        reason = p.reason;
        return p.cards.empty() ? 0 : p.cards[0].weights;
    };
    for (const int spec : {1, 8}) {
        uint64_t bytes = (1ull << 20) + 1, sum = 0;
        for (const std::string& name : basalt::models::mistral5::dense_names()) {
            bytes += 4099;
            if (spec >= 2 || name.rfind("mtp.", 0) != 0) sum += (bytes + 255) / 256 * 256;
        }
        const uint64_t want = (sum + (2ull << 20) - 1) >> 21 << 21;
        std::string reason;
        if (const uint64_t got = weights("blocks", spec, reason); got != want || !reason.empty()) {
            std::fprintf(stderr, "--spec %d: the dense weights take %llu bytes, wanted %llu. %s\n", spec, (unsigned long long) got,
                         (unsigned long long) want, reason.c_str());
            ++failures;
        }
    }
    for (const std::string& name : basalt::models::mistral5::dense_names()) {
        std::string reason;
        (void) weights("without " + name, 8, reason);
        if (reason == "mistral5: " + name + " is missing") continue;
        std::fprintf(stderr, "a pack without %s: '%s'\n", name.c_str(), reason.c_str());
        ++failures;
    }
    return failures ? 1 : 0;
}
