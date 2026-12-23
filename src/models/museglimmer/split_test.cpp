// src/models/museglimmer/split_test.cpp - the split's sizing on the CPU: each layer's bytes from the pack's blk.N tensors and
// its cells (a global layer's at the context, a window layer's ring), the main card's fixed part, the rooms past the
// reserve and margin, the cut model::split_cut takes from them, and which card runs a layer. And the prompt path's room for
// a quantized layer's cells written out as fp16, which no start pays for with its KV floor.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"
#include "models/museglimmer/split.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::museglimmer;

namespace {
int fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
    fail += !ok;
}

// The room for the cells written out as fp16 beside a KV floor (--kv-pool), at 1M int8 positions on Muse Glimmer 1.5's shape.
void check_stage_beside_floor() {
    constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
    constexpr int64_t kCtx = 1048576;
    Pack p;
    Geometry& g = p.geo;
    g.n_layers = 52, g.n_embd = 6656, g.n_head = 32, g.n_kv = 2, g.hd = 128, g.n_ff = 19968, g.window = 4096, g.n_vocab = 202048;
    for (int l = 0; l < g.n_layers; ++l) g.swa.push_back(l % 4 != 3);   // 13 global layers
    const uint64_t room = PromptPath::bytes(g, kCtx) - PromptPath::bytes(g, 0);
    check(room == 920 * kMiB, "1,048,576 positions take 920 MiB more");
    struct Case {
        int64_t floor;
        int slots;
        const char* what;
    };
    for (const Case& c : {Case{basalt::core::kKvFloorFull, 2, "full, 2 slots"}, Case{2000000, 2, "2,000,000 tokens, 2 slots"},
                          Case{2000000, 4, "2,000,000 tokens, 4 slots"}, Case{2000000, 64, "2,000,000 tokens, 64 slots"}}) {
        const basalt::core::KvFloorShape shape = kv_floor_shape(p, KvType::I8, kCtx, c.slots, false, 2 * kMiB);
        const uint64_t one = shape.plan.conv(kCtx), floor_b = shape.plan.bytes(c.floor);
        const uint64_t need = shared_bytes(g, 0, c.slots) + kGiB + kSessionOwn + one;   // a GiB of reserve
        const uint64_t graphs = (uint64_t) c.slots * kSessionGraphs, extra = floor_b > one ? floor_b - one : 0;
        const auto stage = [&](uint64_t free_b, int64_t floor) {
            return stage_cells_of(p, KvType::I8, kCtx, false, c.slots, free_b, need, floor, shape);
        };
        // the start's two checks of the floor: plan()'s beside its allowance, and attach()'s beside the slots' graphs
        const auto holds = [&](uint64_t free_b, int64_t cells) {
            const uint64_t reserve = kGiB, planned = shared_bytes(g, cells, c.slots) + reserve + kSessionOwn;
            return free_b >= planned + floor_b && free_b >= attach_bytes(p, cells, c.slots) + reserve + graphs + floor_b;
        };
        bool kept = true, seen = false;
        for (uint64_t over = 0; over <= 16 * kGiB; over += 64 * kMiB) {
            const uint64_t free_b = need + over;
            seen |= holds(free_b, 0) && !holds(free_b, kCtx);
            if (holds(free_b, 0)) kept &= holds(free_b, stage(free_b, c.floor));
        }
        check(seen, (std::string(c.what) + ": some cards hold the floor only without the room").c_str());
        check(kept, (std::string(c.what) + ": a floor that fits without the room is never refused for it").c_str());
        const uint64_t slots = (uint64_t) c.slots * kSessionOwn, enough = need + room + slots + kGiB;
        check(stage(enough, 0) == kCtx && stage(enough - 1, 0) == 0, (std::string(c.what) + ": without a floor a GiB over takes it").c_str());
        check(stage(enough + extra + graphs, c.floor) == kCtx, (std::string(c.what) + ": a GiB over beside the floor takes it").c_str());
    }
}

}  // namespace

int main() {
    Pack p;
    p.geo.n_layers = 4;
    p.geo.n_kv = 2;
    p.geo.hd = 64;
    p.geo.window = 128;
    p.geo.swa = {true, true, true, false};
    for (int l = 0; l < 4; ++l) {
        TensorRef t;
        t.name = "blk." + std::to_string(l) + ".ffn_up";
        t.bytes = 1000;
        p.tensors[t.name] = t;
        t.name = "blk." + std::to_string(l) + ".attn_qgkv";
        t.bytes = 500;
        p.tensors[t.name] = t;
    }
    TensorRef head;
    head.name = "output";
    head.bytes = 7777;
    p.tensors[head.name] = head;
    basalt::model::GpuCards c;
    c.mode = basalt::program::GpuMode::Split;
    c.cards.resize(2);
    c.cards[0].free = 2 * kSplitMargin + 100000;
    c.cards[1].free = kSplitMargin + 50000;
    const uint64_t cell = (uint64_t) kv_cell_bytes(KvType::F16, 2, 64);
    const basalt::model::SplitSpec s = split_spec_of(p, 4096, KvType::F16, c, 3000, 200, kSplitMargin);
    check(s.layer.size() == 4 && s.layer[0] == 1500 + 2 * cell * 2208, "a window layer: its tensors and its ring (128 + 2048, whole 96s)");
    check(s.layer[3] == 1500 + 2 * cell * 4096, "a global layer: its tensors and its cells at the context");
    check(s.fixed.size() == 2 && s.fixed[0] == 3200 && s.fixed[1] == 200, "the main card's fixed part and each card's own");
    check(s.room[0] == 100000 && s.room[1] == 50000, "rooms past the reserve and the margin");
    CardCut cut;
    cut.first = {0, 3};
    cut.devices = {0, 1};
    cut.n_layers = 4;
    check(cut.split() && cut.card_of(2) == 0 && cut.card_of(3) == 1 && cut.end(0) == 3 && cut.end(1) == 4, "card_of and the ranges");
    CardCut one;
    one.n_layers = 4;
    check(!one.split() && one.card_of(3) == 0 && one.end(0) == 4, "one card runs every layer");
    Geometry g;   // Muse Glimmer 1.5's
    g.n_embd = 6656, g.n_head = 32, g.n_kv = 2, g.hd = 128, g.n_ff = 19968;
    check(PromptPath::bytes(g, 106496) == PromptPath::bytes(g, 0), "the products' buffers hold 106,496 positions as fp16");
    check(PromptPath::bytes(g, 262144) == PromptPath::bytes(g, 0) + (152ull << 20), "262,144 positions take 152 MiB more");
    check_stage_beside_floor();
    return fail ? 1 : 0;
}
