// tests/models/mistral5/read_beside_windows_test.cpp - a Mistral 5 prompt read with another session's windows inside its passes: the
// prompt path stages experts from the RAM tier and from a ring of banks the SSD fills, while the windows compute theirs wherever
// they lie. Neither side may see a place change under it: the read's numbers are those of a read alone, the windows' those of
// windows alone, and no expert moves while the path is open.
//
// The pack is made here: a small model with random weights (five MoE layers of 64 experts, a DeltaProduct and a sparse attention
// among its mixers), 12 experts a layer on the card, 16 in RAM, the rest in the file. Needs an integrated GPU (77 elsewhere): on a
// card of its own the CPU computes the experts off it, and its numbers depend on where an expert lies.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/model_format.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

using namespace basalt;
namespace m5 = basalt::models::mistral5;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

// ---- the pack

constexpr int kE = 256, kV = 512, kFF = 512, kLT = 256, kFX = 256, kNE = 64, kUsed = 4, kHeads = 2, kGH = 4, kGN = 3, kConv = 4, kIH = 4;
constexpr char kPattern[] = "MEM-*EME-*EME";
constexpr int kMoe = 5;
constexpr int64_t kContext = 16384;

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint64_t operator()() {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return s;
    }
    float in(float lo, float hi) { return lo + (hi - lo) * (float) ((*this)() >> 40) / (float) (1 << 24); }
} rnd;

struct Pack {
    std::string gguf, tensors;
    void add(const std::string& name, int type, std::vector<int64_t> shape, const std::string& bytes) {
        gguf.resize((gguf.size() + core::kTensorAlign - 1) / core::kTensorAlign * core::kTensorAlign, '\0');
        std::string sh;
        for (const int64_t d : shape) sh += (sh.empty() ? "" : ",") + std::to_string(d);
        tensors += (tensors.empty() ? "\"" : ",\"") + name + "\":{\"type_id\":" + std::to_string(type) + ",\"shape\":[" + sh +
                   "],\"bytes\":" + std::to_string(bytes.size()) + ",\"offset\":" + std::to_string(gguf.size()) + "}";
        gguf += bytes;
    }
    void f32(const std::string& name, int64_t n, float lo, float hi) {
        std::string b((size_t) n * 4, '\0');
        for (int64_t i = 0; i < n; ++i) {
            const float v = rnd.in(lo, hi);
            std::memcpy(b.data() + 4 * i, &v, 4);
        }
        add(name, 0, {n}, b);
    }
    void bf16(const std::string& name, int64_t rows, int64_t cols, float most) {
        std::string b((size_t) (rows * cols) * 2, '\0');
        for (int64_t i = 0; i < rows * cols; ++i) {
            const float v = rnd.in(-most, most);
            std::memcpy(b.data() + 2 * i, (const char*) &v + 2, 2);
        }
        add(name, 30, {cols, rows}, b);
    }
    void mx8(const std::string& name, int64_t rows, int64_t cols) {   // 4 scales, 128 E4M3 codes
        std::string b;
        for (int64_t i = 0; i < rows * cols / 128; ++i) {
            for (int s = 0; s < 4; ++s) b += (char) (121 + (int) (rnd() & 1));
            for (int c = 0; c < 128; ++c) b += (char) ((rnd() & 0x87) | (5 + (rnd() & 3)) << 3);
        }
        add(name, 46, {cols, rows}, b);
    }
};

std::string write_pack(const std::filesystem::path& path) {
    Pack p;
    p.bf16("token_embd", kV, kE, 1.f);
    p.mx8("output", kV, kE);
    p.f32("output_norm", kE, 0.8f, 1.2f);
    p.f32("readout", m5::kStreams, -1.f, 1.f);
    m5::GdpShape gs;
    gs.heads = kGH, gs.n = kGN, gs.conv = kConv;
    const std::string pattern = kPattern;
    for (size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == 'E') continue;
        const std::string b = "blk." + std::to_string(i) + ".";
        const auto ports = [&](const std::string& n) {
            p.f32(b + n + "_read", m5::kStreams, -1.f, 1.f), p.f32(b + n + "_write", m5::kStreams, -1.f, 1.f);
            p.f32(b + n + "_retain", m5::kStreams, -1.f, 1.f);
        };
        if (pattern[i] == '-') {
            p.f32(b + "ffn_norm", kE, 0.8f, 1.2f), ports("ffn");
            p.mx8(b + "ffn_up", kFF, kE), p.mx8(b + "ffn_down", kE, kFF);
            continue;
        }
        p.f32(b + "attn_norm", kE, 0.8f, 1.2f), ports("attn");
        if (pattern[i] == 'M') {
            p.mx8(b + "gdp_in", gs.conv_cols() + gs.out_cols(), kE), p.mx8(b + "gdp_out", kE, gs.out_cols());
            p.bf16(b + "gdp_ab", kGH * (1 + kGN), kE, 0.1f);
            p.f32(b + "gdp_conv", (int64_t) gs.conv_cols() * kConv, -0.5f, 0.5f);
            p.f32(b + "gdp_a_log", kGH, -4.f, -2.f), p.f32(b + "gdp_dt_bias", kGH, -2.f, 0.f), p.f32(b + "gdp_norm", gs.out_cols(), 0.8f, 1.2f);
        } else {
            constexpr int qd = kHeads * m5::kSdsaHeadDim;
            p.mx8(b + "attn_qkv", qd + 2 * m5::kSdsaHeadDim, kE), p.mx8(b + "attn_out", kE, qd), p.mx8(b + "idx_q", kIH * m5::kIdxDim, kE);
            p.bf16(b + "idx_kw", (m5::kIdxDim + kIH + 15) / 16 * 16, kE, 0.1f);
            p.f32(b + "idx_q_norm", kE, 0.8f, 1.2f), p.f32(b + "idx_q_norm_b", kE, -0.1f, 0.1f);
            p.f32(b + "idx_k_norm", m5::kIdxDim, 0.8f, 1.2f), p.f32(b + "idx_k_norm_b", m5::kIdxDim, -0.1f, 0.1f);
        }
        if (i + 1 >= pattern.size() || pattern[i + 1] != 'E') continue;
        p.f32(b + "ffn_norm", kE, 0.8f, 1.2f), ports("ffn"), p.f32(b + "moe_read", m5::kStreams, -1.f, 1.f);
        p.f32(b + "moe_norm", kE, 0.8f, 1.2f), p.f32(b + "moe_router_bias", kNE, -0.01f, 0.01f), p.f32(b + "moe_lat_norm", kLT, 0.8f, 1.2f);
        p.bf16(b + "moe_router", kNE, kE, 0.1f), p.bf16(b + "moe_lat_down", kLT, kE, 0.1f), p.bf16(b + "moe_lat_up", kE, kLT, 0.1f);
        p.mx8(b + "shexp_up", kFX, kE), p.mx8(b + "shexp_down", kE, kFX);
    }
    // the experts: MXFP4 blocks of a scale and 32 values, [up | down]
    constexpr size_t blob = (size_t) kFX * (kLT / 32) * 17 + (size_t) kLT * (kFX / 32) * 17;
    std::string experts((size_t) kMoe * kNE * blob, '\0'), layout = "# experts v3\n";
    for (size_t o = 0; o < experts.size(); o += 17) {
        experts[o] = (char) (120 + (rnd() & 3));
        const uint64_t v[2] = {rnd(), rnd()};
        std::memcpy(experts.data() + o + 1, v, 16);
    }
    for (int l = 0; l < kMoe; ++l)
        layout += std::to_string(l) + " 39 39 " + std::to_string((size_t) l * kNE * blob) + " " + std::to_string(blob) + "\n";
    const auto kv = [](const std::string& k, const std::string& v) { return ",\"mistral5." + k + "\":" + v; };
    const auto n = [](double v) { return std::to_string(v); };
    const auto i = [](int64_t v) { return std::to_string(v); };
    const std::string meta =
        "{\"format\":\"basalt\",\"arch\":\"mistral5\",\"gguf_kv\":{\"general.architecture\":\"mistral5\"" + kv("layer_pattern", "\"" + pattern + "\"") +
        kv("block_count", i((int64_t) pattern.size())) + kv("embedding_length", i(kE)) + kv("feed_forward_length", i(kFF)) + kv("vocab_size", i(kV)) +
        kv("context_length", i(65536)) + kv("attention.layer_norm_rms_epsilon", n(1e-5)) + kv("attention.head_count", i(kHeads)) +
        kv("attention.key_length", i(m5::kSdsaHeadDim)) + kv("attention.indexer.head_count", i(kIH)) + kv("attention.indexer.key_length", i(m5::kIdxDim)) +
        kv("attention.indexer.top_k", i(128)) + kv("attention.indexer.layer_norm_epsilon", n(1e-5)) + kv("gdp.head_count", i(kGH)) +
        kv("gdp.householder_count", i(kGN)) + kv("gdp.conv_kernel", i(kConv)) + kv("gdp.key_length", i(m5::kGdpK)) + kv("gdp.value_length", i(m5::kGdpV)) +
        kv("residual.stream_count", i(m5::kStreams)) + kv("residual.max_forget", n(0.1)) + kv("expert_count", i(kNE)) + kv("expert_used_count", i(kUsed)) +
        kv("expert_feed_forward_length", i(kFX)) + kv("expert_latent_length", i(kLT)) + kv("expert_weights_scale", n(1.0)) + kv("activation_clamp", n(16.0)) +
        "},\"tensors\":{" + p.tensors + "}}";
    const std::pair<const char*, const std::string*> secs[] = {{"meta", &meta}, {"gguf", &p.gguf}, {"experts", &experts}, {"experts.layout", &layout}};
    std::string file((size_t) core::kHeaderBytes, '\0');
    core::FileHeader h{};
    std::memcpy(h.magic, core::kModelMagic, 8);
    h.version = core::kModelVersion;
    h.n_sections = (uint32_t) std::size(secs);
    for (size_t s = 0; s < std::size(secs); ++s) {
        file.resize((file.size() + core::kSectionAlign - 1) / core::kSectionAlign * core::kSectionAlign, '\0');
        core::SectionEntry e{};
        std::snprintf(e.name, sizeof e.name, "%s", secs[s].first);
        e.offset = file.size();
        e.bytes = secs[s].second->size();
        file += *secs[s].second;
        std::memcpy(file.data() + sizeof h + s * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f || std::fwrite(file.data(), 1, file.size(), f) != file.size()) std::exit((std::printf("cannot write the pack\n"), 1));
    std::fclose(f);
    return path.string();
}

// ---- the two sides

using Rows = std::vector<std::vector<float>>;

void must(const model::Result& r, const char* what) {
    if (r.ok()) return;
    std::printf("%s: %s\n", what, r.message.c_str());
    std::exit(1);
}

std::vector<int32_t> tokens(size_t n, uint64_t seed) {
    Rng r{seed * 0x9e3779b97f4a7c15ull + 1};
    std::vector<int32_t> t(n);
    for (int32_t& x : t) x = (int32_t) (r() % kV);
    return t;
}

std::vector<float> window(model::ModelSession& s, const int32_t* t, int n, int64_t pos) {
    std::vector<float> logits((size_t) kV);
    int32_t pick = 0;
    model::DecodeRequest r;
    r.tokens = t, r.n_tokens = n, r.pos = pos, r.next_token = &pick, r.logits = logits.data();
    must(s.decode_window(r), "a window");
    return logits;
}

/// A conversation that writes on: a fixed run of tokens in windows of 1 to 4 rows, and the numbers of each.
struct Writer {
    model::ModelSession& s;
    std::vector<int32_t> text = tokens(4000, 7);
    int64_t pos = 0;
    Rows out;
    explicit Writer(model::ModelSession& session) : s(session) {}
    void next() {
        const int n = 1 + (int) (out.size() % 4);
        out.push_back(window(s, text.data() + pos, n, pos));
        pos += n;
    }
};

struct Read {
    Rows after;                              // the windows behind the read
    std::vector<core::ConversationKv> cells;
};

Read read(model::ModelSession& s, const std::vector<int32_t>& prompt, const std::function<model::OthersTurn(bool)>& turn) {
    model::PrefillRequest r;
    r.tokens = prompt.data();
    r.n_tokens = r.total_tokens = (int) prompt.size();
    r.rows_after = 0;
    r.others = turn != nullptr;
    r.others_turn = turn;
    must(s.prefill_chunk(r), "the read");
    Read out;
    must(s.save_cells(out.cells, (int64_t) prompt.size()), "the cells");
    const std::vector<int32_t> more = tokens(12, 11);
    for (int i = 0; i < 4; ++i) out.after.push_back(window(s, more.data() + 3 * i, 3, (int64_t) prompt.size() + 3 * i));
    return out;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

size_t unlike(const Rows& got, const Rows& want) {
    size_t n = got.size() > want.size() ? got.size() - want.size() : 0;
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) n += !same(got[i], want[i]);
    return n;
}

bool same_cells(const std::vector<core::ConversationKv>& a, const std::vector<core::ConversationKv>& b) {
    return a.size() == 1 && b.size() == 1 && a[0].k == b[0].k;
}

}  // namespace

int main() {
    int devices = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.integrated) {
        std::printf("skip: no integrated GPU\n");
        return 77;
    }
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "basalt_mistral5_read_beside_test.basalt";
    model::LoadRequest req;
    req.paths = {write_pack(file)};
    req.max_context = kContext;
    req.sessions = 2;
    req.spec = 1;
    req.diag_tier_vram = 12;
    req.diag_tier_ram = 16;
    {
        const std::unique_ptr<model::ModelAdapter> adapter = m5::make_adapter();
        model::Started started;
        must(adapter->start(req, started), "the start");
        auto& m = static_cast<m5::Mistral5Model&>(*started.model);
        const core::ExpertTier& tier = *m.tier();
        model::ModelSession &reader = *started.sessions[0], &writing = *started.sessions[1];
        check(tier.main_card_homes() == 12 && tier.spill().experts > 0 && m.stage_places() > 0,
              "12 experts of a layer on the card, " + std::to_string(tier.spill().experts) + " in all only in the file");
        {   // the dense weights: from the head, loaded first, to the last block's shared expert, 256-byte steps and nothing between
            uint64_t sum = 0;
            const auto step = [](uint64_t bytes) { return (bytes + 255) / 256 * 256; };
            for (const auto& [name, t] : m.pack().tensors) sum += name == "token_embd" ? 0 : step(t.bytes);
            const m5::Mx8& last = m.blocks().back().moe.sh_down;
            const auto at = [](const void* p) { return (uint64_t) (uintptr_t) p; };
            const uint64_t span = at(last.w) + step((uint64_t) last.rows * (uint64_t) (last.K / 128) * 132) - at(m.head().w);
            check(span == sum, "the dense weights lie side by side: " + std::to_string(sum) + " bytes, over " + std::to_string(span));
        }

        const auto places = [&] { return std::make_pair(tier.residency_table(), tier.ram_table()); };
        // each side alone
        const std::vector<int32_t> prompts[] = {tokens(3 * m5::PromptPath::kHomeChunk + 500, 3), tokens(1000, 5)};   // every expert once a pass; by use
        Read want[2];
        for (int k = 0; k < 2; ++k) want[k] = read(reader, prompts[k], {});
        Writer alone(writing);
        const auto before = places();
        for (int i = 0; i < 400; ++i) alone.next();
        check(places() != before, "windows by themselves move experts");
        bool finite = true;
        for (const float v : want[0].after.back()) finite = finite && std::isfinite(v);
        check(finite && !same(want[0].after[0], want[0].after[1]) && !same(alone.out[0], alone.out[1]), "the numbers are numbers");
        {
            const Read again = read(reader, prompts[0], {});
            check(unlike(again.after, want[0].after) == 0 && same_cells(again.cells, want[0].cells), "a read alone repeats itself, wherever the experts are now");
        }

        const int64_t floor = (int64_t) (tier.free_floor() >> 20), no_room = 1 << 20;   // MiB kept free on the card
        m.tier()->set_free_floor(no_room);
        const bool asks_outside = writing.kv_room_wanted(kContext) > 0;   // for the experts' room, as other models do
        m.tier()->set_free_floor(floor);
        Writer beside(writing);
        for (int i = 0; i < 20; ++i) beside.next();
        for (int k = 0; k < 2; ++k) {
            const std::string name = k == 0 ? "a pass of several chunks: " : "a pass that reads the experts its rows choose: ";
            int inside = 0, moved = 0;
            std::pair<std::vector<int32_t>, std::vector<int32_t>> open;
            bool asked = false, refused = false;
            const auto turn = [&](bool) {
                if (!m.prompt().began()) return model::OthersTurn::None;
                if (inside == 0) open = places();
                for (int w = 0; w < 3 && beside.out.size() < alone.out.size(); ++w, ++inside) {
                    beside.next();
                    moved += places() != open;
                }
                if (inside >= 6 && !asked && k == 0) {   // the card short of room: the session says so before it is asked for cells
                    asked = true;
                    m.tier()->set_free_floor(no_room);
                    refused = writing.kv_room_wanted(kContext) > 0 && writing.kv_back(kContext).status == model::Status::Refused &&
                              writing.kv_room_wanted(beside.pos) == 0;
                    m.tier()->set_free_floor(floor);
                    refused = refused && writing.kv_room_wanted(kContext) == 0 && writing.kv_back(kContext).ok();
                }
                return model::OthersTurn::Ran;
            };
            const Read got = read(reader, prompts[k], turn);
            check(inside >= 10, name + std::to_string(inside) + " windows of the other session inside it");
            check(moved == 0, name + "no expert moved while the path was open");
            check(unlike(got.after, want[k].after) == 0, name + "the read's next windows have the numbers of a read alone");
            check(same_cells(got.cells, want[k].cells), name + "so have its cells");
            check(unlike(beside.out, alone.out) == 0, name + "the other session's windows have the numbers of windows alone");
            if (k == 0) {
                check(refused, "cells the card lacks inside a read are asked for before");
                check(asks_outside, "and outside a read the room the experts would have to give");
            }
        }
        {   // no read under way, the other session holds cells, and the card has half of a next prompt's room left above the floor
            writing.kv_trim(beside.pos);
            size_t free_b = 0, total_b = 0;
            check(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && m.prompt_room() > 0, "a next prompt has room kept for it");
            m.tier()->set_free_floor((int64_t) ((free_b + tier.ext_bytes() - m.prompt_room() / 2) >> 20));
            const bool refused = writing.kv_back(kContext).status == model::Status::Refused;
            const model::Result last = writing.kv_back_last(kContext);
            m.tier()->set_free_floor(floor);
            check(refused, "a session's cells leave that room alone while the other one holds some");
            check(last.ok(), "a running reply asked last gets it: " + last.message);
        }
        while (beside.out.size() < alone.out.size()) beside.next();
        check(unlike(beside.out, alone.out) == 0, "and after it");
    }
    std::error_code ignored;
    std::filesystem::remove(file, ignored);
    std::printf(g_fail ? "read_beside_windows_test: %d FAILED\n" : "read_beside_windows_test: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
