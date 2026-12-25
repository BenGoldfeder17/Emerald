// src/models/nemotronh/pack.cpp - reads a Nemotron-H .basalt pack's meta section and experts.layout.
#include "models/nemotronh/pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <sstream>

namespace basalt::models::nemotronh {
namespace {

using core::Json;

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "nemotronh") {
        err = path + ": not a nemotronh pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto req_k = [&](const std::string& s) -> const Json* {
        const Json* j = kv->get("nemotronh." + s);
        if (!j && missing.empty()) missing = "nemotronh." + s;
        return j;
    };
    auto opt = [&](const std::string& s) -> const Json* { return kv->get("nemotronh." + s); };
    auto num = [&](const std::string& s, bool required = true, double def = 0.0) -> double {
        const Json* j = required ? req_k(s) : opt(s);
        return j && j->is_number() ? j->num() : def;
    };

    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.rms_eps = (float) num("layer_norm_rms_epsilon", false, 1e-5);
    g.context_length = (int64_t) num("context_length", false, 1048576.0);
    if (const Json* cb = opt("ssm.use_conv_bias"); cb && cb->type == Json::Type::Bool) g.use_conv_bias = cb->b;
    if (const Json* pat = req_k("hybrid_pattern"); pat && pat->is_string()) g.pattern = pat->s;
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;

    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (g.n_layers <= 0 || (int) g.pattern.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd <= 0 || g.n_embd % 128 != 0) {
        err = path + ": meta.gguf_kv's nemotronh geometry is incomplete or unaligned (embedding_length must be a multiple of 128)";
        return false;
    }

    g.kinds.resize((size_t) g.n_layers);
    g.kind_idx.resize((size_t) g.n_layers);
    g.n_mamba = g.n_moe = g.n_attn = g.n_mlp = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        switch (g.pattern[(size_t) l]) {
            case 'M': g.kinds[(size_t) l] = LayerKind::Mamba; g.kind_idx[(size_t) l] = g.n_mamba++; break;
            case 'E': g.kinds[(size_t) l] = LayerKind::Moe;   g.kind_idx[(size_t) l] = g.n_moe++;   break;
            case '*': g.kinds[(size_t) l] = LayerKind::Attn;  g.kind_idx[(size_t) l] = g.n_attn++;  break;
            case '-': g.kinds[(size_t) l] = LayerKind::Mlp;   g.kind_idx[(size_t) l] = g.n_mlp++;   break;
            default:
                err = path + ": invalid symbol '" + std::string(1, g.pattern[(size_t) l]) + "' in nemotronh.hybrid_pattern";
                return false;
        }
    }

    if (g.n_mamba > 0) {
        g.mamba.n_heads = (int) num("ssm.head_count");
        g.mamba.head_dim = (int) num("ssm.head_dim");
        g.mamba.n_groups = (int) num("ssm.group_count");
        g.mamba.d_state = (int) num("ssm.state_size");
        g.mamba.conv_kernel = (int) num("ssm.conv_kernel");
    }
    if (g.n_attn > 0) {
        g.attn.n_head = (int) num("attention.head_count");
        g.attn.n_kv = (int) num("attention.head_count_kv");
        g.attn.hd = (int) num("attention.key_length");
    }
    if (g.n_moe > 0) {
        g.n_expert = (int) num("expert_count");
        g.n_used = (int) num("expert_used_count");
        g.n_ff_exp = (int) num("expert_feed_forward_length");
        g.n_ff_shared = (int) num("shared_expert_feed_forward_length");
        g.routed_scale = (float) num("routed_scaling_factor", false, 2.5);
    }
    if (g.n_mlp > 0) {
        g.n_ff = (int) num("feed_forward_length");
    }
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }

    if (g.n_mamba > 0) {
        const MambaShape& ms = g.mamba;
        if (ms.n_heads <= 0 || ms.head_dim <= 0 || (ms.head_dim & 3) != 0 || ms.n_groups <= 0 ||
            (ms.n_heads % ms.n_groups) != 0 || (ms.d_state != 16 && ms.d_state != 32 && ms.d_state != 64 && ms.d_state != 128) ||
            ms.conv_kernel < 2 || ms.conv_kernel > 8 || (ms.d_inner() % 128) != 0 || (ms.conv_dim() % 128) != 0) {
            err = path + ": unsupported Mamba-2 geometry in nemotronh pack";
            return false;
        }
    }
    if (g.n_attn > 0) {
        const AttnShape& as = g.attn;
        const int G = as.n_kv > 0 ? as.n_head / as.n_kv : 0;
        if (as.hd != 128 || as.n_kv < 1 || (as.n_head % as.n_kv) != 0 || as.n_head > kMaxHeads ||
            G < 1 || G > kMaxGroup || (G & (G - 1)) != 0) {
            err = path + ": unsupported attention geometry in nemotronh pack (needs hd=128, power-of-two GQA <= 16)";
            return false;
        }
    }
    if (g.moe()) {
        if (g.n_expert > 256 || g.n_used < 1 || g.n_used > 16 || g.n_ff_exp <= 0 || (g.n_ff_exp % 128) != 0 ||
            g.n_ff_shared <= 0 || (g.n_ff_shared % 128) != 0) {
            err = path + ": unsupported MoE geometry in nemotronh pack (widths must be multiples of 128)";
            return false;
        }
    }
    if (g.n_mlp > 0 && (g.n_ff <= 0 || (g.n_ff % 128) != 0)) {
        err = path + ": dense MLP feed_forward_length must be a positive multiple of 128";
        return false;
    }

    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }

    // a drafter this engine does not run is no reason not to run the model
    if (!read_draft_geometry(meta, p.file.find("dflash2"), g, p.no_drafter)) g.draft = {};

    if (!g.moe()) return true;
    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    p.experts.assign((size_t) g.n_moe, ExpertLayer{});
    std::vector<bool> seen((size_t) g.n_moe, false);
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, dt;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> dt >> off >> by) || l < 0 || l >= g.n_layers ||
            g.kinds[(size_t) l] != LayerKind::Moe) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        const int m = g.kind_idx[(size_t) l];
        if (seen[(size_t) m]) {
            err = "experts.layout: duplicate layer " + std::to_string(l);
            return false;
        }
        p.experts[(size_t) m] = {(int) l, (int) gu, (int) dt, off, by};
        seen[(size_t) m] = true;
    }
    for (int m = 0; m < g.n_moe; ++m) {
        if (!seen[(size_t) m]) {
            err = "experts.layout is missing a MoE layer entry";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::nemotronh
