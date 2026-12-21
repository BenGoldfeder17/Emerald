// src/models/nemotronh/meta.hpp - Nemotron-H pack metadata validation & description (host-only, no CUDA dependency).
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::nemotronh {

inline constexpr const char* kArch = "nemotronh";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string key_s(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->s : std::string{};
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    const uint64_t n_layers = key_u(g, "block_count");
    if (n_layers == 0) return std::string("missing or zero ") + kArch + ".block_count";
    if (key_u(g, "embedding_length") == 0) return std::string("missing or zero ") + kArch + ".embedding_length";
    const std::string pat = key_s(g, "hybrid_pattern");
    if (pat.size() != n_layers)
        return std::string("missing or wrong-length ") + kArch + ".hybrid_pattern";
    bool has_m = false, has_a = false, has_e = false, has_d = false;
    for (char c : pat) {
        if (c == 'M') has_m = true;
        else if (c == '*') has_a = true;
        else if (c == 'E') has_e = true;
        else if (c == '-') has_d = true;
        else return std::string("unknown layer symbol '") + c + "' in " + kArch + ".hybrid_pattern";
    }
    if (has_m) {
        for (const char* k : {"ssm.head_count", "ssm.head_dim", "ssm.group_count", "ssm.state_size", "ssm.conv_kernel"})
            if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    }
    if (has_a) {
        for (const char* k : {"attention.head_count", "attention.head_count_kv", "attention.key_length"})
            if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    }
    if (has_e) {
        for (const char* k : {"expert_count", "expert_used_count", "expert_feed_forward_length",
                              "shared_expert_feed_forward_length"})
            if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    }
    if (has_d && key_u(g, "feed_forward_length") == 0)
        return std::string("missing or zero ") + kArch + ".feed_forward_length";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = key_u(g, "shared_expert_feed_forward_length") > 0 ? 1 : 0;
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::nemotronh
