// src/models/nemotronh/drafter_load.cpp - the drafter's shape from meta.dflash2 and its weights to the card: the section's
// bytes as stored (NVFP4 planes and BF16 rows), the norms' and base kernels' BF16 values as fp32 (exact).
#include "models/nemotronh/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/platform/file.hpp"
#include "models/nemotronh/model.hpp"

namespace basalt::models::nemotronh {

using core::Json;

bool read_draft_geometry(const Json& meta, const core::ModelFile::Section* sec, Geometry& g, std::string& err) {
    g.draft = {};
    const Json* d = meta.get("dflash2");
    if (d == nullptr || !d->is_object()) return true;   // a pack without a drafter
    DraftGeometry x;
    std::string missing;
    const auto num = [&](const char* k) -> double {
        const Json* j = d->get(k);
        if ((!j || !j->is_number()) && missing.empty()) missing = k;
        return j && j->is_number() ? j->num() : 0.0;
    };
    const auto whole = [&](const char* k, int most) {
        const double v = num(k);
        if (missing.empty() && !(v >= 0 && v <= most && v == (double) (int64_t) v)) missing = k;
        return missing.empty() ? (int) v : 0;
    };
    x.layers = whole("layers", 64);
    x.block = whole("block", 16);
    x.mask_id = whole("mask_token_id", g.n_vocab - 1);
    x.window = whole("window", 1 << 20);
    x.n_head = whole("heads", 256);
    x.n_kv = whole("kv_heads", 256);
    x.hd = whole("head_dim", 256);
    x.n_ff = whole("ff", 1 << 20);
    x.conv_group = whole("conv_group", g.n_embd);
    x.rank = whole("rank", 1 << 14);
    x.top_k = whole("top_k", kernels::kLogprobMaxTop);
    x.theta = (float) num("rope_theta");
    x.eps = (float) num("eps");
    const Json* causal = d->get("causal");
    const Json* t = d->get("target_layers");
    if (missing.empty() && (!causal || causal->type != Json::Type::Bool)) missing = "causal";
    if (missing.empty() && (!t || !t->is_array() || t->items.empty() || t->count != t->items.size())) missing = "target_layers";
    if (!missing.empty() || !sec) {
        err = missing.empty() ? "the dflash2 section is missing" : "meta.dflash2 has no usable " + missing;
        return false;
    }
    x.causal = causal->b;
    for (const Json& l : t->items) {
        if (!l.is_number() || l.num() < 0 || l.num() >= g.n_layers) {
            err = "meta.dflash2: a target layer outside the model";
            return false;
        }
        x.taps.push_back((int) l.num());
    }
    if (x.layers < 1 || x.block < 2 || x.window < 64 || x.n_kv < 1 || x.n_head < 1 || x.n_head % x.n_kv != 0 ||
        x.n_head / x.n_kv > kernels::kGqaMaxGroup || x.hd != 128 || x.n_ff < 128 || x.conv_group < 1 || g.n_embd % x.conv_group != 0 ||
        x.rank < 32 || x.rank % 32 != 0 || x.top_k < 1 || x.taps.size() > 16 || !(x.theta > 0) || !(x.eps > 0)) {
        err = "meta.dflash2: a drafter shape the engine does not run";
        return false;
    }
    x.bytes = sec->bytes;
    g.draft = std::move(x);
    return true;
}

core::PackBefore pack_before(const core::ModelFile& file) {
    core::PackBefore was;
    const Json* d = file.meta().get("dflash2");
    const Json* b = d ? d->get("base") : nullptr;
    const auto num = [&](const char* k) -> uint64_t {
        const Json* j = b ? b->get(k) : nullptr;
        return j && j->is_number() && j->num() > 0 ? (uint64_t) j->num() : 0;
    };
    const uint64_t bytes = num("bytes"), at = num("offset"), n = num("sample");
    if (bytes == 0 || at == 0 || n == 0 || n > (1u << 20)) return was;
    std::string err;
    was.head.resize((size_t) n);
    was.tail.resize((size_t) n);
    const core::FileRange r = file.range("dflash2");
    if (!core::read_range_at(r, at, was.head.data(), n, err) || !core::read_range_at(r, at + n, was.tail.data(), n, err)) return {};
    was.bytes = bytes;
    return was;
}

bool NemotronHModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    const core::ModelFile::Section* sec = pack_.file.find("dflash2");
    const Json* tens = pack_.file.meta().get("dflash2")->get("tensors");
    if (!sec || !tens || !tens->is_object()) {
        err = "meta.dflash2 has no tensor table";
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(device_buf(sec->bytes));
    if (!base) {
        err = "out of device memory for the drafter";
        return false;
    }
    weight_bytes_ += sec->bytes;

    // a tensor's place and stored type, its bytes those of `elems` values
    const auto at = [&](const std::string& name, uint64_t elems, bool& nvfp4) -> const uint8_t* {
        const Json* t = tens->get(name);
        const Json *ty = t ? t->get("type") : nullptr, *o = t ? t->get("offset") : nullptr, *b = t ? t->get("bytes") : nullptr;
        nvfp4 = ty && ty->is_string() && ty->s == "NVFP4_PLANES";
        const uint64_t want = nvfp4 ? elems / 64 * 36 : elems * 2;
        if (!ty || !(nvfp4 || ty->s == "BF16") || !o || !b || !o->is_number() || b->u64() != want || o->u64() % 16 != 0 ||
            o->u64() > sec->bytes || want > sec->bytes - o->u64()) {
            if (err.empty()) err = "the drafter's " + name + " is missing or not of the size and type the engine reads";
            return nullptr;
        }
        return base + o->u64();
    };
    const auto to_device = [&](const std::vector<float>& v) -> const float* {
        float* p = static_cast<float*>(device_buf(v.size() * 4));
        if (!p || core::device_copy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (err.empty()) err = "out of device memory for the drafter";
            return nullptr;
        }
        weight_bytes_ += v.size() * 4;
        return p;
    };
    const auto mat = [&](const std::string& name, int64_t rows, int64_t cols) {
        DraftMat m;
        int64_t K = cols;
        const Json* t = tens->get(name);
        const Json *ty = t ? t->get("type") : nullptr, *k = t ? t->get("k") : nullptr;
        bool nvfp4 = ty && ty->is_string() && ty->s == "NVFP4_PLANES";
        if (nvfp4) {   // zero columns to whole chunks, stored with it (dflash2_attach.py, PAD_K)
            K = k && k->is_number() ? (int64_t) k->u64() : K;
            if (K != padded_k(K) || K < cols || K - cols >= 256) {
                if (err.empty()) err = "the drafter's " + name + " is stored with columns the engine does not run";
                return m;
            }
        }
        m.w = at(name, (uint64_t) rows * (uint64_t) K, nvfp4);
        m.rows = rows;
        m.K = K;
        if (!m.w || !nvfp4) return m;
        const Json* sc = t->get("scale");
        if (!sc || !sc->is_number() || !kernels::nvfp4p::fits(rows, K)) {
            if (err.empty()) err = "the drafter's " + name + " lacks its scale or has a shape the engine does not run";
            return m;
        }
        m.fmt = kernels::wgemm::Format::Nvfp4;
        m.scale = to_device({(float) sc->num()});
        return m;
    };
    const auto f32 = [&](const std::string& name, int64_t n) -> const float* {
        bool nvfp4 = false;
        const uint8_t* p = at(name, (uint64_t) n, nvfp4);
        if (!p || nvfp4) {
            if (err.empty()) err = "the drafter's " + name + " is not BF16";
            return nullptr;
        }
        std::vector<uint16_t> raw((size_t) n);
        if (!platform::pread_all(fd_, raw.data(), raw.size() * 2, sec->offset + (uint64_t) (p - base))) {
            if (err.empty()) err = "cannot read the drafter's " + name;
            return nullptr;
        }
        std::vector<float> v((size_t) n);
        for (int64_t i = 0; i < n; ++i) v[(size_t) i] = kernels::f32_from_bf16(raw[(size_t) i]);
        return to_device(v);
    };

    auto w = std::make_unique<DraftWeights>();
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    w->fc = mat("fc.weight", E, (int64_t) d.taps.size() * E);
    w->hidden_norm = f32("hidden_norm.weight", E);
    w->norm = f32("norm.weight", E);
    w->sel_h = mat("candidate_selector.hidden_projection.weight", d.rank, E);
    if (tens->get("head.weight")) {
        w->head = mat("head.weight", g.n_vocab, E);
        if (w->head.fmt != kernels::wgemm::Format::Nvfp4 && err.empty()) err = "the drafter's head.weight is not NVFP4";
    }
    w->pred = reinterpret_cast<const uint16_t*>(mat("candidate_selector.predecessor_codebook", g.n_vocab, d.rank).w);
    w->succ = reinterpret_cast<const uint16_t*>(mat("candidate_selector.successor_codebook", g.n_vocab, d.rank).w);
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer L;
        const std::string b = "layers." + std::to_string(l) + ".";
        L.q = mat(b + "self_attn.q_proj.weight", qd, E);
        L.k = mat(b + "self_attn.k_proj.weight", kd, E);
        L.v = mat(b + "self_attn.v_proj.weight", kd, E);
        L.o = mat(b + "self_attn.o_proj.weight", E, qd);
        L.gate = mat(b + "mlp.gate_proj.weight", d.n_ff, E);
        L.up = mat(b + "mlp.up_proj.weight", d.n_ff, E);
        L.down = mat(b + "mlp.down_proj.weight", E, d.n_ff);
        L.conv_a = mat(b + "attention_conv.kernel_projection.weight", dyn, E);
        L.conv_f = mat(b + "mlp_conv.kernel_projection.weight", dyn, E);
        L.attn_norm = f32(b + "input_layernorm.weight", E);
        L.ffn_norm = f32(b + "post_attention_layernorm.weight", E);
        L.q_norm = f32(b + "self_attn.q_norm.weight", d.hd);
        L.k_norm = f32(b + "self_attn.k_norm.weight", d.hd);
        L.base_a = f32(b + "attention_conv.base_kernel", 4 * E);
        L.base_f = f32(b + "mlp_conv.base_kernel", 4 * E);
        for (const DraftMat* m : {&w->fc, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down})   // the rows are readied for these
            if (m->fmt != kernels::wgemm::Format::Nvfp4 && err.empty())
                err = "the drafter's layer " + std::to_string(l) + " stores a projection in a format the engine does not run";
        w->layers.push_back(L);
        if (!err.empty()) return false;
    }
    if (!err.empty()) return false;
    core::LoadItem it;   // (last: a drafter refused above leaves nothing to read)
    it.file = file;
    it.off = sec->offset;
    it.bytes = sec->bytes;
    it.dev = base;
    it.device = device_;
    reads.add(it);
    std::string taps;
    for (const int t : d.taps) taps += (taps.empty() ? "" : ",") + std::to_string(t);
    basalt::log::info("basalt nemotronh", "drafter: DFlash 2, %d layers after layers %s, blocks of %d, window %d%s, %.2f GiB on the card",
                      d.layers, taps.c_str(), d.block, d.window, d.causal ? ", causal" : "", (double) sec->bytes / (double) (1ull << 30));
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::nemotronh
