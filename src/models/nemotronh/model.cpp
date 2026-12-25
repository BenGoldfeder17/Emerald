// src/models/nemotronh/model.cpp - loads a Nemotron-H .basalt pack and plans its VRAM/KV/expert placement.
#include "models/nemotronh/model.hpp"

#include "models/nemotronh/drafter.hpp"
#include "models/nemotronh/experts.hpp"
#include "models/nemotronh/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace basalt::models::nemotronh {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4 = 40;
constexpr int kTypeF8 = 44;
constexpr uint64_t kSessionOwn = 16 * kMiB;

KvType parse_kv(const std::string& kv) {
    if (kv == "int8") return KvType::Int8;
    if (kv == "fp8") return KvType::F8;
    return KvType::F16;
}

const char* kv_name(KvType kv) {
    return kv == KvType::Int8 ? "int8" : kv == KvType::F8 ? "fp8" : "fp16";
}

uint64_t align256(uint64_t n) { return (n + 255) & ~(uint64_t) 255; }

}  // namespace

std::vector<uint64_t> pool_cell_sizes(const Geometry& g, KvType kv) {
    std::vector<uint64_t> per;
    if (g.n_attn <= 0) return per;
    const uint64_t cell = (uint64_t) g.attn.n_kv * (uint64_t) kv_head_bytes(kv, g.attn.hd);
    per.reserve((size_t) g.n_attn * 2);
    for (int i = 0; i < g.n_attn; ++i) {
        per.push_back(cell);
        per.push_back(cell);
    }
    return per;
}

uint64_t pool_fixed_bytes(const Geometry& g, int rec_rows) {
    uint64_t sum = 0;
    sum += align256((uint64_t) rec_rows * (uint64_t) g.n_vocab * 4);   // logits
    if (g.n_mamba > 0) {
        const uint64_t ssm = (uint64_t) g.n_mamba * (uint64_t) g.mamba.ssm_floats() * 4;
        const uint64_t conv = (uint64_t) g.n_mamba * (uint64_t) g.mamba.conv_state_floats() * 4;
        const uint64_t rec_conv = (uint64_t) g.n_mamba * (uint64_t) rec_rows * (uint64_t) g.mamba.conv_dim() * 4;
        const uint64_t rec_dt = (uint64_t) g.n_mamba * (uint64_t) rec_rows * (uint64_t) g.mamba.n_heads * 4;
        sum += align256(ssm) * 2 + align256(conv) + align256(rec_conv) * 2 + align256(rec_dt);
    }
    return sum + draft_session_bytes(g) + 4096;
}

uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv, int rec_rows) {
    uint64_t pos_b = 0;
    for (const uint64_t c : pool_cell_sizes(g, kv)) pos_b += (c + 15) & ~(uint64_t) 15;
    return pool_fixed_bytes(g, rec_rows) + (uint64_t) context * pos_b;
}

uint64_t shared_bytes(const Geometry& g, int sessions) {
    const uint64_t R = (uint64_t) window_rows(sessions, true);
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t m_in = g.n_mamba > 0 ? (uint64_t) g.mamba.in_cols() : 0;
    const uint64_t m_cd = g.n_mamba > 0 ? (uint64_t) g.mamba.conv_dim() : 0;
    const uint64_t m_di = g.n_mamba > 0 ? (uint64_t) g.mamba.d_inner() : 0;
    const uint64_t qd = g.n_attn > 0 ? (uint64_t) g.attn.n_head * (uint64_t) g.attn.hd : 0;
    const uint64_t kd = g.n_attn > 0 ? (uint64_t) g.attn.n_kv * (uint64_t) g.attn.hd : 0;
    const uint64_t ffn = (uint64_t) std::max(g.n_ff_shared, g.n_ff);
    const uint64_t wide = std::max<uint64_t>({E, m_in, qd, ffn});
    uint64_t dec = R * (4 * E + wide + m_cd + m_di + qd + 2 * kd + 128) * 4;
    if (g.n_attn > 0) dec += attn_scratch_floats(kRows, g.attn.n_head, g.attn.hd) * 4;
    if (g.moe()) dec += R * (uint64_t) g.n_used * (E * 4 + (uint64_t) g.n_ff_exp * 16) + (32ull << 20);
    if (sessions > 1) dec += R * (uint64_t) g.n_vocab * 4;
    if (g.draft.layers > 0) {
        DraftScratch s;
        alignas(16) static uint8_t mark[16];
        lay_draft(s, g, [&](size_t bytes) -> void* {
            dec += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
            return mark;
        });
    }
    return dec + PromptPath::bytes(g) + 64 * kMiB;
}

core::KvFloorShape kv_floor_shape(const Geometry& g, const std::vector<ExpertLayer>& experts, KvType kv, int64_t context, int sessions,
                                  uint64_t gran) {
    uint64_t pos_b = 0;
    for (const uint64_t c : pool_cell_sizes(g, kv)) pos_b += (c + 15) & ~(uint64_t) 15;
    const uint64_t fixed = pool_fixed_bytes(g);
    core::KvFloorShape s;
    s.plan.slots = std::max(sessions, 1);
    s.plan.context = context;
    s.plan.conv = [=](int64_t p) {
        return core::kv_pages(fixed, gran) + core::kv_pages((uint64_t) std::min(p, context) * pos_b, gran);
    };
    if (g.moe()) {
        core::ExpertTierSpec ls;
        ls.top_k = g.n_used;
        uint64_t slot = 0;
        for (const ExpertLayer& el : experts) {
            core::ExpertTierSpec::Layer lay;
            lay.blob_bytes = el.blob_bytes;
            ls.layers.push_back(lay);
            slot = std::max<uint64_t>(slot, align256(el.blob_bytes));
        }
        core::ExpertTier::Reserve lr;
        lr.copies = 2 * (uint64_t) g.n_expert * slot;
        s.after = core::ExpertTier::least_free(ls, lr);
    }
    return s;
}

namespace {

// The model's weights on the card, without the experts; the token embedding lies in mapped RAM.
uint64_t card_weights(const Pack& pack, uint64_t drafter) {
    uint64_t n = core::cuda_malloc_bytes(drafter);
    for (const auto& [name, t] : pack.tensors)
        if (name != "token_embd.weight") n += core::cuda_malloc_bytes(t.bytes);
    return n;
}

// The drafter runs only while every expert is on the card (Session::drafts). Where its weights and scratch would push experts
// off a card with `free_b` bytes free, the start leaves it in the file and the experts keep the room.
bool drafter_fits(const Pack& pack, const model::LoadRequest& req, KvType kv, int64_t context, uint64_t free_b) {
    const Geometry& g = pack.geo;
    if (!g.moe()) return true;
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kNemotronhReserve.mib, 0);
    const int sessions = std::max(req.sessions, 1);
    uint64_t experts = 0;
    for (const ExpertLayer& el : pack.experts) experts += align256(el.blob_bytes) * (uint64_t) g.n_expert;
    if (req.diag_tier_vram >= 0 && req.diag_tier_vram < g.n_expert) return false;
    if (req.expert_cache > 0 && req.expert_cache / g.n_moe < g.n_expert) return false;
    const uint64_t need = card_weights(pack, g.draft.bytes) + shared_bytes(g, sessions) + (uint64_t) reserve.mib * kMiB + kSessionOwn +
                          session_bytes(g, context, kv) + experts;
    if (need > free_b) return false;
    const core::KvFloorShape shape =
        kv_floor_shape(g, pack.experts, kv, context, sessions, core::vmm::supported() ? core::vmm::granularity() : 0);
    std::vector<model::KvFloorLaid> laid;
    (void) model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(context)}}, laid);
    return laid[0].extra + 64 * kMiB <= free_b - need;   // (an estimate: the start measures again once the weights are in)
}

}  // namespace

NemotronHModel::NemotronHModel() = default;

NemotronHModel::~NemotronHModel() {
    experts_.reset();
    tier_.reset();
    if (clear_stream_) cudaStreamDestroy(clear_stream_);
    if (tier_rows_) cudaFreeHost(tier_rows_);
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* NemotronHModel::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<uint64_t>(bytes, 16)) != cudaSuccess) return nullptr;
    dev_.push_back(p);
    return p;
}

float* NemotronHModel::small_f32(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of the expected size" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<float*>(p);
}

uint16_t* NemotronHModel::small_bf16(const std::string& name, uint64_t elems, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != elems * 2) {
        err = name + (t ? " is not BF16 of the expected size" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<uint16_t*>(p);
}

bool NemotronHModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                         std::string& err, bool per_row) {
    const TensorRef* t = pack_.find(name + ".weight");
    const uint64_t want = (uint64_t) rows * (uint64_t) K;
    if (!t || t->type != kTypeF8 || t->bytes != want || t->shape.size() != 2 || (int64_t) t->shape[0] != K ||
        (int64_t) t->shape[1] != rows) {
        err = name + ".weight" + (t ? " is not F8_E4M3 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", per_row ? (uint64_t) rows : 1, reads, file, err);
    return m.scale != nullptr;
}

ExpertRoom NemotronHModel::expert_room() const {
    ExpertRoom r;
    for (const ExpertLayer& el : pack_.experts) {
        const uint64_t slot = align256(el.blob_bytes);
        r.one_each += slot;
        r.slot = std::max(r.slot, slot);
    }
    return r;
}

bool NemotronHModel::open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const ExpertRoom room = expert_room();
    const uint64_t left = free_b > need ? free_b - need : 0;
    const uint64_t all = 2 * (uint64_t) g.n_expert * room.slot;
    int64_t h = 0;
    if (left >= (uint64_t) g.n_expert * room.one_each) h = g.n_expert;
    else if (left > all && room.one_each > 2 * room.slot) h = (int64_t) ((left - all) / (room.one_each - 2 * room.slot));
    h = std::min<int64_t>(h, g.n_expert);
    if (req.expert_cache > 0) h = std::min<int64_t>(h, req.expert_cache / g.n_moe);
    if (req.diag_tier_vram >= 0) h = std::min<int64_t>(h, req.diag_tier_vram);
    stage_slot_ = room.slot;

    core::ExpertTierSpec s;
    s.area = "basalt nemotronh";
    s.name = "nemotronh";
    s.n_layers = g.n_moe;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.relu2 = std::numeric_limits<float>::infinity();
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.vram_reserve_mib = 0;
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.keep_homes = true;

    if (cudaHostAlloc((void**) &tier_rows_, (size_t) kMoePairs * (size_t) g.n_embd * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    core::ExpertTier::Reserve res;
    res.copies = need + 2 * (uint64_t) (g.n_expert - h) * room.slot;
    res.homes = res.beside_homes = need;
    res.per_off = 2 * room.slot;
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = (int) (g.n_expert - tier_->main_card_homes());
    return true;
}

model::Result NemotronHModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                   std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "nemotronh: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "nemotronh: " + err};
    flags_ = req;
    desc_.pack_before = pack_before(pack_.file);
    if (!req.draft) pack_.geo.draft = {};   // --spec 0: the drafter stays in the file
    const auto no_drafter = [](const std::string& why) {
        basalt::log::warn("basalt nemotronh", "the pack's drafter stays in the file, the model runs without it: %s", why.c_str());
    };
    if (req.draft && !pack_.no_drafter.empty()) no_drafter(pack_.no_drafter);
    cudaGetDevice(&device_);
    kv_ = parse_kv(req.kv);
    if (pack_.geo.draft.layers > 0) {
        size_t free_now = 0, total = 0;
        basalt::core::gpu_mem_info(&free_now, &total);
        if (!drafter_fits(pack_, req, kv_, req.max_context > 0 ? req.max_context : kDefaultContext, free_now)) {
            pack_.geo.draft = {};
            basalt::log::info("basalt nemotronh", "the drafter stays in the file: it runs with every expert on the card, and beside it they do not fit");
        }
    }

    const Geometry& g = pack_.geo;
    desc_.arch = "nemotronh";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_ff_shared > 0 ? 1 : 0;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }

    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "nemotronh: cannot open " + path};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "nemotronh: " + e}; };
    const int64_t E = g.n_embd, V = g.n_vocab;

    {
        const TensorRef* t = pack_.find("token_embd.weight");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * (uint64_t) E * 2)
            return fail("token_embd.weight is not BF16 [n_embd][n_vocab]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt nemotronh", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    if (!mat("output", V, E, reads, file, head_, err, true)) return fail(err);
    if (!(output_norm_ = small_f32("output_norm.weight", (uint64_t) E, reads, file, err))) return fail(err);
    if (g.draft.layers > 0) {
        const size_t bufs = dev_.size();
        const uint64_t bytes = weight_bytes_;
        if (!load_drafter(reads, file, err)) {
            for (; dev_.size() > bufs; dev_.pop_back()) cudaFree(dev_.back());
            weight_bytes_ = bytes;
            pack_.geo.draft = {};
            no_drafter(err);
            err.clear();
        }
    }

    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.clear();
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        w.kind = g.kinds[(size_t) l];
        w.kind_idx = g.kind_idx[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        const uint64_t before = weight_bytes_;

        if (!(w.norm = small_f32(b + "norm.weight", (uint64_t) E, reads, file, err))) return fail(err);

        if (w.kind == LayerKind::Mamba) {
            const MambaShape& ms = g.mamba;
            if (!mat(b + "mamba_in", ms.in_cols(), E, reads, file, w.mamba_in, err) ||
                !(w.mamba_dt = small_bf16(b + "mamba_dt.weight", (uint64_t) ms.n_heads * (uint64_t) E, reads, file, err)) ||
                !mat(b + "mamba_out", E, ms.d_inner(), reads, file, w.mamba_out, err) ||
                !(w.conv_w = small_f32(b + "ssm_conv1d.weight", (uint64_t) ms.conv_dim() * (uint64_t) ms.conv_kernel, reads, file, err)) ||
                (g.use_conv_bias && !(w.conv_b = small_f32(b + "ssm_conv1d.bias", (uint64_t) ms.conv_dim(), reads, file, err))) ||
                !(w.ssm_a = small_f32(b + "ssm_a", (uint64_t) ms.n_heads, reads, file, err)) ||
                !(w.dt_bias = small_f32(b + "ssm_dt.bias", (uint64_t) ms.n_heads, reads, file, err)) ||
                !(w.ssm_d = small_f32(b + "ssm_d", (uint64_t) ms.n_heads, reads, file, err)) ||
                !(w.ssm_norm = small_f32(b + "ssm_norm.weight", (uint64_t) ms.d_inner(), reads, file, err)))
                return fail(err);
        } else if (w.kind == LayerKind::Attn) {
            const int64_t qd = (int64_t) g.attn.n_head * g.attn.hd;
            const int64_t kd = (int64_t) g.attn.n_kv * g.attn.hd;
            if (!mat(b + "attn_q", qd, E, reads, file, w.q, err) ||
                !mat(b + "attn_k", kd, E, reads, file, w.k, err) ||
                !mat(b + "attn_v", kd, E, reads, file, w.v, err) ||
                !mat(b + "attn_output", E, qd, reads, file, w.o, err))
                return fail(err);
        } else if (w.kind == LayerKind::Moe) {
            if (!(w.router = small_f32(b + "ffn_gate_inp.weight", (uint64_t) g.n_expert * (uint64_t) E, reads, file, err)) ||
                !(w.router_bias = small_f32(b + "ffn_gate_inp.bias", (uint64_t) g.n_expert, reads, file, err)) ||
                !mat(b + "ffn_up_shexp", g.n_ff_shared, E, reads, file, w.shared_up, err) ||
                !mat(b + "ffn_down_shexp", E, g.n_ff_shared, reads, file, w.shared_down, err))
                return fail(err);
            const ExpertLayer& el = pack_.experts[(size_t) w.kind_idx];
            if (el.gu_type != kTypeNvfp4 || el.d_type != kTypeNvfp4)
                return fail("experts at layer " + std::to_string(l) + " must be NVFP4");
            basalt::kernels::NativeExpertLayout L = basalt::kernels::native_expert_layout(el.gu_type, el.d_type, E, g.n_ff_exp);
            basalt::kernels::native_expert_gateless(L, std::numeric_limits<float>::infinity());
            if (el.blob_bytes != L.bytes)
                return fail("experts.layout: blob_bytes mismatch at layer " + std::to_string(l));
            w.gu_type = el.gu_type;
            w.d_type = el.d_type;
            w.blob_bytes = el.blob_bytes;
        } else {
            if (!mat(b + "ffn_up", g.n_ff, E, reads, file, w.mlp_up, err) ||
                !mat(b + "ffn_down", E, g.n_ff, reads, file, w.mlp_down, err))
                return fail(err);
        }
        layer_bytes_.push_back(weight_bytes_ - before);
    }

    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 128 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 128 .. " + std::to_string(g.context_length));

    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kNemotronhReserve.mib, 0);
    program::log_vram_reserve("basalt nemotronh", reserve);
    const uint64_t spare = (uint64_t) reserve.mib * kMiB;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    pool_spare_ = spare;

    const uint64_t one_conv = shared_bytes(g, (int) n_sess) + spare + kSessionOwn + session_bytes(g, want, kv_);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (req.kv_floor != 0 && gran == 0)
        return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs driver virtual memory management");
    kv_floor_ = req.kv_floor;
    floor_shape_ = kv_floor_shape(g, pack_.experts, kv_, want, (int) n_sess, gran);
    if (one_conv > free_b) {
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " +
                                                            std::to_string(one_conv >> 20) + " MiB, " +
                                                            std::to_string(free_b >> 20) + " MiB available; lower --max-context or use --kv int8")};
    }
    const uint64_t one_cells = floor_shape_.plan.conv(want);
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_, free_b - one_conv, UINT64_MAX, 0, one_cells}}, laid);
        !e.empty())
        return {model::Status::Error, e};
    floor_extra_ = laid[0].extra;
    const uint64_t need = one_conv + floor_extra_;
    ctx_ = want;

    uint64_t experts_b = 0;
    if (g.moe()) {
        if (!open_tier(req, need, free_b, reads, err)) return fail(err);
        for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) experts_b += c.bytes;
    }

    char ex[160] = "";
    if (g.moe()) {
        std::snprintf(ex, sizeof ex, ", experts (NVFP4) %.2f GiB on card (%lld of %d per MoE layer), %.2f GiB in RAM",
                      (double) experts_b / (double) kGiB, (long long) (tier_->gpu_slots() / g.n_moe), g.n_expert,
                      (double) tier_->ram_bytes() / (double) kGiB);
    }
    basalt::log::info("basalt nemotronh", "weights: dense+head %.2f GiB (FP8+BF16)%s, embedding %.2f GiB in %s; "
                      "hybrid %dM/%dE/%d*/%d- (%d layers); context %lld x %llu sessions, %s KV",
                      (double) weight_bytes_ / (double) kGiB, ex, (double) V * (double) E * 2.0 / (double) kGiB,
                      embd_host_ ? "RAM" : "VRAM", g.n_mamba, g.n_moe, g.n_attn, g.n_mlp, g.n_layers,
                      (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_));
    return {};
}

model::Result NemotronHModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (tier_) {
        std::string err;
        if (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, err)))
            return {model::Status::Error, "nemotronh: " + err};
    }
    {
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_stream_, cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "nemotronh: cannot create a clear stream"};
    }
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        if (i > 0 && pool_room() < floor_shape_.plan.conv(ctx_) + kSessionGraphs + kSessionOwn + floor_extra_) {
            basalt::log::info("basalt nemotronh", "%d slots of %d: next would leave KV pool short of one full context",
                              i, req.sessions);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "nemotronh: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;

    const uint64_t budget = pool_room();
    const core::KvFloorPlan one{1, ctx_, [&](int64_t p) { return floor_shape_.plan.conv(p) + kSessionGraphs; }};
    if (std::string e = core::kv_pool_context_refusal("", one, budget); !e.empty()) return {model::Status::Error, e};
    kv_pool_.pool.set_budget(budget);
    if (kv_floor_ != 0) {
        core::KvFloorShape held = floor_shape_;
        held.after = 0;
        std::string e;
        if (!core::hold_kv_floor(kv_pool_, kv_floor_, held, budget, e, true) ||
            !core::check_kv_floors({{&kv_pool_, (uint64_t) held.plan.slots * kSessionGraphs}}, e))
            return {model::Status::Error, e};
    }
    basalt::log::info("basalt nemotronh", "KV pool: %.2f GiB for slot state (%.0f MiB each at least) and attention cells "
                      "(%.1f KiB/tok across %d attention layers)",
                      (double) budget / (double) kGiB, (double) least_ / (double) kMiB,
                      (double) position_bytes() / 1024.0, pack_.geo.n_attn);
    return {};
}

uint64_t NemotronHModel::position_bytes() const {
    uint64_t n = 0;
    for (const uint64_t c : pool_cell_sizes(pack_.geo, kv_)) n += (c + 15) & ~(uint64_t) 15;
    return n;
}

bool NemotronHModel::experts_off() const { return experts_ && experts_->off_card(); }

int NemotronHModel::rec_rows() const { return experts_off() ? kRows : kLoneRows; }

int NemotronHModel::window_rows() const {
    return nemotronh::window_rows(sessions(), !experts_off());
}

uint64_t NemotronHModel::pool_room() const {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    return free_b > pool_spare_ ? free_b - pool_spare_ : 0;
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (ask.cards.size() != 1) {
        p.reason = "nemotronh: the dry run covers one card";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
    if (!read.ok) {
        p.reason = "nemotronh: " + read.err;
        return;
    }
    const Pack& pack = read.pack;
    Geometry g = pack.geo;
    if (!req.draft) g.draft = {};
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const KvType kv = parse_kv(ask.kv);
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;

    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    if (g.draft.layers > 0 && !drafter_fits(pack, req, kv, want, c.free)) g.draft = {};
    if (const TensorRef* embd = pack.find("token_embd.weight")) p.host.pinned += embd->bytes;
    c.weights = card_weights(pack, g.draft.bytes);

    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kNemotronhReserve.mib, 0);
    c.reserve = (uint64_t) reserve.mib * kMiB;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const uint64_t shared = shared_bytes(g, (int) n_sess);
    const uint64_t conv = kSessionOwn + session_bytes(g, want, kv);
    uint64_t need = shared + c.reserve + conv;
    c.workspace = shared;
    c.kv_full = conv;
    for (const uint64_t cell : pool_cell_sizes(g, kv)) c.kv_per_token += (cell + 15) & ~(uint64_t) 15;

    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    const core::KvFloorShape shape =
        kv_floor_shape(g, pack.experts, kv, want, (int) n_sess, core::vmm::supported() ? core::vmm::granularity() : 0);
    if (want < 128 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 128 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "nemotronh: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB, " +
                std::to_string(free_b >> 20) + " MiB available; lower --max-context or use --kv int8";
    } else {
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)}}, laid);
        need += laid[0].extra;
        c.kv = laid[0].bytes;
        c.kv_full = std::max(c.kv_full, c.kv);
    }

    if (g.moe()) {
        uint64_t one_each = 0, slot = 0, blobs = 0;
        for (const ExpertLayer& el : pack.experts) {
            const uint64_t s = align256(el.blob_bytes);
            one_each += s;
            slot = std::max(slot, s);
            blobs += el.blob_bytes;
        }
        const uint64_t left = free_b > need ? free_b - need : 0;
        const uint64_t all = 2 * (uint64_t) g.n_expert * slot;
        int64_t h = 0;
        if (left >= (uint64_t) g.n_expert * one_each) h = g.n_expert;
        else if (left > all && one_each > 2 * slot) h = (int64_t) ((left - all) / (one_each - 2 * slot));
        h = std::min<int64_t>(h, g.n_expert);
        if (req.expert_cache > 0) h = std::min<int64_t>(h, req.expert_cache / g.n_moe);
        if (!p.why.empty()) h = 0;
        p.experts_total = (int64_t) g.n_expert * g.n_moe;
        p.experts_total_bytes = blobs * (uint64_t) g.n_expert;
        c.experts = c.experts_full = h * g.n_moe;
        c.expert_bytes = (uint64_t) h * one_each;
        c.workspace += 2 * (uint64_t) (g.n_expert - h) * slot;
        p.host.experts = p.experts_total - c.experts;
        p.host.expert_bytes = blobs * (uint64_t) (g.n_expert - h);
    }

    if (p.why.empty()) {
        const uint64_t placed = attach_bytes(g, (int) n_sess) + c.expert_bytes + (c.workspace - shared) + c.reserve;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, want, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            core::KvFloorShape held = shape;
            held.after = 0;
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{held, budget, budget, (uint64_t) held.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
}

}  // namespace basalt::models::nemotronh
