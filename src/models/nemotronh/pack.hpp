// src/models/nemotronh/pack.hpp - Nemotron-H .basalt pack geometry, tensor table, and experts layout.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/core/pack_before.hpp"
#include "basalt/models/nemotronh/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

enum class LayerKind : uint8_t { Mamba = 0, Moe = 1, Attn = 2, Mlp = 3 };

/// The pack's DFlash 2 drafter (meta.dflash2, drafter.hpp); layers 0: none.
struct DraftGeometry {
    int layers = 0, block = 0, mask_id = 0, window = 0;
    int n_head = 0, n_kv = 0, hd = 0, n_ff = 0;
    int conv_group = 0, rank = 0, top_k = 0;
    float theta = 0.0f, eps = 0.0f;
    bool causal = false;
    std::vector<int> taps;                 ///< the model's layers whose residual outputs it reads
    uint64_t bytes = 0;                    ///< its section
};

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0;
    int n_ff = 0;                          ///< dense MLP width (when pattern contains '-')
    int n_ff_shared = 0;                   ///< MoE shared expert intermediate width (3712)
    int n_expert = 0, n_used = 0, n_ff_exp = 0;
    float rms_eps = 1e-5f;
    float routed_scale = 2.5f;
    bool use_conv_bias = true;
    int64_t context_length = 0;

    MambaShape mamba;
    AttnShape attn;

    std::string pattern;
    std::vector<LayerKind> kinds;          ///< [n_layers]
    std::vector<int> kind_idx;             ///< [n_layers]: ordinal within its kind (Mamba / Attn / Moe / Mlp)
    int n_mamba = 0, n_moe = 0, n_attn = 0, n_mlp = 0;

    DraftGeometry draft;

    bool moe() const { return n_moe > 0 && n_expert > 0; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;           ///< GGUF order, innermost first
    uint64_t offset = 0;                   ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int layer = -1;                        ///< global layer index in [0, n_layers)
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< [n_moe], ordered by MoE layer ordinal
    core::FileRange experts_range;
    std::string no_drafter;                ///< why the drafter in the file is not run (empty: it is, or there is none)

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// meta.dflash2's shape into g.draft (left empty when the pack has no drafter); false with `err` for one the engine does not run.
bool read_draft_geometry(const core::Json& meta, const core::ModelFile::Section* sec, Geometry& g, std::string& err);

/// The pack before its drafter joined it (meta.dflash2.base): what names its saved conversations, which know nothing of a drafter.
core::PackBefore pack_before(const core::ModelFile& file);

/// Opens a Nemotron-H `.basalt` pack and populates `p`.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::nemotronh
