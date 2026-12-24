// src/models/nemotronh/drafter.hpp - Nemotron-H's DFlash 2 drafter (the pack's `dflash2` section: tools/convert/
// dflash2_attach.py, a DFlash2DraftModel trained for the model) on the card beside the model.
//
// Its context: the residual after each of the model's tapped layers, per row. Every window and prompt chunk keeps its rows
// (bf16, the tapped layers' side by side) by position: a window in the session's store of kTapSlots rows, a chunk in the prompt
// path's. Nothing else is done for a window that no draft follows. The rows before a block are then committed in one pass:
// projected (fc), normed (hidden_norm) and, per drafter layer, keyed (k, k_norm, RoPE) and valued (v) into the session's ring
// at their positions. A rejected draft's row is one a later window writes again before it is committed.
// A draft: one block of `block` rows at positions pos .. pos + block - 1, the anchor (the token at pos) then the mask token,
// each the model's embedding row; the drafter's layers (spec/dflash2_block.hpp: the shared passes, the products here on the
// window gemm); rows 1 .. block - 1 normed and scored by the model's head; the selector's walk through each row's best
// candidates picks the drafts, each with its chance. The model checks every draft: drafts change only the speed.
// One conversation drafts at a time: a round of several takes no drafts, its rows still kept and committed later.
#pragma once

#include "basalt/core/gpu_wait.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_window.hpp"
#include "basalt/models/nemotronh/kernels.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/nemotronh/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

namespace basalt::models::nemotronh {

/// The columns an NVFP4 matrix of `k` is stored with: the window gemm takes them in chunks of 256, so zero columns follow its own.
constexpr int64_t padded_k(int64_t k) { return (k + 255) / 256 * 256; }

/// A drafter projection as the pack stores it: NVFP4 planes with the matrix's scale (K padded), or BF16 rows.
struct DraftMat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
    kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
};

struct DraftLayer {
    DraftMat q, k, v, o, gate, up, down, conv_a, conv_f;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *base_a = nullptr, *base_f = nullptr;     ///< the convolutions' base kernels [2][2][E]
};

struct DraftWeights {
    DraftMat fc;                                          ///< [E][taps E]
    DraftMat sel_h;                                       ///< [rank][E]
    DraftMat head;                                        ///< [vocab][E] the model's head in NVFP4 for the candidates (w null: the model's own)
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t *pred = nullptr, *succ = nullptr;      ///< BF16 [vocab][rank]
    std::vector<DraftLayer> layers;
};

constexpr int kTapSlots = 128;     ///< rows a session keeps before they are committed (at least a lone window's twice)
constexpr int kCommitRows = 256;   ///< rows of a prompt chunk's commit at a time
constexpr int kGraphCommit = 16;   ///< the rows a captured pass commits before its block at most (more: committed first)

/// A ring's cells: twice the window, so a conversation taken back to its last turn still finds most of its context.
inline int64_t draft_ring_cells(const DraftGeometry& d) { return 2 * (int64_t) d.window; }
inline uint64_t draft_ring_stride(const DraftGeometry& d) {
    return ((uint64_t) draft_ring_cells(d) * (uint64_t) d.n_kv * (uint64_t) d.hd * 2 + 255) & ~(uint64_t) 255;
}
/// The values of a kept row: the tapped layers' side by side, zeros to the columns fc is stored with.
inline int64_t draft_tap_width(const Geometry& g) { return padded_k((int64_t) g.draft.taps.size() * g.n_embd); }
/// One session's rings and kept rows (0 without a drafter).
inline uint64_t draft_session_bytes(const Geometry& g) {
    if (g.draft.layers == 0) return 0;
    return 2 * (uint64_t) g.draft.layers * draft_ring_stride(g.draft) + (uint64_t) kTapSlots * (uint64_t) draft_tap_width(g) * 2 + 256;
}

/// The drafter's scratch, one for every session (Shared::draft_done orders its passes).
struct DraftScratch {
    // a commit's rows
    uint16_t* taps = nullptr;             ///< [kTapSlots][draft_tap_width] a session's kept rows in order
    float *ctx = nullptr, *ctxn = nullptr;   ///< [kCommitRows][E], projected and then normed
    void* cact = nullptr;                 ///< bf16 [kCommitRows][padded E]
    float *dk = nullptr, *dv = nullptr;   ///< [kCommitRows][n_kv hd]
    // a block's rows, B each
    int32_t* tok = nullptr;               ///< [B] the anchor, then mask tokens
    int32_t* pos = nullptr;               ///< [kCommitRows + B][3] a commit's positions, then its block's
    float *x = nullptr, *xn = nullptr, *dyn = nullptr, *bq = nullptr, *bk = nullptr, *bv = nullptr;
    float *bqo = nullptr, *battn = nullptr, *tmp = nullptr;
    void *act = nullptr, *act_h = nullptr;   ///< bf16 [B][max(padded E, qd)] and [B][ff]
    float *logits = nullptr, *sel = nullptr, *lp = nullptr, *lp_scratch = nullptr, *pairs = nullptr;
    int32_t* ids = nullptr;               ///< [B] the drafts
    float* conf = nullptr;                ///< [B] their chances
    int64_t att_cells = 0;
    kernels::wgemm::Workspace ws;         ///< the split-K sums of the widest call, for a commit's row groups
};

/// A session's drafter: its rings, the rows kept for them, and its last block's drafts.
struct DraftState {
    std::vector<uint16_t*> dk, dv;   ///< [layer] fp16 [cells][n_kv][hd], position p in cell p % cells
    int64_t cells = 0;
    uint16_t* taps = nullptr;        ///< bf16 [kTapSlots][draft_tap_width], position p in row p % kTapSlots
    int64_t from = 0;                ///< the lowest position the rings hold of this conversation
    int64_t done = 0;                ///< the position after the last committed row
    int64_t end = 0;                 ///< the position after the last kept row
    int64_t high = 0;                ///< the position after the highest cell written
    bool other_cells = false;        ///< the conversation's cells came from outside since (restore_cells): the rings are another's
    int32_t* in_h = nullptr;         ///< pinned: a pass's tokens [B], then positions [kGraphCommit + B][3]
    int32_t* ids_h = nullptr;        ///< pinned [B]
    float* conf_h = nullptr;
    int pending = 0;                 ///< drafts the last draft_begin started
    core::LazyWait lazy{};
    // the passes' graphs by (rows committed first, the lowest position where the window still reaches below it)
    using Key = std::pair<int, int64_t>;
    static constexpr size_t kGraphs = 24;
    model::GraphLru<core::CapturedGraph, Key> graphs{kGraphs};
    std::set<Key> direct, nocapture;

    void clear_graphs() {
        graphs.clear();
        direct.clear();
        nocapture.clear();
    }
    void reset(int64_t pos) {
        from = done = end = high = pos;
        pending = 0;
        other_cells = false;
    }
    /// The conversation stands at `pos` again (a checkpoint of it): the rows the rings still hold below it stay.
    void rewind(int64_t pos) {
        from = std::max(from, high - cells);
        if (other_cells || pos <= from || pos > end) return reset(pos);
        done = std::min(done, pos);
        end = pos;
        pending = 0;
    }
};

inline spec::dflash2::Shape draft_shape(const Geometry& g) {
    const DraftGeometry& d = g.draft;
    spec::dflash2::Shape sh;
    sh.H = g.n_embd;
    sh.n_head = d.n_head;
    sh.n_kv = d.n_kv;
    sh.head_dim = d.hd;
    sh.conv_group = d.conv_group;
    sh.ld_dyn = 4 * (int64_t) g.n_embd / d.conv_group;
    sh.window = d.window;
    sh.eps = d.eps;
    sh.causal = d.causal;
    sh.rope = spec::dflash2::block_rope(d.hd, d.theta);
    return sh;
}

/// One product of up to three matrices of a format against the same rows.
inline kernels::wgemm::Call draft_call(std::initializer_list<const DraftMat*> ms, std::initializer_list<float*> ys) {
    kernels::wgemm::Call c;
    c.n = 0;
    auto y = ys.begin();
    for (const DraftMat* m : ms) {
        c.fmt = m->fmt;
        c.K = m->K;
        c.m[c.n++] = {m->w, m->rows, m->scale, *y++, m->rows};
    }
    return c;
}

/// The drafter's products on the window gemm (spec/dflash2_block.hpp's Ops).
struct DraftOps {
    const DraftWeights& w;
    const Geometry& g;
    void* abuf;                 // the products' bf16 rows
    float* xn;                  // the normed fp32 rows (the convolutions read them)
    const kernels::wgemm::Workspace& ws;
    cudaStream_t s;
    void* hbuf = nullptr;       // a block's pass: the SwiGLU's bf16 rows for the down product

    spec::dflash2::LayerVecs layer(int l) const {
        const DraftLayer& L = w.layers[(size_t) l];
        return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
    }
    int ff() const { return g.draft.n_ff; }
    const void* norm(spec::dflash2::Kind, int, const float* x, const float* nw, int R) {
        kernels::wgemm::norm_pack(x, nw, g.draft.eps, g.n_embd, R, abuf, xn, s);
        return abuf;
    }
    // (only the down product asks for act(): the SwiGLU wrote its rows)
    const void* act(spec::dflash2::Kind, int, const float*, int, int) { return hbuf; }
    void* attn_act() { return abuf; }
    const void* conv_act(spec::dflash2::Kind, int, const float* x, const float* dyn, const float* base, int R, const kernels::WindowSegs*) {
        dyn_conv2_padded(x, dyn, 4 * (int64_t) g.n_embd / g.draft.conv_group, base, abuf, R, g.n_embd, (int) padded_k(g.n_embd),
                         g.draft.conv_group, s);
        return abuf;
    }
    void run(const kernels::wgemm::Call& c, const void* a, int R) { kernels::wgemm::gemm(c, a, R, ws, s); }
    void prod(spec::dflash2::Kind k, int l, const void* a, float* y, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        using spec::dflash2::Kind;
        run(draft_call({k == Kind::ConvA ? &L.conv_a : k == Kind::ConvF ? &L.conv_f : k == Kind::O ? &L.o : &L.down}, {y}), a, R);
    }
    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        run(draft_call({&L.q, &L.k, &L.v}, {q, k, v}), a, R);
    }
    void swiglu(int l, const float*, const void* a, float*, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        kernels::wgemm::Call c = draft_call({&L.gate, &L.up}, {nullptr, nullptr});
        c.act_out = hbuf;
        c.epi = kernels::wgemm::Epilogue::SwiGLU;
        run(c, a, R);
    }
    void kv(int l, const void* a, float* k, float* v, int n) {
        const DraftLayer& L = w.layers[(size_t) l];
        run(draft_call({&L.k, &L.v}, {k, v}), a, n);
    }
};

/// The most scratch any one of the drafter's products needs, for a call's `groups` groups of rows.
void draft_workspace(const Geometry& g, size_t& partial_floats, size_t& tickets);

/// The scratch through `a` (bytes -> pointer; a counting `a` sizes it).
template <class A>
void lay_draft(DraftScratch& s, const Geometry& g, A&& a) {
    const DraftGeometry& d = g.draft;
    const int64_t E = g.n_embd, B = d.block, C = kCommitRows, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd;
    const int64_t V = g.n_vocab;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    auto i = [&](int64_t n) { return (int32_t*) a((size_t) n * 4); };
    s.taps = (uint16_t*) a((size_t) kTapSlots * (size_t) draft_tap_width(g) * 2);
    s.ctx = f(C * E), s.ctxn = f(C * E), s.cact = a((size_t) (C * padded_k(E)) * 2), s.dk = f(C * kd), s.dv = f(C * kd);
    s.tok = i(B), s.pos = i((C + B) * 3);
    s.x = f(B * E), s.xn = f(B * E), s.dyn = f(B * 4 * E / d.conv_group), s.tmp = f(B * E);
    s.bq = f(B * qd), s.bqo = f(B * qd), s.bk = f(B * kd), s.bv = f(B * kd);
    s.att_cells = d.window + B;
    s.battn = f((int64_t) kernels::gqa_decode_scratch_floats(s.att_cells, (int) B, d.n_head, d.hd));
    s.act = a((size_t) (B * std::max<int64_t>(padded_k(E), qd)) * 2), s.act_h = a((size_t) (B * d.n_ff) * 2);
    s.logits = f((B - 1) * V), s.sel = f(B * d.rank), s.lp = f(B * kernels::kLogprobStride);
    s.lp_scratch = f((int64_t) kernels::row_logprobs_scratch_floats((int) B, (int) V));
    s.pairs = f((int64_t) kernels::candidate_path_pair_floats((int) B, d.top_k));
    s.ids = i(B), s.conf = f(B);
    draft_workspace(g, s.ws.partial_floats, s.ws.tickets_n);
    s.ws.partial = f((int64_t) std::max<size_t>(s.ws.partial_floats, 1));
    s.ws.tickets = i((int64_t) std::max<size_t>(s.ws.tickets_n, 1));
}

/// `n` context rows (bf16 [n][taps E], positions pos .. pos + n - 1 as [n][3] in `pos3`) into the session's rings on stream s;
/// `pos_dev`: a captured pass's first position on the device.
void draft_commit(const DraftWeights& w, const Geometry& g, DraftScratch& d, DraftState& ds, const uint16_t* taps, int n, int64_t pos,
                  const int32_t* pos3, const int32_t* pos_dev, cudaStream_t s);

}  // namespace basalt::models::nemotronh
