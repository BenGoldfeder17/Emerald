// include/basalt/models/qwen4exp/decode/dflash2.hpp - the DFlash 2 block drafter on the GPU (the pack's `dflash2` section,
// meta.dflash2; tools/convert/dflash2_attach.py).
//
// Its context is the target: for a few target layers (the taps), the next layer's block input (the hyper-connection
// read's mixed rows, before attention), per position, projected (fc over the taps side by side), normed (hidden_norm)
// and, per drafter layer, keyed (k_proj, k_norm, RoPE) and valued (v_proj) into that layer's ring of `window`
// positions.  A draft is one block of `block` rows at the positions pos .. pos + block - 1: the target's embedding of
// the anchor (the token at pos), then of the mask token.  Each sliding-window layer wraps its attention and its SwiGLU
// MLP in a two-tap grouped dynamic convolution along the block's rows (prepare on the normed input, finish on the
// sublayer's output); the attention reads the context and the block's own keys, causal over the block when the drafter
// is.  Rows 1 .. block - 1, normed (norm), are scored by the target's head: their top candidates (a Q8_0 head screens its
// rows through a 2-bit copy and scores the near-best ones exactly, q80_screen_topk; the selector's softmax over a row's
// candidates does not change with the row's log-sum-exp, so their raw logits stand for their log probabilities), and the
// selector's rank-`rank` bilinear walk (candidate_path) picks one path through them, each draft with its chance.
//
// Linear projections (fc, q/k/v/o, gate/up/down) convert to NVFP4 planes at load when shapes fit (128x64), shrinking VRAM
// and DRAM traffic; the selector codebooks live in mapped host RAM; solo draft stages capture into CUDA graphs and wait
// via --gpu-wait lazy; multi-slot rounds batch all active slots in one pass over the layers.
#pragma once

#include "basalt/core/lazy_wait.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class NativeHead;

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;   ///< zero-based ids of the target layers it taps (each through the next layer's block input), in the fc's order
    /// meta.dflash2 of a pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const ModelGeometry& g, Dflash2Config& out, std::string& err);
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The bytes `load` and `bind` place on the device for `sessions` ring sets (weights, rings, scratch, the head's 2-bit
    /// copy for a Q8_0 head of `head_bytes`).
    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               uint64_t head_bytes);
    /// Reads the section's weights to the current device and allocates `sessions` ring sets.
    bool load(const FileRange& section, const Json& meta, const ModelGeometry& g, int sessions, std::string& err);
    /// The target's head (Q8_0 rows the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    bool on() const { return !L_.empty(); }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [kTapRows][targets][n_embd] fp32 on the device, one set a lane: lane 0 the windows' (the serving thread's
    /// drafts), lane 1 the prompt reads' (a read may run beside other slots' windows).  Row r's tap of target slot k is at
    /// taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    float* taps(int lane) const { return lane_[lane].taps; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i].  One pass of the projections over the window's rows (each row's result is its own, so the
    /// same as `commit` slot by slot), then each slot's rows into its rings.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err);
    /// A block from `anchor` at `pos` for session `sess`: its drafts land in pinned memory, read by `take` once `s` has run.
    /// `want_drafts` > 0 caps the draft rows scored by the head/selector to [1, block - 1].
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err, int want_drafts = 0);
    /// The last draft's tokens and chances (at most max_n); syncs `s` via --gpu-wait.
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n);

    /// Batched drafting for `count` active sessions in one pass over the drafter layers and one sync.
    bool draft_batch(const int* sess, const int32_t* anchors, const int64_t* pos, const int* want, int count,
                     cudaStream_t s, std::string& err);
    /// Reads slot `slot_idx`'s drafts from the last `draft_batch` (syncs `s` once on the first call).
    int take_batch(int slot_idx, cudaStream_t s, int32_t* ids, float* conf, int max_n);

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    struct Mat {
        const void* w = nullptr;
        const float* scale = nullptr;
        kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; };

    void gemm_mat(const Mat* m, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
                  const kernels::wgemm::Workspace& ws, cudaStream_t s) const;
    void swiglu_mlp(const Layer& D, const void* act_in, float* y_out, int T, const kernels::wgemm::Workspace& ws,
                    void* act_h, float* g, float* u, float* h, cudaStream_t s) const;
    void run_stage_pre(cudaStream_t s) const;
    void run_stage_mid(int l, cudaStream_t s) const;
    void run_stage_head(int D1, cudaStream_t s) const;
    bool ensure_batch(std::string& err);
    void* dev(size_t bytes, bool& ok);

    static constexpr int kBatchSlots = 8;

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    uint64_t dev_bytes_ = 0;
    std::vector<void*> allocs_;
    std::vector<void*> host_allocs_;
    Mat fc_, sel_h_;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    const NativeHead* head_ = nullptr;
    // scratch: a lane's taps and commit buffers, lane 0's also the draft's
    struct Lane {
        float* taps = nullptr;
        void* act = nullptr;   // bf16 rows for the window gemm, up to kTapRows x (targets * n_embd)
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;   // pinned, a ring of kStages * kTapRows rows: the commits between two syncs fit in it
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    Lane lane_[2];
    cudaStream_t own_ = nullptr;   // lane 1's stream
    void *act_ = nullptr, *act_h_ = nullptr;
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *bh_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *ao_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
    float* selh_ = nullptr;
    void* hq_ = nullptr;
    const void* screen_ = nullptr;   // the head's 2-bit copy (shared with NativeHead::vproxy when present, else owned in allocs_)
    void* screen_scr_ = nullptr;
    int32_t *tok_ = nullptr, *pos3_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;

    // Solo CUDA graphs (shared across all sessions: session rings only enter attn_qk_prepare / gqa_window_attn_segs).
    bool graphs_ = true;
    cudaGraphExec_t g_pre_ = nullptr;
    std::vector<cudaGraphExec_t> g_mid_;
    std::vector<cudaGraphExec_t> g_head_;
    int last_d1_ = 0;
    LazyWait lazy_wait_;

    // Multi-slot batched draft scratch (allocated lazily on first count > 1 batch).
    struct BatchScratch {
        bool ready = false;
        void *act = nullptr, *act_h = nullptr, *hq = nullptr;
        float *x = nullptr, *xn = nullptr, *bh = nullptr, *dyn = nullptr;
        float *q = nullptr, *kb = nullptr, *vb = nullptr, *qo = nullptr, *ao = nullptr, *tmp = nullptr;
        float *g = nullptr, *u = nullptr, *h = nullptr, *att_scr = nullptr;
        float *selh = nullptr, *lp = nullptr, *logits = nullptr, *lp_scr = nullptr;
        int32_t *tok = nullptr, *pos3 = nullptr, *ids = nullptr;
        float* conf = nullptr;
        int32_t *h_tok = nullptr, *h_pos3 = nullptr, *h_ids = nullptr;
        float* h_conf = nullptr;
        int n = 0;
        bool synced = true;
        int d1[kBatchSlots] = {};
    } batch_;
};

}  // namespace basalt::core
