// src/models/nemotronh/session_internal.hpp - one conversation of Nemotron-H: pooled attention KV cells, Mamba-2
// recurrent SSM & convolution states with window settle/rollback, CUDA-graphed single-session decode windows, batched
// multi-session decode windows, and prompt chunking.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/gpu_wait.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/batch_window.hpp"
#include "basalt/models/nemotronh/kernels.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/nemotronh/drafter.hpp"
#include "models/nemotronh/experts.hpp"
#include "models/nemotronh/model.hpp"
#include "models/nemotronh/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

constexpr int kStage = 4;

struct Shared {
    int R = kRows;
    float *x = nullptr, *xn = nullptr, *mlp = nullptr;
    float *proj = nullptr;       // [R][max(mamba_in, qd, ffn_shared, ffn)]
    float *xbc = nullptr;        // [R][conv_dim]
    float *mamba_y = nullptr;    // [R][d_inner]
    float *dt = nullptr;         // [R][n_heads]
    float *k = nullptr, *v = nullptr;
    void* act = nullptr;         // wgemm BF16 activations
    wg::Workspace ws;            // empty (all dense weights are FP8)
    float *rlog = nullptr, *rw = nullptr;
    int32_t* ids = nullptr;
    void* xq = nullptr;          // q8_1 of routed experts' input
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* ex_rows = nullptr;    // [R * k][E]
    float* attn_scr = nullptr;
    float* blog = nullptr;       // batch logits [R][V]
    int32_t* io = nullptr;       // tokens [R], positions [R]
    MambaSeg* mseg = nullptr;    // device [kWindowSegsMax]
    MambaSeg* mseg_h = nullptr;  // pinned [kStage][kWindowSegsMax]
    model::BatchShared batch;
    PromptPath prompt;
    DraftScratch draft;                  // with a drafter (drafter.hpp)
    cudaEvent_t draft_done = nullptr;    // the last pass on `draft`
    std::vector<void*> bufs;

    ~Shared();
    bool init(const NemotronHModel& m, int rows, std::string& err);
};

class Session final : public model::BatchSession {
public:
    explicit Session(NemotronHModel& m) : m_(m), g_(m.geo()) {}
    ~Session() override;
    bool init(std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    int batch_rows() const override { return sh_->R; }
    bool batch_captured() const override { return false; }

    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    int prefill_window_rows() const override { return pooled_.empty() ? 0 : kChunk; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    int tail_checkpoint_grid(int64_t) const override { return kChunk; }

    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, int attempt, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool, int64_t&) override;
    std::string info_words() const override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;

    // The drafter's block (drafter.cpp), if the pack has one: a request that runs alone drafts, several do not.
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) override;

    // the block and the head over it read about a third of what a plain window reads
    bool drafter_rests() const override { return drafts(); }

    // A step without drafts decodes 1 row, while prompt lookup (--suffix-draft) and grammar extension verify up to kRows
    // (16) rows per slot in concurrent rounds and up to kLoneRows (64) rows when running alone (when all experts fit in
    // VRAM; off-card experts keep TierExperts within kRows).
    int max_window() const override { return m_.experts_off() ? 1 : kRows; }
    int widest_window() const override { return m_.rec_rows(); }
    int lone_window() const override { return widest_window(); }
    // the lookup's width without asking lone_window first: the lone one on a server of one slot, a slot's share beside others
    // (there a slot running alone gets the wide window from lone_window, once its cells are backed)
    int max_lookup_window() const override { return m_.sessions() == 1 ? widest_window() : max_window(); }
    // rows past max_window() use cells that are mapped already: a wide copy never ends a reply the pool has room for
    int window_limit(int64_t pos) const override {
        return max_lookup_window() > max_window() && !pooled_.empty() &&
                       pooled_.growth(std::min<int64_t>(pos + rec_rows_, m_.context())) != 0 ? max_window() : 0;
    }
    int max_verify_window() const override { return m_.rec_rows(); }
    int window_rows_fit(int rows) const override { return rows <= kRows ? rows : (rows & ~7); }
    bool window_cold() const override { return window_cold_; }
    double window_capture_ms() const override { return capture_ms_; }
    bool copy_drafts() const override { return true; }
    bool full_draft_windows(int slots) const override { return !m_.experts_off() && slots >= 2; }
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }

    // Checkpoints & KV pool
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    int cell_format() const;
    size_t cell_bytes() const;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;

protected:
    const char* batch_name() const override { return "nemotronh"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;

private:
    static model::Result stale() {
        return {model::Status::Error, "nemotronh: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    void* alloc(size_t bytes, bool& ok);
    static int64_t full_keys_of(int64_t last);
    bool settle(int64_t pos, std::string& err);
    int64_t stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, int& slot_out);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool check(std::string& err);
    KvSegs kv_segs(int attn_idx) const;
    void attn_rows(const AttnDecode& a, int64_t qd, int rows);
    void product(const Mat& m, float* y, int64_t ld_y, int rows, wg::Epilogue epi = wg::Epilogue::Store);
    void body(int rows, int head, int64_t full_keys, float* logits);
    // drafter.cpp
    bool drafts() const;                                // the drafter runs (every expert on the card)
    void tap_rows_of(int l, int rows);                  // layer l's rows kept, if the drafter reads that layer
    void tap_begin(int64_t pos, int n);                 // before a window of n rows at pos
    void draft_flush(int64_t upto);
    void draft_prompt(int64_t pos, int n);
    void draft_body(int n, int64_t pos, int64_t min_pos, bool dev);
    bool draft_launch(int n, int64_t pos, int64_t min_pos, std::string& err);
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st);

    NemotronHModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    std::vector<SegKv> caches_;          // [n_attn]
    core::PooledKv pooled_;
    std::shared_ptr<Shared> sh_;

    // Mamba-2 state inside pooled_ fixed region:
    float *ssm_ = nullptr, *ssm_win_ = nullptr;
    float *conv_state_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_dt_ = nullptr;
    size_t ssm_bytes_ = 0, conv_bytes_ = 0;

    // The lone windows' graphs by shape (keys' bound, head rows, rows): the most recently used kept, covering all
    // widths at one bound (1..16 + multiples of 8 up to 64 = 22 shapes) without LRU thrashing.
    static constexpr size_t kGraphs = 24;
    model::GraphLru<core::CapturedGraph, uint64_t> graphs_{kGraphs};
    std::set<uint64_t> direct_;              // the shapes whose first window has run
    std::set<uint64_t> nocapture_;           // the shapes whose graph found no device memory: they run direct
    bool window_cold_ = false;               // the last window ran direct (window_cold)
    double capture_ms_ = 0.0;                // host ms the last decode_window spent capturing (window_capture_ms)
    const model::BatchView* view_ = nullptr;
    int batch_max_seg_rows_ = 0;
    int rec_rows_ = kRows;

    float* logits_ = nullptr;
    float* lp_ = nullptr;
    int64_t win_pos_ = 0;
    int win_rows_ = 0;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
    // --gpu-wait lazy: what the waits foretell, a decode window's by its rows and a prompt chunk's by its 128-row class (a
    // short part behind a long one must not sleep the long one's time)
    std::array<core::LazyWait, kLoneRows + 1> lazy_win_{};
    std::array<core::LazyWait, kChunk / 128 + 1> lazy_prompt_{};
    std::unique_ptr<DraftState> ds_;     // with a drafter
};

}  // namespace basalt::models::nemotronh
