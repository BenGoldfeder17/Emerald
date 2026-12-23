// src/models/mistral5/session_internal.hpp - one conversation of Mistral 5: its caches (each sparse attention layer's rows
// by position, the MTP block's), the DeltaProduct layers' states, and the forward of a decode window replayed from a CUDA
// graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per column, the
// experts compute per (row, slot) entry, the recurrence runs the rows in order with the arithmetic of one row at a time,
// the attention splits a row's keys by its own key count and the glue runs a block per row. A window does not write the
// DeltaProduct states: it reads the kept state and leaves its own after its last row beside it, with its rows' inputs;
// the next call, whose position says how many rows were kept, moves the kept state on by those rows (settle).
#pragma once

#include "basalt/core/gpu_wait.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt_plan.hpp"

#include <cuda_runtime.h>

#include <array>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions
/// The canonical prompt grid with other slots running (prefill_window_rows): a read's chunks end at multiples of it, the
/// prompt path's widest chunk (PromptPath::kMaxChunk), so a prompt's chunks are the same alone and beside other slots
/// (experts on the SSD excepted: Session::prefill_alone_rows).
constexpr int kGridRows = 16384;

/// The forward's scratch for `R` rows (a decode window's, or a prompt slice's).
struct Work {
    int R = 0;
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *proj = nullptr;                                      // [R][max(gdp_in, attn_qkv) rows]
    float *conv = nullptr, *ab = nullptr;                       // a prompt slice's convolution and decay rows
    float *go = nullptr, *gn = nullptr;                         // [R][gdp out]
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *att = nullptr, *ffh = nullptr;
    void* xq = nullptr;                                         // q8_1 rows of the widest product input
    float *rlog = nullptr, *rw = nullptr, *lat = nullptr, *latn = nullptr, *ex_rows = nullptr;
    int32_t* ids = nullptr;
    void* exq = nullptr;
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* scores = nullptr;                                    // score_cap floats: a pass's rows of scores
    int64_t score_cap = 0;
    int pass = 0;                                               // rows an attention pass takes at most
    int32_t* sel = nullptr;                                     // [pass][top_k]
    void* attn_scr = nullptr;
    void* top_scr = nullptr;
    int32_t* io = nullptr;                                      // tokens [R], positions [R]
};

/// The forward's scratch of `R` rows for `context` positions: taken into `bufs`, or (bufs null) only counted into `bytes`.
bool work_layout(Work& w, const Geometry& g, int R, int64_t context, std::vector<void*>* bufs, uint64_t* bytes);

/// The MTP block's chain: its scratch (one row), its inputs and its graphs by draft count.
struct Drafts {
    Work w;
    float* hin = nullptr;       // [E] the hidden state the first step reads
    float* cat = nullptr;       // [2E]
    float* x = nullptr;         // [E] the block's input after the projection
    float* res = nullptr;       // [E]
    float* logits = nullptr;    // [V]
    float *lp = nullptr, *lp_scr = nullptr;
    void* screen = nullptr;     // the head screen's scratch
    int32_t* io = nullptr;      // [0] the first step's position, [1] its token, [2..] each draft
    int32_t* io_h = nullptr;    // pinned
    float* lp_h = nullptr;      // pinned
    std::map<uint64_t, core::CapturedGraph> graphs;
    std::set<uint64_t> direct;
    int pending = 0;
};

/// What every session's work shares (they run on one stream, one call at a time): a session window's scratch (kRows rows),
/// the drafter's chain scratch, the log probabilities' scratch; and the batch window's: the forward's rows, the head's logits
/// of every row, the pinned staging of the rows' tokens and positions, the graphs by composition.
struct BatchScratch {
    Work solo;
    Drafts draft;                 // its scratch only: each session keeps its io, its picks' log probabilities and its graphs
    float* lp = nullptr;          // row_logprobs' scratch of kRows rows
    Work w;
    float* logits = nullptr;      // [rows][V]
    int32_t* io_h = nullptr;      // pinned [kStage][2][rows]
    /// The slots' drafts in one chain (draft_batch), a row a slot, on w and the logits: each step's positions, tokens and
    /// picks [2 kMaxDrafts + 1][slots] (and their pinned staging), the first step's states, the block's rows, the picks' log
    /// probabilities [kMaxDrafts][slots][kLogprobStride].
    struct {
        int32_t *io = nullptr, *io_h = nullptr;
        float *hin = nullptr, *cat = nullptr, *x = nullptr, *res = nullptr, *lp = nullptr, *lp_scr = nullptr;
    } dr;
    cudaEvent_t stage_ev[kStage] = {};
    const uint8_t** row_kv = nullptr;     // device [sparse attention layers + the MTP block][kBatchCap]: each row's cache
    const uint8_t** row_kv_h = nullptr;   // pinned [kStage][...]: its staging
    GdpSeg* gseg = nullptr;               // device [kWindowSegsMax]: the segments' DeltaProduct buffers
    GdpSeg* gseg_h = nullptr;             // pinned [kStage][kWindowSegsMax]
    uint64_t* draw_ids = nullptr;         // device [2][kBatchCap]: each slot's draw seed, then its draw index (batch_draw_all)
    int32_t* picks = nullptr;             // device [kBatchCap]: the picks of that call
    int32_t* picks_h = nullptr;           // pinned [kBatchCap]
    kernels::SamplerParams rows_p[kBatchCap];   // the slots' settings batch_draw_together found for this window
    uint64_t stage_n = 0;
    std::vector<void*> bufs;
    model::BatchShared shared;
    ~BatchScratch();
};
/// The shared scratch, the batch window's of `rows` rows for `context` positions (rows 0: none).
bool batch_init(BatchScratch& b, const Geometry& g, int rows, int64_t context, int slots, bool mtp, std::string& err);

class Session final : public model::BatchSession {
public:
    explicit Session(Mistral5Model& m) : m_(m), g_(m.geo()) {}
    ~Session() override;
    bool init(std::string& err);

    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    std::string info_words() const override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    int max_window() const override { return m_.drafts() > 0 ? m_.drafts() + 1 : 1; }
    int max_verify_window() const override { return kRows; }
    int widest_window() const override { return m_.drafts() > 0 ? kRows : 1; }
    int lone_window() const override { return widest_window(); }
    int round_rows(int slots) const override {
        return slots == 1 ? std::max(batch_rows(), widest_window()) : batch_rows();
    }
    bool copy_drafts() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }
    // the rounds shaped by what they measured: a draft row runs where the round's cost model says it pays (the drafter's
    // history follows every kept row, drafted or not)
    bool measured_rounds() const override { return true; }
    // a batch window runs its launches directly: its composition (each slot's rows and keys' bound) rarely repeats, and a
    // graph's capture and instantiation cost more than the launches it saves
    bool batch_captured() const override { return false; }

    // session_state.cpp: the cells from the model's KV pool, the conversation's state for checkpoints and swaps
    model::Result kv_back(int64_t positions) override;
    /// Inside another session's read, which nothing can be lent beside (ensure): what the cells lack. 0 at any other time.
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t tokens) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override { return (size_t) positions * (size_t) cs_; }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    /// A request in another slot goes on from a checkpoint of this one (a document or a system prompt they share), also while
    /// this one decodes: the cells below a checkpoint never change.
    bool copies_cells() const override { return m_.slots() > 1; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    int batch_rows() const override { return m_.batch_rows(); }

    // session_mtp.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    /// The slots' drafts in one chain, a row a slot (the window kernels: each row's picks are its own chain's).
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    /// With other slots: a read's chunks on the grid, each read on the serving thread between their rounds, or with their rounds
    /// inside it (let_others); never beside them on a thread of its own: they share the stream and the expert tier.
    int prefill_window_rows() const override { return m_.slots() > 1 ? kGridRows : 0; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    /// With experts on the SSD the cut decides how often a read sweeps them: it goes in parts of a sweep, as many rows as one pass
    /// takes with the room the card has (sweep_rows), and a shorter request may take its turn between two. The parts and their chunks then start where the read does, not on the grid, and round
    /// otherwise; a rest that windows read (chunk_from) goes with the part before it, whose open prompt path keeps the tail
    /// checkpoints in it.
    int prefill_alone_rows() const override { return m_.slots() > 1 && spilled() ? sweep_rows() : prefill_window_rows(); }
    int prefill_rest_rows() const override { return spilled() ? chunk_from() : 0; }
    /// A read in chunks passes over the experts off the card once whatever its rows, and once more for every stop: pictures go with the
    /// text around them, and the states at the checkpoints inside are kept on the way.
    bool prefill_mixed_images() const override { return true; }
    int prefill_mixed_part_rows() const override { return spilled() ? sweep_rows() : kGridRows; }
    int64_t prefill_keep_rows() const override { return chunk_from() + 1; }
    /// Beside running slots the parts are the same where their windows can run inside a pass. Where they cannot, they wait for a read
    /// of up to a sweep.
    int prefill_between_rows() const override { return spilled() && steps_aside() ? sweep_rows() : 0; }
    int64_t prefill_between_min_rows() const override { return spilled() && !steps_aside() ? kSweepRows + 1 : 0; }
    int64_t prefill_first_turn_rows() const override { return spilled() ? chunk_from() + 1 : 0; }   // before any sweep
    /// Tail checkpoints (prompt_plan.hpp): a stop would cost one more sweep of the experts off the card, so a read runs through
    /// (tail_checkpoint_grid stays 0) and keeps the state at two points on its way.
    std::vector<int64_t> tail_kept() const override;
    model::Result tail_state(int64_t pos, core::RunningState& st) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    uint64_t image_weights_held() const override { return m_.encoder().held_bytes(); }
    void image_weights_release() override { m_.encoder().release(); }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                     const model::PrefillCallbacks&) override;

protected:
    // session_batch.cpp: the batch driver's hooks (model/batch_driver.hpp)
    const char* batch_name() const override { return "mistral5"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_draw_together(const model::BatchView& v) override;
    bool batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) override;
    bool batch_draw_rows(const model::BatchView& v);
    bool batch_end(std::optional<cudaError_t> synced) override;

private:
    friend class PromptPath;
    /// A batch window's segment: its session's rows [row0, row0 + rows) at pos, its keys' bound.
    /// sdsa's `state` for each segment's MTP cache (a batch of drafts); -1: the caller's cache `c` for every row.
    static constexpr int kMtpState = -2;
    struct Seg {
        Session* s;
        int row0, rows;
        int64_t pos, keys;
    };
    const SdsaCache& seg_cache(const Seg& sg, int state) const;
    void stage_row_kv(int slot, bool mtp);
    /// Whether `rows` rows run the prompt path's products: a prompt chunk's, never a window's (a batch window's rows run
    /// the window kernels at any count, each row bitwise what it is alone).
    bool prompt_rows(int rows) const { return rows > kRows && segs_.empty(); }
    static model::Result stale() {
        return {model::Status::Error, "mistral5: a failed read left the conversation's state unknown: start it over"};
    }
    // session.cpp
    void* alloc(size_t bytes, bool& ok);
    bool settle(int64_t pos, std::string& err);
    /// The cells of `positions` positions backed (and the state with the first): false with `err`, `refused` when the
    /// pool or the card is short (nothing changed).
    bool ensure(int64_t positions, bool& refused, std::string& err);
    model::Result ensured(int64_t positions);
    /// The device bytes a window leaves free inside another session's read (half the reserve).
    uint64_t aside_floor() const;
    bool take_back(std::string& err);
    int64_t keys_of(int64_t last) const;
    // session_forward.cpp
    void stage(Work& w, const int32_t* tokens, int rows, int64_t pos0);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err);
    bool check(std::string& err);
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize = true);
    /// y [rows][ld_y] = x [rows][K] . w^T, w BF16 [n_out][K]: a window's on the BF16 GEMV, a prompt chunk's on the tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y);
    void body(Work& w, int rows, int head, int64_t keys, bool window, int only_block = -1);
    // `xq`: the input's q8_1 codes are in w.xq already (a window's stream_step wrote them)
    void gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq);
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
              float* out, bool xq = false, int state = -1);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   bool keys_only, bool xq = false, int state = -1);
    void moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out);
    void moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm = nullptr);
    void moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void decode_send(Work& w, const MoeWeights& mw, int rows, bool ring);
    void decode_own(Work& w, const MoeWeights& mw, int rows);
    void grouped_experts(Work& w, int rows, const unsigned long long* tab, int groups, bool few);
    int chunk_from() const;
    bool spilled() const;   // some of the experts are read from the SSD
    static constexpr int kKept = 5;   // a read's kept states: prompt_plan.hpp's tail_points, then PrefillRequest::keep
    using Kept = std::array<int64_t, kKept>;
    size_t gs_bytes() const { return gs_floats_ * 4; }
    size_t gconv_bytes() const { return (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4; }
    /// The settled running state into `to`, laid out as running_state()'s regions follow each other.
    void keep_state(uint8_t* to);
    /// The settled state at `pos` into place `i` of PromptPath::kept (nothing when the path is closed or the card is full).
    void keep_here(int i, int64_t pos);
    /// Up to `rows` rows through the prompt path; `rows` comes back as those taken (the path's buffers may hold fewer).
    /// `ahead`: the rows that follow on the same open path, these included (PromptPath::begin). `images`: the picture rows among them.
    /// `keep_at`: the positions whose running states the pass keeps as it goes by (-1: none).
    bool prefill_step(const int32_t* tokens, const std::vector<model::PrefillImageSpan>& images, int& rows, int64_t ahead,
                      int64_t pos0, bool& windows, std::string& err, const Kept& keep_at);
    bool prompt_end(std::string& err);
    /// Between two pieces of the read in hand: the windows of the sessions that write (PrefillRequest::others_turn). False: a window
    /// failed, end the read.
    bool let_others();
    /// Whether a pass lets them: the card keeps homes a pass does not borrow (a tier of copies alone lends every one, and leaves a window
    /// nothing on the card), and it is the only card (never run with a second one, whose link the pass's copies take).
    bool steps_aside() const;
    /// The rows of a sweep: kSweepRows, or the fewer the card has room to hold through one.
    int sweep_rows() const;
    void shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq = false);
    void glu(Work& w, float* h, int64_t n);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err);
    // session_mtp.cpp
    bool mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err);
    void draft_chain(int n, int64_t keys);
    /// The checks before a chain of `n` drafts at `pos` (its state settled to pos): the drafts it can make (0: none).
    model::Result draft_ready(int64_t pos, int& n);
    void draft_rows(int rows, int n, int64_t keys);

    Mistral5Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    // a window's routed experts run beside the block's mixer and shared expert: forked to side_ after the block's
    // reads, joined before their merge
    cudaStream_t side_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    Work w_;                                  // a window's (the shared BatchScratch::solo)
    core::PooledKv pk_;                       // the cells and the state, from the model's KV pool
    int64_t backed_ = 0;                      // the positions backed
    int64_t cs_ = 0;                          // the cell stride
    uint8_t* cells_ = nullptr;                // the cells' range: position p's at cells_ + p * cs_
    std::vector<SdsaCache> caches_;           // [sparse attention layer]
    SdsaCache mtp_cache_;
    // the DeltaProduct states: kept ([layer][heads][V][K]), a window's after its last row, its convolution histories
    // ([layer][conv - 1][conv_cols]); a window's rows' inputs, convolutions and decays ([layer][kRows][...])
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    size_t gs_floats_ = 0;
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: keys' bound, head rows, rows
    std::set<uint64_t> direct_;
    std::set<uint64_t> nocapture_;   // shapes whose graph found no device memory: they run direct
    float* logits_ = nullptr;                // [kRows][V]
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // [kRows][E] the last window's rows' final normed states
    float* h_last_ = nullptr;                // [E] the state of the row before mtp_next_
    int64_t win_pos_ = 0;                    // the last window's first position and rows (0 rows: settled)
    int win_rows_ = 0;
    int win_row0_ = 0;                       // its first row in the window it shared with other sessions
    std::vector<int32_t> win_tok_;           // its tokens
    int64_t mtp_next_ = 0;                   // the MTP's caches hold the positions before it; h_last_ is the row before it
    Drafts ds_;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    // the states inside a prompt chunk that checkpoints want (tail_kept): ascending rows keep_rows_[0..keep_n_), copied into
    // keep_to_[0..keep_n_)
    int keep_n_ = 0;
    int keep_rows_[kKept] = {};
    uint8_t* keep_to_[kKept] = {};
    const std::function<bool()>* stop_ = nullptr;   // the read in hand's stop test (prefill_chunk only)
    const std::function<model::OthersTurn(bool)>* turn_ = nullptr;   // ... and the other sessions' windows inside it (let_others)
    bool cut_ = false;                              // one of those windows failed
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
    PromptPath* prompt_ = nullptr;
    std::vector<Seg> segs_;                  // the leader's, while a batch window is staged and run
    bool any_head_ = false;
    std::array<core::LazyWait, kRows + 1> lazy_win_{};
    core::LazyWait lazy_draft_{}, lazy_prompt_{};
};

}  // namespace basalt::models::mistral5
