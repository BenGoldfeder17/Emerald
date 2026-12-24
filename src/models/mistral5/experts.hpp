// src/models/mistral5/experts.hpp - the routed experts where core::ExpertTier keeps them: the main card's from a device
// table of blobs, the others computed by the CPU pool beside the card's (adapted from the Gemma 4 port's hand-off).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::models::mistral5 {

class Mistral5Model;

/// The placement is the tier's: each layer's device table holds the card address of every expert on the card and 0 for
/// the others. A decode window's grouped kernel computes the pairs whose expert has an address (moe_plan leaves the others
/// out); when any pair's expert is off the card the layer rings a doorbell in mapped memory (moe_ring) and a host thread
/// spinning on it has the CPU pool compute those pairs from the RAM tier into mapped rows, which the card's merge
/// (moe_merge) takes once the ticket is done. A layer without such a pair neither rings nor waits; with every expert on the
/// card (off_card() false) the windows hold no hand-off at all.
///
/// On an integrated GPU (one memory behind the card and the machine) the card computes those too: a table's address may be a
/// place of the RAM tier, which the card's kernels read as their own memory, and an expert only the file holds is copied
/// by the doorbell's visit to a page-locked place (ExpertStage) the card then computes it from. The CPU pool is left with
/// what a visit needs beyond those places. The refill fence covers the card's reads of a place as it covers the pool's:
/// they end before the layer's merge.
///
/// The tables follow the placement a window late: a window's choices go through the tier's lookups and promotions once
/// the next window is launched (issue_copies, on the host while that window runs), the promotions' copies go out behind
/// the last merge in each group of layers and land before the one after it, so no copy
/// sits between two windows and a window never reads a slot being written. A prompt settles every copy first
/// (prompt_begin).
class TierExperts {
public:
    ~TierExperts();
    /// `rows`: mapped host rows [m.window_rows() * n_used][n_latent] the host's pairs land in.
    static std::unique_ptr<TierExperts> make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, bool automatic, std::string& err);

    /// Decode-only copies. Their source tier still accounts for the permanent homes.
    uint64_t copy_bytes() const;
    void report_copies(int64_t& slots, uint64_t& bytes) const;
    int64_t copy_hits() const;
    void new_request();

    /// Some expert is (or may be) off the card: windows hand those pairs off and prompts stage them.
    bool off_card() const;
    /// Every expert of every layer in the current tables has an address on the main card (or in RAM the card reads): no window
    /// needs the doorbell.
    bool all_on_card() const;
    /// Whether step 0 of solo MTP drafting should wait on RAM experts through the doorbell. Never where the card reads the RAM tier
    /// itself: a draft then has those experts in every step, and would only wait for the SSD.
    bool draft_ram_step0() const;
    /// Layer l's device table: n_expert blob addresses on the card, 0 off it.
    const unsigned long long* tab(int l) const;

    /// The off-card tier's choice log doubles as the window router's output, rows * k IDs per layer.
    int32_t* choices(int l, int rows) const;

    /// Before a window: the copies the one before carried land and the tables are written again (on `stream`) when the
    /// placement moved. A draft (`draft`) can run while the copies and the refills of the main layers finish, as long as its own
    /// layer has kept its places: the lookups never change that one, only a loan or a give-back does. The doorbell's
    /// thread spins from here.
    bool begin_window(cudaStream_t stream, std::string& err, bool draft = false);
    /// After begin_window, when a second card can be reached card to card: has its chain for a window of `rows` rows queued
    /// (by a thread of its own, the launches may wait on the card), so the window's second-card pairs skip the host. Rows
    /// beyond PeerDirect::rows(), or no such card, leave the window on the doorbell.
    bool launch_peers(int rows, std::string& err);
    /// After layer l's router and latent projection (before the card's own experts): the choices and `x` (the latent rows)
    /// to the second card that holds layer l's experts, when the window runs card to card.
    void peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    /// After layer l's router: the rows and choices of the pairs off the card to the host (`x` the experts' latent input
    /// rows). The router has already written the choices into this layer's log.
    void ring(int l, int rows, const float* x, cudaStream_t stream);
    /// A drafter's layer (no log, no CPU pool): only the pairs of the experts a second card holds go through the doorbell,
    /// and merge_peer lays their rows in; the rows of the others off the cards are left as they were (zeroed).
    bool peer() const;
    void ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    void merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    /// After the card's own pairs: the host's rows of layer l into `out` (row r * k + slot); then the event if l ends a group
    /// (end_layer's where the layer may visit the host again). While
    /// it waits on the host, `warm_bytes` at `warm` (the next weights the window reads) come into L2.
    void merge(int l, int rows, float* out, cudaStream_t stream, const void* warm = nullptr,
               size_t warm_bytes = 0);
    /// After merge: the experts of layer l its visit copied for the card (ExpertStage), as a table for moe_plan; null when
    /// no visit copies any. At most `stage_groups()` of them. A window of so many pairs that a layer could need more of them has
    /// `more_visits(rows)` further visits: each time the kernels over the last table are launched, more_tab asks for the next
    /// ones and is their table (empty when the layer needed no more), and after the last one's kernels end_layer.
    const unsigned long long* staged_tab(int l, int rows, cudaStream_t stream);
    int stage_groups() const;
    int more_visits(int rows) const;
    const unsigned long long* more_tab(int l, int rows, cudaStream_t stream);
    void end_layer(int l, cudaStream_t stream);
    /// Once the window is launched: the window before's choices through the tier's lookups and promotions, then each
    /// layer's queued copies go out behind its group's event.
    void issue_copies();
    /// At the window's end (before its sync): the choices' log to the host, for the next window's issue_copies.
    void end_window(int rows, cudaStream_t stream);
    /// A session settled at a position: of the last window's rows, the `kept` from `row0` are tokens it kept. Only kept rows are learned (the tier's recency is a function of the accepted tokens, not of the window shapes);
    /// the rows of a window nobody settles are never learned.
    void settle_rows(int row0, int kept);
    /// Before a prompt: every queued copy lands, the tables follow (the prompt reads the places as they are) and the last
    /// window's choices go through the lookups.
    bool prompt_begin(cudaStream_t stream, std::string& err);
    /// While the prompt path is open (`on`: PromptPath::begin to end) its staging and tables name places on the card and in RAM: the windows
    /// that run meanwhile, other sessions' inside a pass and the read's own behind one, read the experts where they are, and their choices
    /// move none.
    void hold(bool on);
    /// Park the doorbell thread while asleep (no periodic wakeups) and unpark it on wake.
    void set_parked(bool parked);
    /// Whether the doorbell's thread hit an error: the bell is aborted for good.
    bool failed(std::string& err) const;

private:
    struct Impl;
    TierExperts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
