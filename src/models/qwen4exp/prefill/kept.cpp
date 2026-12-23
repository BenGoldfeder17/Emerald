// src/models/qwen4exp/prefill/kept.cpp - the running states a chunk keeps on its way (Prefill::keep_states).
#include "run.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"

namespace basalt::prefill {
using namespace detail;

void Prefill::keep_states(std::vector<KeptState> states, int64_t from) {
    kept_ = std::move(states);
    kept_from_ = from;
}

bool Prefill::Run::Chunk::keep_plan() {
    kept = kept_rows(owner.kept_, owner.kept_from_, p0, T);
    if (kept.empty()) return true;
    if (!core::conversation_session_sizes(g, ss, kept_z, err)) return false;
    for (const KeptRow& k : kept) {
        k.state->bytes = 0;
        // the PLE hash's tokens before the row: the chunk's, or the ones before the read
        const int64_t i = c0 + k.row;
        for (int j = 0; j < 2; ++j) k.state->ple_prev[j] = i + j < 2 ? prev0[i + j] : (int32_t) tokens[i + j - 2];
        // a stage without the PLE block leaves its history as it is
        if (!ple_on && ss.ple_hist != nullptr && !keep_ple(k, ss.ple_hist)) return false;
    }
    return true;
}

// `bytes` of the state at `at` bytes into its buffer, in the compute stream's order
bool Prefill::Run::Chunk::keep_bytes(const KeptRow& k, size_t at, const void* from, size_t bytes) {
    if (bytes == 0) return true;
    if (const cudaError_t e = cudaMemcpyAsync(k.state->to + at, from, bytes, cudaMemcpyDeviceToDevice, m.cs); e != cudaSuccess) {
        err = std::string("prefill: keeping a running state: ") + cudaGetErrorString(e);
        return false;
    }
    k.state->bytes += bytes;
    return true;
}

bool Prefill::Run::Chunk::keep_gdn(const KeptRow& k, const float* state) {
    const size_t row = (size_t) gdn_floats * sizeof(float);
    return keep_bytes(k, (size_t) (cur->gdn_slot - ss.gdn_ord0) * row, state, row);
}

bool Prefill::Run::Chunk::keep_ple(const KeptRow& k, const float* hist) { return keep_bytes(k, kept_z.gdn, hist, kept_z.ple); }

bool Prefill::Run::Chunk::keep_indexer(const KeptRow& k, const core::QsaState& st) {
    const size_t layer = kept_z.tail + kept_z.dead + kept_z.block_pos;
    const size_t at = kept_z.gdn + (ss.ple_hist != nullptr ? kept_z.ple : 0) + (size_t) (cur->qsa_slot - ss.qsa_ord0) * layer;
    return keep_bytes(k, at, st.idx_tail, kept_z.tail) && keep_bytes(k, at + kept_z.tail, st.idx_dead, kept_z.dead) &&
           keep_bytes(k, at + kept_z.tail + kept_z.dead, st.idx_block_pos, kept_z.block_pos);
}

// the chunk has run: its kept states count once every part of them is there
void Prefill::Run::Chunk::keep_done() {
    const size_t whole = kept_z.gdn + (ss.ple_hist != nullptr ? kept_z.ple : 0) +
                         (size_t) ss.qsa_alloc * (kept_z.tail + kept_z.dead + kept_z.block_pos);
    for (const KeptRow& k : kept)
        if (k.state->bytes == whole) k.state->pos = p0 + k.row;
}

}  // namespace basalt::prefill
