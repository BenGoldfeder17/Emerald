// src/models/qwen4exp/serve/read_turns.cpp - the other slots' windows inside a prompt chunk (PrefillRequest::others_turn): between
// two of its layers, on the serving thread, so that a chunk of a second does not hold the running replies for a second.
#include "pipe_gate.hpp"
#include "session.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::OthersTurn;

// The chunk and the windows then share nothing but the weights and the expert cache, and that stays as it is: one card, every expert
// in it, the chunk's buffers in memory of their own (no slot lent), and no draft layer whose one store the read holds.
bool Engine::chunk_can_wait() const {
    if (o.batch <= 1 || solo() || turns || mtp_on || dm_on || !stages.empty() || peer.valid() || !xpeers.empty() || !ver.zero_doorbell())
        return false;
    for (const PfPart& p : pf_parts)
        if (p.first >= 0 && (!p.own_now || !p.lent.empty())) return false;
    const int64_t experts = g.n_layers * g.n_expert;
    return experts > 0 && (int64_t) host_res.size() == experts && experts_home(host_res, 0, experts);
}

OthersTurn Engine::chunk_turn(int b, bool own_table, const basalt::model::PrefillRequest& r, bool idle) {
    if (!chunk_can_wait()) return OthersTurn::None;
    if (own_table) vis_unselect();   // the windows index the image positions from the table's start
    chunk_open_ = true;
    OthersTurn t = r.others_turn(idle);
    chunk_open_ = false;
    std::string e;
    // the last window's commit lands before the chunk goes on, as before a chunk of its own
    if (t == OthersTurn::Ran && !commit_settle(e)) {
        basalt::log::error("basalt serve", "%s", e.c_str());
        t = OthersTurn::Failed;
    }
    if (own_table) vis_select(b);
    return t;
}

}  // namespace basalt::models::qwen4exp::serve
