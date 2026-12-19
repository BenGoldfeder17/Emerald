#pragma once
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// Where `--ple-io auto` puts the n-gram table on a card that holds every expert: in GPU memory, or left on the SSD.
struct PlePlace {
    bool vram = false;
    bool fits = false;     ///< the table fits beside `keep` at all (false: the placement is not this rule's)
    uint64_t room = 0;     ///< with the table in GPU memory: the free bytes left for the conversations
    uint64_t spill = 0;    ///< with the table in GPU memory: the expert bytes the conversations push out at their ceiling
};

/// The table takes GPU memory the conversations may need: an elastic KV backs a conversation's cells as it grows, out of
/// free memory first and then out of the expert cache's tail, whose experts are kept in RAM from then on. Where RAM has no
/// room for them above its guard, a long conversation ends in "RAM low" stops; with the table on the SSD the same card
/// holds it. So the table goes to GPU memory only where the conversations this start allows, at their ceiling, leave
/// every expert a place: on the card, or in the RAM above the guard.
///
///   free_b     the card's free bytes now, the expert cache sized and filled
///   table_b    the table
///   keep_b     what stays free whatever is held (late allocations, a prompt chunk's own buffers)
///   kv_b       what the conversations take at their ceiling beyond the cells backed now, with the reserve a grow keeps
///              free (ExpertCache::elastic_bytes; 0: the KV is not elastic, and its room is already taken)
///   ram_spare  the RAM above the guard
///   guarded    a RAM guard is set (without one no request is stopped for RAM: the table keeps the place it had)
inline PlePlace ple_auto_place(uint64_t free_b, uint64_t table_b, uint64_t keep_b, uint64_t kv_b, uint64_t ram_spare,
                               bool guarded) {
    PlePlace p;
    if (free_b < table_b || free_b - table_b < keep_b) return p;
    p.fits = true;
    p.room = free_b - table_b - keep_b;
    p.spill = kv_b > p.room ? kv_b - p.room : 0;
    p.vram = !guarded || p.spill <= ram_spare;
    return p;
}

}  // namespace basalt::models::qwen4exp::generate
