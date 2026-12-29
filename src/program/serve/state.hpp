// src/program/serve/state.hpp - the server's state every model shares, and what a model answers.
#pragma once

#include "../cli/tokens.hpp"
#include "batch_plan.hpp"
#include "console_stats.hpp"
#include "copy_turns.hpp"
#include "decode_gaps.hpp"
#include "first_token_timing.hpp"
#include "idle_expiry.hpp"
#include "park_route.hpp"
#include "slow_notice.hpp"
#include "stay_awake_sync.hpp"
#include "think_cap.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_prefault.hpp"
#include "basalt/core/conversation_memory.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/logit_bias.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/trace_recorder.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/refused.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/drift_guard.hpp"
#include "basalt/program/script_guard.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/program/tokenizer.hpp"
#include "basalt/spec/copied_drafts.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/drawn_rows.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <thread>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace basalt::program::serve {

namespace cli = basalt::program::cli;
using Clock = std::chrono::steady_clock;
using ImgKey = basalt::core::ConversationImageKey;
using ConvCheckpoint = basalt::core::ConversationCheckpoint;

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull);
std::string stage_text();
void stall_report(std::FILE* f, uint64_t layers_during);
/// The last look every abrupt exit runs through core::last_look (protocol.cpp): the recorder's bounded dump, `why`
/// naming it ("stall", "error").  Registered on the recorder; does nothing without one.
void last_look_dump(const char* why);

enum class Flow { proceed, next, quit, error };

struct SlotWin;

// Below this much free VRAM a later allocation (a first-used window's buffers, the desktop, another program) can make
// a driver that pages GPU memory do so, and a graph spinning on a host flag then never finishes.  A driver that
// fails such an allocation instead needs room only for what is allocated after loading (lazily loaded kernels, graphs,
// a streaming state's residency map).
inline constexpr int kVramStallMib = 256;
inline constexpr int kVramFloorMib = 128;
inline int vram_floor_mib() { return basalt::platform::gpu_memory_pages() ? kVramStallMib : kVramFloorMib; }

// At namespace scope, not nested in Runtime::BSlot: a nested type's default member initialisers are not
// usable until the outermost class is complete, and is_constructible_v<DecodeTiming> — the constraint
// behind std::optional::emplace() — read before that returns false and keeps it.
struct DecodeTiming {
    basalt::core::DecodeHostTiming::AdaptStats adapt0;
    int64_t rows{}, first_tokens{};
    double verify_ms{}, launch_ms{}, host_ms{}, emit_ms{};
};

// An idle conversation's write to the disk tier: the idle spell it was made in (BSlot::idle_busy), and how many writes
// had failed by then.
struct SpillNote {
    double since = -1;
    size_t failed = 0;
};

// The stay-awake sync's steps over the Runtime's own state (stay_awake_sync.hpp): the predicate's flag, the asleep
// flag and the guard itself.
struct StayAwakeSyncSteps {
    bool& enabled_flag;
    bool& asleep_flag;
    basalt::platform::StayAwake& guard;
    bool enabled() const { return enabled_flag; }
    bool asleep() const { return asleep_flag; }
    void write_asleep(bool next) { asleep_flag = next; }
    bool held() const { return static_cast<bool>(guard); }
    void release() { guard.release(); }
    bool acquire() {
        guard = basalt::platform::StayAwake::acquire("Basalt serving on integrated GPU");
        return static_cast<bool>(guard);
    }
    void granted() { basalt::log::info("basalt serve", "keeping the system and display awake while serving"); }
    void refused() { basalt::log::warn("basalt serve", "stay-awake request refused: display sleep may stall serving"); }
};

// The server's state every model shares: its input, its requests' conversation chain, its slots.
class Runtime {
public:
    Runtime(basalt::program::CommonOptions& options, basalt::core::ModelFile& file, std::string& error, const int64_t& vocab,
            std::optional<basalt::program::grammar::PackVocab>& vocab_tables)
        : o(options), model_file(file), err(error), n_vocab(vocab), grammar_vocab(vocab_tables) {
        freed_partial_owners_.reserve(kFreedReady);
        drained_partial_owners_.reserve(kFreedReady);
        gaps.configure(basalt::core::diagnostics().gap_warnings, basalt::core::diagnostics().gap_warnings_bar_ms,
                        basalt::core::diagnostics().gap_warnings_all);
    }
    // the stdin reader thread and split-pipeline worker use this object's state: they end before the object does
    virtual ~Runtime();
    int execute();
    Flow dispatch();
    int run_requests();
    int shutdown();
    int init_protocol();
    void note_free_vram();
    int announce();
    // ---- start and end
    virtual int init_before_input() = 0;
    virtual int init_after_input() = 0;
    virtual void after_input_start() {}
    virtual void print_info() = 0;   // the INFO line
    virtual void at_exit() {}
    /// The pack's tokenizer rule, set before the input starts.
    basalt::model::ModelAdapter::PreTokenizer pre_{};
    std::vector<basalt::model::ModelAdapter::PreTokenizer> pres_;   // the ones the pack's tokenizer.json may name
    static constexpr int kPenaltyWindowCap = 4096;
    // ---- what a model answers: one call per batch window at most, the rest per command or per request
    virtual bool next_batch_window() = 0;
    virtual bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr) = 0;
    /// SLEEP (`down`) or WAKE: the model gives its VRAM back, or takes it again. `reply` gets the VRAM line that
    /// answers the command; it is not written here, so the caller can send it as the last thing a SLEEP does.
    virtual void sleep_command(bool down, std::string& e, std::string& reply) = 0;
    virtual Flow run_request() = 0;
    virtual void solo_draft_back(bool) {}
    /// Whether a capture or a read of `need` bytes of RAM may go ahead: only while the RAM guard reads its level as ok,
    /// and with `floor` left free after it (the disk tier's floor sits above the guard's). `verdict` gets the check
    /// that decided and the host RAM available at that instant.
    bool capture_admit(uint64_t need, basalt::core::ConversationFloor floor, basalt::core::Admission* verdict = nullptr);
    /// capture_admit, and when RAM is short (not when it cannot be told) the cached conversations are shed, each pass
    /// rechecking physical RAM and handing the evicted parks of a spilling cache to the disk tier, until it fits.
    /// `verdict` gets the check that decided, as capture_admit's.
    bool capture_admit_shedding(uint64_t need, basalt::core::ConversationFloor floor, basalt::core::Admission* verdict = nullptr);
    basalt::core::ConversationFloor untiered_park_floor() const;
    basalt::core::ConversationFloor guard_park_floor() const;
    /// The conversations the RAM tier evicted for others go to the disk tier: what every put into the RAM tier is followed
    /// by, or they are in neither tier and outside its budget. The number the disk tier took.
    size_t hand_spilled();
    enum class Kept { No, Ram, Disk };
    /// An image already in RAM into the RAM tier, or, when that does not take it, into the disk tier; what it evicts goes
    /// to the disk tier too.
    Kept keep_image(basalt::core::SavedConversation&& image);
    /// The free host memory that parks and sheds are judged by; a test sets another reading.
    std::function<std::optional<basalt::platform::HostMemory>()> host_memory = basalt::core::conversation_host_memory;
    size_t park_recycle_limit(std::optional<size_t> full_segments = std::nullopt);
    size_t park_prefault_segments(int64_t positions);
    void prefault_during_decode(int64_t positions, int slot = 0);
    void prefault_during_prefill(int64_t positions, int slot);
    size_t park_warm_credit(int64_t positions, int slot);
    void prefault_during_idle();
    // Signal the worker to stop before prompt reads and parks, without waiting for it.
    void finish_park_prefault(bool keep);
    bool shed_park_pool();
    void report_park_pool();
    size_t park_prefault_inflight_bytes() const;
    int next_idle_line(int ms);
    /// The refusal of a capture of `tokens` tokens (a snapshot of `snapshot_bytes`): counted, and said in the log once
    /// per episode, at warn level, while admission stays closed. `what` names the step ("parking", "disk write").
    void refuse_parking(const basalt::core::Admission& why, const char* what, size_t tokens, uint64_t snapshot_bytes);
    /// A capture was admitted: an episode of refusals ends, with one summary line.
    void parking_admitted();
    /// capture_admit, then refuse_parking or parking_admitted by its verdict. With `shed`, a refusal by physical RAM
    /// sheds parked conversations first, as capture_admit_shedding does, and refuses only if that frees too little.
    bool admit_parking(uint64_t need, basalt::core::ConversationFloor floor, const char* what, size_t tokens,
                       uint64_t snapshot_bytes, bool shed = false);
    virtual bool park_current(size_t held, int64_t kept) = 0;
    virtual bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) = 0;
    /// Waits for the checkpoint save still on its way to the host, if any; a save that failed drops its checkpoint.  Every
    /// reader of a checkpoint's bytes (a restore, a copy, a park) calls it first.
    void ckd_finish();
    /// Whether any card's save still in flight is keyed to these bytes (a checkpoint's `state_a`): they must not be freed.
    bool ckd_inflight(const void* key) const;
    /// Writes the `CONV` line with the RAM tier's figures (a restore adds the tokens it returned and its ms), for
    /// every model after it parks or restores a conversation.
    void report_conversations(long long restored = -1, double restored_ms = 0);
    /// Once per drop below the RAM guard's floor, between steps: the parked conversations leave RAM (to the disk tier
    /// when it is on and holds no copy of them yet, the others are dropped), the checkpoint blocks kept for reuse are
    /// freed and the heap's free pages return to the OS. The checkpoints stay: a request may already resume from one.
    /// None of that when the RAM is back above its floor by itself or with what shed_unused gave back.
    void shed_if_low();
    /// While the guard reads low, at every call: what nothing uses goes back to the OS (release_unused; the blocks of a
    /// conversation on its way to the disk get free only when its writer is done). False when it does not read low.
    bool shed_unused();
    /// With the image encoder's weights in RAM and no picture for kImageWeightsIdle: they go back to the OS. True while
    /// they are still held, so that the idle loop looks again.
    bool expire_image_weights();
    /// How long the image encoder's weights stay in RAM after the last picture.
    static constexpr double kImageWeightsIdle = 600;
    std::optional<Clock::time_point> last_picture;
    bool encoding = false;   ///< an ENC, ENCM or ENCV command runs: its next picture needs those weights
    /// `CACHE CLEAR`, between requests and windows: the parked conversations leave RAM and the disk tier's conversations
    /// are deleted, none written on the way. What a request holds (its slot, its checkpoints, a conversation it took from
    /// the cache) is not touched, and a conversation dropped here is read again by the turn that would have resumed it.
    /// Answers one `CACHE conversations=N ram_mib=M disk_conversations=K disk_mib=L` line and the `CONV` figures.
    void clear_conversation_cache();
    /// capture_admit for a step of the disk tier that takes no whole image (a write from a session, a read with the
    /// K/V left in its files).  When RAM refuses it while the RAM tier holds conversations, those leave for the disk
    /// tier until RAM admits it or none is left to go (conversation_cache_to_store), and the caller waits for the
    /// writer.  The disk tier's index may change.  `verdict` gets the last check, as capture_admit's.
    bool admit_streamed(uint64_t need, basalt::core::ConversationFloor floor, basalt::core::Admission* verdict = nullptr);
    /// From READY on the RAM guard watches MemAvailable against the reserve (--ram-reserve-mib); with 0 it never
    /// starts. The disk tier keeps a GiB above that floor either way.
    void start_guard();
    virtual int64_t slot_context(int slot) const = 0;
    virtual bool copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) = 0;
    virtual bool slots_share_cells() const { return true; }   // one slot's positional state can be copied to another
    /// Another slot's checkpoint (a decoding slot's too) can be copied into the request's slot: copy_from_slot with `at`.
    virtual bool slots_copy_checkpoints() const { return slots_share_cells(); }
    virtual int64_t idle_copy_limit() const { return 0; }
    virtual bool slot_copy_possible(int, int64_t) { return true; }
    /// Whether some other slot can take slot `b`'s cells below `positions` at little cost (ModelSession::copies_shared_starts).
    virtual bool checkpoint_copies(int, int64_t) const { return false; }
    virtual bool slot0_solo() const = 0;   // slot 0 of the batch windows is the solo session
    virtual Flow enc_command(const std::string& cmd) = 0;
    virtual size_t spill_to_disk(bool at_exit, size_t limit) = 0;
    virtual bool park_idle_engine(std::string& e) = 0;
    /// Seconds until the next conversation becomes parkable - one still inside the `kParkAfterBusy` grace - or <0
    /// when none is waiting to ripen, 0 when one is ripe and the park ladder would not take it.  The idle wait stays
    /// open for a positive wait rather than blocking on the pipe, where nothing parks the conversation until some
    /// later command happens to arrive.
    virtual double next_park_due() const { return -1.0; }
    /// Idle conversations without a turn for --conversation-idle-seconds leave VRAM. True when one left.
    virtual bool expire_idle_conversations() { return false; }
    virtual void kv_ceiling_note() {}   // a model with an elastic KV sends its ceiling again when it moves
    // ---- the console's figures (console_stats.hpp), once the server sends STATS
    ConsoleStats stats{};
    /// The model's expert counts so far (none for a dense model).
    virtual LookupCounts lookup_counts() { return {}; }
    /// Whether a request in a slot may carry a logit bias (the model applies each slot's own to its windows).
    virtual bool slot_logit_bias() { return false; }
    /// ModelSession::adapter_id
    virtual uint64_t adapter_id(const std::string& name, bool& known) { known = name.empty(); return 0; }
    /// ModelSession::adapter_decode_only
    virtual bool adapter_decode_only(uint64_t id) const { (void) id; return false; }
    /// Mounts a checkpoint onto batch slot `b`'s session (for restoring a decode-only slot's neutral prompt snapshot).
    virtual bool restore_slot_checkpoint(int b, const ConvCheckpoint& c) { (void) b; (void) c; return false; }
    /// The expert map's sample: the 576 cells over all pairs, each one's home and its lookups since the last call. False for a model
    /// without routed experts. The first call starts the counting.
    virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// A dense model's weights as the map: `total` bytes of its layers in `kExpertMapCells` equal slices, each one's home
    /// (where most of its bytes live), the counts all 0 (core/expert_map.hpp). False for a model with experts.
    virtual bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
        (void) total; (void) homes; (void) routed;
        return false;
    }
    /// Per card (CUDA ordinal): the experts it holds and the VRAM their slots take, the KV cache's VRAM (-1: not known), and
    /// the host-to-device bandwidth as the start measured it (0: not measured). Sent as
    /// `INFO cards=<bus id>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or ->;...` whenever it changes.
    struct CardFacts {
        int device = 0;
        int64_t expert_slots = 0;
        double h2d_gbps = 0;
        uint64_t expert_bytes = 0;
        int64_t kv_bytes = -1;
    };
    virtual std::vector<CardFacts> card_facts() { return {}; }
    virtual void stats_peer_slots() {}
    std::string cards_sent_{};
    /// A decode window of `slot` (see ConsoleStats::window); around a window or a batch round, its lookups.
    void stats_window(int slot, int offered, int accepted, int tokens) {
        stats.window(slot, offered, accepted, tokens);
    }
    void stats_lookups_begin() { stats.lookups_begin(lookup_counts()); }
    void stats_lookups_end() { stats.lookups_end(lookup_counts()); }
    /// Writes the XSLOT and XMAP lines when due (`force`: now, as a request ends).
    void stats_tick(bool force = false);
    /// Writes the queued gap warning lines and, when due, the XGAP line (decode_gaps.hpp).
    void gaps_flush();
    /// The TRACE command's one reply line, from trace_state_ and the recorder's result (commands.cpp): answered
    /// between windows by gaps_flush, and waited for by the command itself.  It never waits while batch slots
    /// are active (their rounds run on this thread); dispatch's idle branch answers a TRACE left pending when a
    /// batch ended.  Command thread only.
    void trace_reply(bool wait);
    /// --trace-gap-ms: a judged window gap of REC.gap_ms or more requests a flight-recorder dump, at most once a
    /// minute (commands.cpp).  An excluded window (cold: expert loads) never dumps, the same ones on_window does
    /// not judge.  Safe from any thread that runs rounds.
    void trace_on_gap(const WindowRecord& rec);
    /// A decode window of `rows` rows at position `depth`: whether the GPU's clock is probably stuck (slow_notice.hpp).  When
    /// that notice begins or ends the server hears it as an INFO line.  `alone`: no other reply, prompt read or picture ran
    /// beside this window or the one before it.
    void note_speed(const WindowRecord& rec, int rows, int64_t depth, bool alone);
    SlowNotice slow_notice{};
    bool plain_round = false;   ///< the round comes from dispatch itself, not from inside a prompt read, a picture or a disk write
    /// The engine leaves on an error, not a clean exit: the recorder's last dump, nothing on stdout (runtime.cpp).
    void trace_error_dump();
    // ---- decode gap warnings (decode_gaps.hpp), the command thread only
    GapWarnings gaps{};   ///< configured once here from diagnostics()
    Clock::time_point gap_start = Clock::now();
    double gap_idle_ms = 0, gap_between_ms = 0, decode_busy_s = 0;
    double gap_work_ms = 0;   ///< decode gaps: batch rounds' time in model decode calls (windows, decode_kept, drafts), a running total
    double gap_offload_ms = 0;   ///< decode gaps: batch rounds' cpu_offload from the window parts, a running total, the offload inside gap_work_ms
    double gap_emit_ms = 0;   ///< decode gaps: batch rounds' token line writes, a running total
    int64_t decode_tokens = 0;
    Clock::time_point round_end_{};   ///< end of the last batch round (zero: none yet)
    std::atomic<int> trace_state_{0};   ///< TRACE pending: 0 none, 1 dump requested, 2 refused (busy), 3 recorder
                                        ///< off (the reader thread sets it, trace_reply on the command thread clears it)
    std::atomic<uint64_t> trace_ticket_{0};     ///< the TRACE's dump ticket, 0 none (the reader thread sets it
                                                ///< before state 1, trace_reply clears it)
    std::atomic<uint64_t> trace_gap_ticket_{0}; ///< the gap trigger's dump ticket, 0 none (trace_on_gap sets it,
                                                ///< trace_reply on the command thread clears it)
    std::atomic<int64_t> trace_gap_ms_at_{INT64_MIN};   ///< the last gap dump's steady ms: the once-a-minute limit
                                                        ///< (compare_exchange by any thread that runs rounds)
    basalt::program::CommonOptions& o;
    basalt::core::ModelFile& model_file;
    std::string& err;
    const int64_t& n_vocab;
    std::optional<basalt::program::grammar::PackVocab>& grammar_vocab;
    std::shared_ptr<const basalt::program::ScriptVocab> script_vocab;
    std::shared_ptr<const basalt::program::DriftGuardVocab> drift_vocab;
    // ---- the conversation cache (see ConvCheckpoint).  `live` is what the session holds right now: the tokens it
    // has consumed, so a request that starts with exactly them continues without any copy.  `checks` are the saved
    // points; every one of them is a prefix of `live` (the loop drops the rest), so they form a chain - the radix
    // cache's tree collapsed onto the one branch of history whose cells the session holds.  The chain's root is the
    // deepest point every request so far shared (the end of the system prompt, in practice); the retention policy
    // pins it and rotates the rest LRU (conv_cache.hpp), so a new chat that shares that prefix mounts through it
    // instead of reading it again.
    std::vector<int32_t> live{};
    std::vector<ImgKey> live_imgs{};
    std::vector<ImgKey> req_imgs{};
    bool live_ok{};
    std::vector<ConvCheckpoint> checks{};
    /// The checkpoint save in flight (see ckd_finish).  Declared after `checks`: its wait runs before their bytes are freed.
    basalt::core::CheckpointDeferral ckd{};
    /// A model split across two cards: the second card's part of that save, on its device.
    basalt::core::CheckpointDeferral ckd_peer{};
    int ckd_peer_dev = -1;
    /// Cards after the second: one spare each, so their part of a save does not wait on the copy. Six is the rest of an
    /// 8-card split.
    static constexpr int kFurtherCkpt = 6;
    basalt::core::CheckpointDeferral ckd_further[kFurtherCkpt]{};
    int ckd_further_dev[kFurtherCkpt] = {};
    int ckd_further_n = 0;
    /// A checkpoint of `to` tokens already in the chain is used again (and keeps the higher `source`): true.
    bool touch_check(int64_t to, ConvCheckpoint::Source source);
    /// Adds a checkpoint to the chain; the least recently used one goes first past --prompt-cache, and past the pool
    /// (check_pool) the least recently used one of every chain.
    void keep_check(ConvCheckpoint&& c);
    /// A copy of the checkpoint `c` at the end of `chain`; false (and nothing added) when the host has no memory for it.
    static bool copy_check(const ConvCheckpoint& c, std::vector<ConvCheckpoint>& chain);
    /// Session `s`'s running state at `to` (the conversation `ids[0..to)`, its pictures `imgs`) into `c`: snapshotted on
    /// the device now, it moves to the host while the work goes on (ckd).
    /// `kept`: the state the read kept as it passed `to` (ModelSession::tail_state), not the session's own.
    bool capture_check(basalt::model::ModelSession& s, int64_t to, ConvCheckpoint::Source source, const int32_t* ids,
                       std::vector<ImgKey> imgs, ConvCheckpoint& c, bool kept = false);
    /// The last capture_check or conversation capture took nothing: the session's running state was refused (a model that
    /// keeps no checkpoint, or none at that position), or the host had no memory for the copy. The caller goes on without that checkpoint or parked copy instead of
    /// failing the request, and the conversation is read again when it returns.
    bool state_refused = false;
    static constexpr const char* kHostRefused = "the host refused an allocation";
    /// The line of a command the input thread was refused memory for, as it reaches the main loop, which says kHostRefused.
    /// Short enough for a std::string to hold without memory.
    static constexpr const char* kRefusedRun = "ERR_GENT";
    /// Says once per reason that a conversation goes on without its checkpoint or parked copy.
    void note_state_refused(const char* what, const std::string& why);
    /// Past the pool (check_pool x check_bytes, or more checkpoints than the chains hold), the least recently used
    /// checkpoint of every chain goes, what no chain needs first (pool_spare_victim).  `strides_only`: after a chain was
    /// copied, only the checkpoints inside messages.
    void trim_check_pool(bool strides_only = false);
    void trim_check_pool_now(bool strides_only);
    /// Every chain of checkpoints the pool is shared by: the solo session's, the one a request in another slot set aside,
    /// every slot's.
    std::vector<std::vector<ConvCheckpoint>*> check_chains();
    /// The least recently used checkpoint of every chain goes; with `keep_roots` no chain's root does, with `strides_only`
    /// nothing but a checkpoint inside a message (false then, when there is no other).
    bool drop_oldest_check(bool keep_roots, bool strides_only = false);
    /// Before a checkpoint of `bytes` is taken: where the pool would have to grow for it and the RAM is not there, the
    /// least recently used checkpoints make the room.
    void check_room(size_t bytes);
    /// Between requests: a block or two made ahead, so that the next checkpoints do not wait for them.
    void grow_checks_ahead();
    /// The checkpoint blocks that no checkpoint uses, all but one, and, unless pictures are being encoded, the image
    /// encoder's weights go back to the OS; their bytes. Both come back when they are needed.
    uint64_t release_unused();
    /// The checkpoints inside a message a conversation keeps (conv_cache::inside_places), and one more place each for the
    /// late-edit checkpoint and for the start that waiting prompts share (shared_prompt_cuts): it must outlast the tail
    /// checkpoints of the read that made it, or the prompts that wait for it find nothing.
    size_t inside_places() const {
        return basalt::program::conv_cache::inside_places(o.prompt_cache_tail, o.prompt_cache_every) +
               (o.late_edit_checkpoint ? 1 : 0) + (prefix_min() > 0 ? 1 : 0);
    }
    /// Windows run while a conversation's checkpoints are read where they lie (write_beside): no chain is trimmed.
    bool checks_read = false;
    /// The checkpoints of the largest running state every chain holds together: the pool --checkpoint-pool-mib fits
    /// (conv_cache::pool_checkpoints), set by the runtime once it knows that state's bytes (check_bytes).  Shorter
    /// conversations' checkpoints take their own bytes: the chains hold up to check_pool x check_bytes, and at most
    /// conv_cache::pool_most checkpoints.
    size_t check_pool{};
    uint64_t check_bytes{};
    uint64_t check_clock{};
    uint64_t adapter_cached{};
    std::optional<basalt::core::ConversationCache> conversations;
    // Only the serve thread handles the live model and the recycle pool. The worker publishes storage in its job.
    std::shared_ptr<basalt::core::ConversationPrefault> park_prefault_;
    std::atomic<std::shared_ptr<basalt::core::ConversationPrefault>> park_prefault_job_;
    std::thread park_prefault_worker_;
    std::atomic<uint64_t> park_prefault_wake_{0};
    std::atomic<bool> park_prefault_stop_{false}, park_prefault_disabled_{false};
    std::atomic<size_t> park_prefault_inflight_{0};
    int64_t park_prefault_pos_ = -1;
    size_t park_pool_reported_segments_ = 0;
    std::optional<uint64_t> park_shed_drop_;
    bool park_prefault_idle_ = false;
    bool park_pool_active() const;
    bool check_park_pool_ram();
    void set_park_prefault_target(int64_t positions, bool exact, int slot = 0);
    void wake_park_prefault();
    void run_park_prefault();
    void release_park_heap();
    basalt::core::RefusalEpisodes parking_refusals;
    // park refusals grouped by the check that decided them, plus the two paths that never asked admission:
    // refused= stays the total; these name which gate turned the capture away
    basalt::core::ParkFigures park_figures;
    // the disk tier under it (--conversation-cache-dir): what leaves the session or the RAM cache is written there,
    // and a prompt that starts with a stored conversation reads it back, after a restart too
    basalt::core::ConversationStore disk{};
    virtual int64_t disk_min_tokens() const = 0;
    // the disk tier's floor: --conversation-cache-disk-min-tokens when set, else the model's own
    int64_t disk_min_floor() const {
        return o.conversation_cache_disk_min_tokens >= 0 ? o.conversation_cache_disk_min_tokens : disk_min_tokens();
    }
    static constexpr int64_t kDiskStaleTokens = 4096;   // a stored copy this close to the chain's end is kept
    // the RAM the images on their way to the disk hold at one time (conversation_queue_takes)
    uint64_t disk_queue_cap() const { return (uint64_t) o.conversation_cache_disk_queue_mib << 20; }
    using ParkMode = basalt::program::CommonOptions::ConversationParkMode;
    // --conversation-cache-park-mode: whether the disk tier takes parks even where RAM could hold one.
    bool park_prefers_stream() const { return o.conversation_cache_park_mode == ParkMode::Stream; }
    /// --conversation-cache-park-mode, in the terms park_route chooses between.
    basalt::program::serve::ParkModeRoute park_mode_route() const {
        switch (o.conversation_cache_park_mode) {
            case ParkMode::Image: return basalt::program::serve::ParkModeRoute::Image;
            case ParkMode::Stream: return basalt::program::serve::ParkModeRoute::Stream;
            case ParkMode::Auto: break;
        }
        return basalt::program::serve::ParkModeRoute::Auto;
    }
    /// which route this park asks for first: written from the session, or held as a whole image for the writer.
    /// `tier_refuses` is the RAM tier's verdict on a park of this size, `ram_admits` whether RAM admits its image.
    basalt::program::serve::ParkRoute chosen_park_route(bool can_stream, bool tier_refuses, bool ram_admits) const {
        return basalt::program::serve::park_route(park_mode_route(), can_stream, tier_refuses, ram_admits);
    }
    /// what the boot line says the mode is.
    const char* park_mode_text() const {
        switch (o.conversation_cache_park_mode) {
            case ParkMode::Stream: return "from the session";
            case ParkMode::Image: return "as whole images";
            case ParkMode::Auto: break;
        }
        return "auto";
    }
    basalt::core::ConversationFloor disk_floor{};
    bool disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, uint64_t adapter);
    int64_t pp_total{};
    int64_t pp_from{};
    int64_t pp_next_check{};
    int64_t pp_part_ckpt{};
    int64_t pp_reached{};
    Clock::time_point pp_t0{};
    // why the last checkpoint_at failed - a failed device sync is the GPU itself, not the checkpoint, and the error
    // says so
    std::string ckpt_why{};
    // GENT: the request text arrives as bytes and the reader thread turns it into ids, from the pack's tokenizer tables
    basalt::program::Tokenizer text_tokenizer{};
    std::string text_tokenizer_note{};
    /// The raw bytes an ordinary token stands for; empty for special/control tokens or when the tokenizer is unavailable.
    std::string_view token_bytes(int32_t id) const {
        return !text_tokenizer_note.empty() || id < 0 || (size_t) id >= text_tokenizer.vocab_size() ||
               text_tokenizer.is_special(id)
                   ? std::string_view() : std::string_view(text_tokenizer.token_bytes(id));
    }
    bool lookup_prompt_rows = false;
    bool lookup_full_series = false;
    /// A window's drafts without the drafter (copied_drafts.hpp): `produced` tokens of the history are the reply's. `fields`: the
    /// request may also take the prompt's reordered fields (lookup_prompt_rows).
    template <class LookupMost, class Weigh>
    basalt::spec::CopiedWindow copied_window(basalt::spec::SuffixDrafter& index, basalt::spec::SeriesWatch& watch,
                                             basalt::spec::DraftPolicy::LookupTrust& trust, int64_t produced, int most, int32_t* out,
                                             const LookupMost& lookup_most, const Weigh& weigh, bool fields) const {
        const auto bytes = [this](int32_t id) { return token_bytes(id); };
        const size_t reply = (size_t) std::max<int64_t>(0, produced);
        return basalt::spec::copied_window(
            index, watch, trust, reply, most, out, lookup_most, bytes, [this](std::string_view s) { return text_tokenizer.whole_id(s); },
            [&](const basalt::spec::CopiedDrafts& c, int32_t first) -> basalt::spec::DraftPolicy::Pick {
                if (c.series() && lookup_full_series && c.k != most - 1) return {};
                return weigh(c, first);
            },
            [&](int cap, int32_t* to) {
                if (!fields || !lookup_prompt_rows) return 0;
                return index.propose_fields(reply, cap, to, bytes, [this](std::string_view s, std::vector<int32_t>& ids) {
                    return text_tokenizer.encode_proposal(s, ids) &&
                           std::all_of(ids.begin(), ids.end(), [this](int32_t id) { return id >= 0 && id < n_vocab; });
                });
            });
    }
    /// Whether the reply's series fills the next window too, asked behind a series window of `T` rows that held to its last one,
    /// so that the drafter's pass can be left out: where `T` is all the slot may take (`most`) or the session says so, and
    /// while this request's series hold. The next window may be shorter if the KV pages can hold fewer rows.
    bool series_continues(const basalt::model::ModelSession& session, const basalt::spec::SuffixDrafter& index, double rate,
                          int64_t produced, int T, int most, int64_t pos, int64_t room, int32_t* out) const {
        if (rate < 0.90 || (T != most && !session.skip_draft_for_series(T))) return false;
        const int limit = session.window_limit(pos);
        int rows = T;
        if (limit > 0 && limit < rows) {
            if (!session.skip_draft_for_series(limit)) return false;
            rows = limit;
        }
        return rows >= 2 && room >= rows &&
               basalt::spec::series_drafts(index, (size_t) std::max<int64_t>(0, produced), rows - 1, out,
                                           [this](int32_t id) { return token_bytes(id); },
                                           [this](std::string_view s) { return text_tokenizer.whole_id(s); }) == rows - 1;
    }
    std::mutex gent_mu{};
    std::map<uint64_t, std::vector<int32_t>> gent_ids{};   // tokenized prompts waiting for their request line, by sequence
    uint64_t gent_seq{};
    // ---- the slots: a prompt the server sends once (`PROMPT`: text the engine tokenizes, `PROMPTI`: ids) and then names by
    // handle (`#<handle>[+<id>,...]` where a GEN line has its ids), so a request that runs in several engine runs or
    // waits for a slot does not send or tokenize it again.  The input thread takes it in and answers `PROMPT <handle>
    // <n>` at once, even while a request runs; `PMATCH <handle>` then says what each idle slot holds of it.  Guarded by gent_mu.
    struct HeldPrompt {
        std::vector<int32_t> ids;
        bool media = false;   ///< its pictures are placed by the request that reads it: a held conversation meets it only as an exact prefix
    };
    std::map<uint64_t, HeldPrompt> prompts{};
    /// Prompts held at once at most: past it the oldest goes (a request that never freed its prompt). Every slot's request
    /// holds one and may hold its continuation's beside it, and queued requests hold theirs.
    size_t prompts_cap() const { return 64 + 4 * bs.size(); }
    /// The tokens an idle slot's conversation holds for its next turn; null when it holds none (or is decoding).
    const std::vector<int32_t>* idle_ids(int b) const;
    struct SlotMeet {
        int64_t match = 0;   ///< the tokens of the prompt the slot's conversation continues (another conversation sharing a head: 0)
        int64_t held = 0;    ///< the tokens it holds
        bool turn = false;   ///< the prompt keeps the latest turn, even if the client omitted the reply's thinking
        /// no empty slot can back a copy of `match` tokens without the experts giving room (mark_tight): a branch off
        /// this conversation that took another slot would hold the start twice at the expert cache's cost
        bool tight = false;
    };
    std::vector<SlotMeet> slot_meets(const std::vector<int32_t>& prompt, bool media) const;
    /// Sets `tight` on each slot whose conversation the prompt shares a start with: there is a slot that holds nothing
    /// (not running, no conversation), and every such slot would be short of room for `match` tokens (kv_room_wanted),
    /// so the cells would come out of the expert cache. With no empty slot a branch takes a conversation's place
    /// and backs nothing new: not tight. From the main loop, between requests and windows.
    void mark_tight(std::vector<SlotMeet>& meets);
    /// The PMATCH reply: `PMATCH <handle> <match>:<held>[:turn] ...` a slot, then ` tight=<b>,<b>` naming the tight
    /// slots when there are any (a server that does not know the word reads the slots' words only).
    static std::string match_line(uint64_t handle, const std::vector<SlotMeet>& meets);
    /// Holds a prompt and returns its handle.
    uint64_t hold_prompt(HeldPrompt&& p);
    /// PROMPTI [img] <id,id,...>, from the input thread: held and answered.
    void take_prompt_ids(const std::string& line);
    /// PHEAD <handle> <other,...>: exact starts shared by immutable held prompts, answered by the input thread.
    void prompt_heads(const std::string& line);
    /// Long starts shared by held prompts, considered before the request reads past their boundaries.
    std::vector<int64_t> shared_prompt_cuts(const std::vector<int32_t>& ids);
    /// Whether another held prompt (not `own`) starts with the first `tokens` of `ids`: a request that waits for the same
    /// conversation, or runs beside this one from it.
    bool start_held(const std::vector<int32_t>& ids, int64_t tokens, uint64_t own);
    /// Whether concurrent prompts may add mid-prompt checkpoints at shared prefix boundaries.
    virtual bool slots_share_prefixes() const { return slots_copy_checkpoints(); }
    int64_t prefix_min() const {
        return o.batch > 1 && o.prompt_cache > 1 && slots_share_prefixes()
            ? std::max(o.prompt_cache_root, basalt::model::flag_default::prompt_cache_root) : 0;
    }
    /// Free a held prompt handle on the input thread and queue its partial-slot owner handoff for the main loop.
    void prompt_free_input(const std::string& line);
    /// Apply queued partial-slot owner releases/handoffs on the main loop.
    void drain_partial_releases();
    /// PMATCH <handle> and direct PFREE <handle> on the main loop.
    void prompt_command(const std::string& line);
    std::vector<std::pair<uint64_t, uint64_t>> freed_partial_owners_{};   ///< guarded by gent_mu: {freed_handle, replacement}
    std::vector<std::pair<uint64_t, uint64_t>> drained_partial_owners_{};  ///< the main loop's side of it: the two change places
    static constexpr size_t kFreedReady = 256;   ///< places taken at the start, so a PFREE asks for no memory
    std::atomic<bool> stop_req{};
    std::atomic<bool> stdin_lost{};
    std::atomic<uint64_t> stop_seq_{0};
    uint64_t in_seq_next_ = 0;      ///< reader-thread monotonic seq for stoppable commands (guarded by in_mu)
    uint64_t active_cmd_seq_ = 0;   ///< main-thread seq of the active stoppable command
    static constexpr uint64_t kClearStopSeq = ~uint64_t{0};   ///< BGEN: clears active_cmd_seq_ on pop without bumping in_seq_next_
    std::thread reader_{};
    std::atomic<bool> reader_stop_{};
    std::mutex in_mu{};
    std::condition_variable in_cv{};
    std::deque<std::string> in_lines{};
    std::deque<uint64_t> in_seqs{};   ///< parallel to in_lines (guarded by in_mu); 0 keeps active_cmd_seq_ unchanged
    bool stop_requested() const {
        return stop_req.load() || stdin_lost.load() ||
               (active_cmd_seq_ > 0 && stop_seq_.load(std::memory_order_acquire) >= active_cmd_seq_);
    }
    void pop_front_locked(std::string& out);
    /// `to_main` to the main loop, in the order of the input. Without memory for its place it waits until the main loop has
    /// taken a line out, and is lost only when the runtime ends meanwhile.
    void hand_over(std::string&& to_main);
    static constexpr int kLinesReady = 64;   ///< the lines that may wait for the main loop without asking for memory
    bool in_eof{};
    std::mutex ram_stop_mu{};
    std::string ram_stop_reason{};
    uint64_t guard_floor{};
    uint64_t ready_avail{};
    uint64_t ready_cgroup_avail{};
    uint64_t ready_footprint{};
    uint64_t ready_file_cache{};
    uint64_t ready_rss{};
    uint64_t shed_drop{};
    std::string line{};
    // ---- the slots: the slots of the batch windows
    struct BSlot {
        bool active = false, stop = false;
        double resume_said = -1;       ///< the busy clock when a failed resume was last logged (once a second)
        int32_t x = 0;                 ///< the token the next window feeds (not yet in the slot's state)
        int64_t p = 0;                 ///< its position
        int64_t produced = 0, max_new = 0;
        ThinkCap think_cap;            ///< the thinking tokens it may still write
        int64_t drawn0 = 0;            ///< the reply's tokens before this run: its draws count on from them
        Clock::time_point t0;
        std::optional<DecodeTiming> decode_timing;
        std::optional<FirstTokenTiming> first_token_timing;   ///< a request's, when this slot writes its first token
        // the slot's own conversation cache: the tokens its sessions hold (the prompt, then every token a window
        // fed).  Kept when the request ends (`cached`), so the next turn of that conversation continues from it
        // instead of reading its history again (see `slot_source` in the request path).
        std::vector<int32_t> ids;
        bool cached = false;           ///< idle, and its sessions still hold `ids`
        double idle_busy = 0;          ///< the busy clock (busy_now) when it last became idle holding `ids`
        double park_noted = -1;        ///< the idle_busy whose stay in VRAM for want of RAM was logged
        SpillNote spilled;             ///< its write to the disk tier while the engine was idle
        Clock::time_point idle_wall{}; ///< the wall clock when it last became idle (idle_expired)
        uint64_t adapter = 0;          ///< the adapter `ids` were read with (0 for decode-only: prompt & checkpoints stay neutral)
        uint64_t decode_adapter = 0;   ///< active decode adapter when decode_only is true (0 otherwise)
        bool decode_only = false;      ///< prompt/checkpoints stay on base; decode_adapter steers decode only
        std::optional<ConvCheckpoint> neutral_snap;   ///< neutral prompt snapshot at n - 1 restored when slot ends
        uint64_t active_adapter() const { return decode_only ? decode_adapter : adapter; }
        std::vector<ImgKey> imgs;      ///< the pictures in `ids`: a later request reuses them only with the same ones
        // the checkpoint its prompt read took at the last turn boundary (the history before the new turn's header): a
        // client's next turn renders the history again without this reply's thinking, so it matches the slot's
        // tokens only up to there - the slot's K/V up to it plus this state continue from it
        std::vector<ConvCheckpoint> checks;
        // a prompt read that gave way to a waiting request (BYIELD): `ids` is the part read so far, and the same
        // request continues from it (the read goes on with the same chunks; `begin`: the token it had started at;
        // `chunk`: the chunk of a read beside decoding slots, whose rest is read beside them in it, else 0)
        bool partial = false;
        int64_t partial_begin = 0, partial_chunk = 0;
        int64_t partial_parted = 0;   ///< its Request::parted_at: the conversation it changes is no longer held when it goes on
        // A resumable partition belongs to the exact prompt, including the image rows behind its pad tokens.
        std::vector<int32_t> partial_prompt;
        std::vector<ImgKey> partial_imgs;
        uint64_t partial_owner = 0;   ///< the held prompt of the request that goes on from it (0: none named)
        /// The read no longer waits for its request: `ids` stay as the slot's conversation.
        void end_partial() {
            partial = false;
            partial_begin = partial_chunk = partial_parted = 0;
            partial_prompt.clear();
            partial_imgs.clear();
            partial_owner = 0;
        }
        // the request's grammar (the batch windows' form of the solo loop's `gguard`): the window's kept picks are
        // scanned, the first refused one is resampled under the mask, and the segment ends there
        std::unique_ptr<basalt::program::grammar::Guard> guard;
        int64_t grammar_resamples = 0;
        basalt::program::ScriptGuard script_guard{};
        basalt::program::DriftGuard drift_guard{};
        std::vector<float> bias;
        int lp_top = -1;   ///< the request's logprobs=K: a BP line ahead of the BT line for every kept pick (-1: off)
        // the drafter's side of the slot: the drafts its session left for the slot's next window and their chances, its
        // prompt-lookup history and last proposal
        int32_t dr[basalt::spec::DraftPolicy::kMaxT] = {};
        float dprob[basalt::spec::DraftPolicy::kMaxT] = {};
        int n_dr = 0;
        int n_dr_own = 0;   ///< the leading drafts of `dr` that are the drafter's own (the rest: lookup rows added to them)
        std::unique_ptr<basalt::spec::SuffixDrafter> sfx;
        basalt::spec::DraftPolicy::LookupTrust lookup_trust;   ///< what this request's lookup windows earned (each starts anew)
        basalt::spec::SeriesWatch series_watch;                ///< the series its last window did not take
        std::vector<int32_t> sbuf;   // a copy proposal can be wider than the neural drafts
        bool drafter_ran = false;   ///< the drafter ran after the slot's last window (DraftPolicy::observe_round)
        int pen_n = 0;                 ///< the request's penalty window (penalty_last_n; 0: no penalties)
        int64_t windows = 0;   ///< the request's windows in this slot, for BDONE
        double gain = 0;       ///< a running mean of the tokens they gave (CopyTurns)
        int64_t solo_windows = 0;   ///< consecutive windows with no other active slot
        int64_t drafts_accepted = 0, drafts_offered = 0;   ///< the request's draft tokens, for BDONE
        // the request's part before the slot, for the summary line its end prints (as a solo request's): the prompt clause,
        // the decode time, drafts and expert lookups of its first window
        std::string sum_prompt;
        double sum_ms = 0;
        int64_t sum_drafts_accepted = 0, sum_drafts_offered = 0, sum_hits = 0, sum_lookups = 0, sum_offloaded = 0;
        // a short prompt the slot reads in its windows (Request::defer_read): the prompt tokens after `x`, fed as forced
        // rows, and the position of the turn checkpoint in that read (-1: none)
        std::vector<int32_t> pend;
        int64_t pend_check = -1;
        bool pend_anchor = false;   ///< that turn checkpoint becomes the chain's anchor (ConversationCheckpoint::anchor)
        bool pend_limit = false;    ///< keep folded shared-prefix tail groups within round_rows(1)
        // the decode gap warnings (decode_gaps.hpp): the gap from this slot's previous emit.  Admission does
        // `sl = BSlot{}`, which resets these: the first window after admission is never judged
        bool gap_armed = false;
        Clock::time_point last_emit{};
        double idle0 = 0, between0 = 0;
        double work0 = 0, off0 = 0, emit0 = 0;   // gap_work_ms / gap_offload_ms / gap_emit_ms at the slot's previous emit
        // preempted: the KV pool ran short, so the slot's cells and running state went to RAM (`swap`, its `p` cells;
        // `swap_state`, the state's head then its regions) and its pool pages back. It resumes, oldest first, once the pool
        // backs it again.
        bool swapped = false;
        std::vector<basalt::core::ConversationKv> swap;
        std::vector<uint8_t> swap_state;
    };
    std::vector<BSlot> bs{};
    int last_round_rows = 0;   ///< the rows the last batch round ran (a prompt read beside takes the step budget's rest)
    bool lone_round = false;   ///< the round runs one slot: its window and drafts as the solo loop takes them
    /// The cells of a lone slot's wider window (ModelSession::lone_window) are backed for this round: set by the runtime
    /// that backs the slots' windows before the round, and false where none does.
    bool lone_wide = false;
    /// The rows a slot's window may hold this round: a lone slot's own width where its model has one (lone_window) and
    /// its cells are backed, else the width every round's room is asked for.
    int slot_most(const basalt::model::ModelSession& s) const { return lone_round && lone_wide ? s.lone_window() : s.max_window(); }
    /// The rows a lookup proposal behind a match of `match` tokens may fill in a window of `most`: a lone slot's window
    /// past its share of a batch window (lone_window) is for text the conversation already holds, so only a long match
    /// (the draft policy's top class) takes that width; a short one (a repeated name, a line of an example) keeps the
    /// width it always had, where a miss costs what it always did.
    static constexpr int kLoneWideMatch = 24;
    int lone_lookup_room(const basalt::model::ModelSession& s, int most, int match) const {
        const int seg = s.max_window();
        return most > seg && match < kLoneWideMatch ? std::max(seg, 2) : most;
    }
    /// The rows a series may fill in a window of `most`: all of them, but where a miss reads from the disk (wide_misses_read_disk)
    /// a request's series start at the width of a short copy and widen once they have held.
    int series_room(const basalt::model::ModelSession& s, int most, const basalt::spec::DraftPolicy::LookupTrust& trust) const {
        return s.wide_misses_read_disk() && !basalt::spec::DraftPolicy::series_held(trust) ? lone_lookup_room(s, most, 0) : most;
    }
    // ---- the slots: the slots' rounds (batch_round.cpp), the same for every model
    /// The session slot `b` decodes in.
    virtual basalt::model::ModelSession& slot_session(int b) = 0;
    /// Slot `b`'s running state at its position, as its conversation's turn checkpoint (a prompt it read in its windows):
    /// the slot keeps it, its shortest one and its turn end before it, as an admission leaves them
    /// (select_slot_checkpoints).
    bool slot_turn_checkpoint(int b);
    /// False while active slot `b` sits out the next round (its model cannot run its window yet); it keeps its place.
    virtual bool slot_ready(int b) { (void) b; return true; }
    /// One window of every ready active slot: the windows share batch_rows() rows, each group runs as one batch
    /// (decode_batch) or a lone window (decode_window), then every slot takes its tokens and drafts its next window.
    bool batch_round();
    /// True while active slot `b` is currently executing card-1 stage 1 in the split-pipeline worker thread.
    bool pipeline_slot_inflight(int b) const;
    /// Completes any in-flight card-1 stage-1 microbatch (accept, kept, draft, emit) before control boundaries.
    bool drain_split_pipeline();
    /// Drains and joins the background split-pipeline worker thread (shutdown / teardown).
    void stop_split_pipeline();
    struct SplitPipe;
    struct SplitPipeDeleter {
        void operator()(SplitPipe* p) const;
    };
    std::unique_ptr<SplitPipe, SplitPipeDeleter> split_pipe_{};
    /// The batch windows' draft policy, which the runtime sets up (one for all slots; what lookup is worth is the slot's
    /// own, BSlot::lookup_trust), and each slot's sampling (slot_set_sampling).
    std::optional<basalt::spec::DraftPolicy> bpolicy{};
    int64_t gp_rounds_ = 0;
    GroupPolicy gpolicy{};   ///< how a round's windows are cut into groups, from the windows' measured cost
    SpecPolicy spolicy{};    ///< whether a round's slots draft, from the rounds' measured tokens a ms
    int64_t dc_rounds_ = 0;
    DraftCost dcost{};       ///< a round's draft rows priced from the windows' calibrated cost model
    CopyTurns copy_turns{};  ///< the rounds the slots that copy text sit out while others write
    std::vector<basalt::kernels::SamplerParams> slot_sampling{};
    void slot_window_begin(int b, SlotWin& w, int limit);
    bool slot_window_finish(int b, SlotWin& w);
    bool slot_window_accept(int b, SlotWin& w);
    /// The window's tokens written to the client (a no-op for a slot reading its prompt, or once written): called ahead of the
    /// drafts' read so the write overlaps a drafter still running on the GPU; slot_window_end writes it otherwise.
    void slot_window_emit(int b, SlotWin& w);
    bool slot_window_end(int b, SlotWin& w);
    /// Active slot `b`'s request ends with finish `fin` (BDONE); the slot keeps its conversation for the next turn.
    void end_slot(int b, const char* fin);
    void keep_swapped(int b);
    /// Idle slot `b` keeps no conversation: its bookkeeping goes and its cells go back to the KV pool.
    void drop_slot(int b);
    /// At a request's end (no request works in a slot): an idle slot that keeps no conversation backs no KV. Every slot that
    /// is not running, not cached and (slot 0, the solo session) holds neither a live conversation nor checkpoints is
    /// dropped. Only conversations leave VRAM when the pool is short (pool_back), so cells that nothing keeps would hold
    /// the pool for good, whichever way the request ended (finished, cancelled, refused, its restore failed).
    void release_unheld_slots();
    /// The decode expert cache hit rate line of a request's summary.
    static void log_expert_counts(int64_t hits, int64_t lookups, int64_t offloaded);
    static void log_grammar_counts(const basalt::program::grammar::Guard& g, int64_t resamples);
    // ---- idle conversations out of VRAM.  An idle conversation (a cached batch slot's, or the solo session's while
    // no request works there) keeps its KV in VRAM until the work beside it has run kParkAfterBusy seconds: the
    // expert-cache slots its cells hold have then cost that work about what moving it out and back costs, both
    // in proportion to its tokens.  From then on, the VRAM a session is short of comes from it before the expert
    // cache's slots, and an idle engine moves it out to regrow the cache.  It goes to the RAM tier outside its
    // budget when RAM admits it, else it stays only on the disk tier when that holds it, else in VRAM; its next
    // turn reads it back like any parked conversation.  Before a prompt is refused for want of VRAM, any idle
    // conversation goes.
    static constexpr double kParkAfterBusy = 15.0;
    /// Whether an idle conversation leaves VRAM for the experts now: once the work beside it has run kParkAfterBusy
    /// seconds (`idle_for`), or at once when the experts a grow would move off the card (`room_wanted` bytes) would
    /// take more than half of the RAM they have to go to (`ram_spare`: the RAM free above the guard's floor;
    /// `ram_known` false: no reading, the grace holds). Inside the grace the experts give the room, which costs the
    /// work beside it a few slots. Past half of that RAM it leaves too little for a read's buffers and the tiers'
    /// own steps, and ends in the RAM guard slowing and stopping requests and closing both tiers (measured: 7.7 GiB
    /// of experts into 5.0 GiB), which costs more than a move to a tier.
    static constexpr bool idle_yields(double idle_for, uint64_t room_wanted, uint64_t ram_spare, bool ram_known) {
        return idle_for >= kParkAfterBusy || experts_lack_ram(room_wanted, ram_spare, ram_known);
    }
    /// That test alone: the experts a grow would move off the card would take more than half of the RAM free above
    /// the guard's floor (never without a reading of RAM). While it holds, an idle conversation that neither RAM nor
    /// the disk tier keeps goes too (pool_yield drops it, as a server of one slot does when another request takes the
    /// slot): its next turn reads it again, which costs its read; keeping it costs the RAM guard stopping the request
    /// that needs the room and those after it.
    static constexpr bool experts_lack_ram(uint64_t room_wanted, uint64_t ram_spare, bool ram_known) {
        return ram_known && room_wanted > ram_spare / 2;
    }
    static constexpr int kIdleRoomMs = 500;        // how often a quiet engine asks the model for memory it can give back (yield_idle)
    static constexpr int kExpireCheckMs = 30000;   // how often a quiet engine looks for expired conversations
    /// the solo session's conversation while a request works in another slot (that request's, moved out of `live`)
    struct SoloBook {
        std::vector<int32_t> live;
        std::vector<ImgKey> live_imgs;
        bool live_ok = false;
        uint64_t adapter = 0;
        std::vector<ConvCheckpoint> checks;
    };
    SoloBook* solo_out{};
    /// Clears the solo session's bookkeeping (or its stashed SoloBook while an in-slot request works on slot > 0).
    /// Must be called whenever slot 0's KV cells are trimmed to 0 / evicted so no stale checkpoints survive in `checks`.
    void clear_solo_book() {
        shed_park_pool();
        if (solo_out != nullptr) {
            solo_out->live.clear();
            solo_out->live_imgs.clear();
            solo_out->live_ok = false;
            solo_out->checks.clear();
        } else {
            live.clear();
            live_imgs.clear();
            live_ok = false;
            checks.clear();
        }
    }
    /// Whether the solo session holds an idle conversation of its own (a request in slot 0 that ended at its admission left it).
    bool solo_keeps_idle() const {
        return slot0_solo() && live_ok && !live.empty() && !bs.empty() && !bs[0].cached && !bs[0].active;
    }
    std::vector<ConvCheckpoint>& solo_checks() { return solo_out != nullptr ? solo_out->checks : checks; }
    uint64_t solo_adapter() const { return solo_out != nullptr ? solo_out->adapter : adapter_cached; }
    bool solo_busy{};                    ///< a request reads or decodes in the solo session
    double solo_idle_busy{};             ///< the busy clock when the solo conversation last became idle
    double solo_park_noted = -1;         ///< as BSlot::park_noted
    SpillNote solo_spilled;              ///< as BSlot::spilled
    Clock::time_point solo_idle_wall{};  ///< as BSlot::idle_wall
    /// Wall seconds idle conversation `b` (a batch slot, -1: the solo session's) has had no turn (idle_expiry.hpp).
    double idle_wall_s(int b) const { return idle_wall_seconds(b >= 0 ? bs[(size_t) b].idle_wall : solo_idle_wall, Clock::now()); }
    bool idle_expired(int b) const {
        return idle_expired_at(b >= 0 ? bs[(size_t) b].idle_wall : solo_idle_wall, Clock::now(), o.conversation_idle_seconds);
    }
    /// RAM stayed below the guard's floor through a whole admission wait: low is where it sits, not another program's
    /// peak, so the next requests start without waiting until the guard reads it back above the floor
    bool ram_low_steady{};
    int park_keep = -1;                  ///< the slot whose conversation the request being admitted continues
    // the busy clock: seconds some request or batch slot ran (dispatch counts them)
    double busy_s{};
    Clock::time_point busy_from{};
    bool busy_on{};
    double busy_now() const {
        return busy_s + (busy_on ? std::chrono::duration<double>(Clock::now() - busy_from).count() : 0.0);
    }
    /// A SLEEP was answered and no WAKE or request has come since: the server may have the driver hold the process's
    /// GPU state in host memory (sleep_order.hpp), so the idle engine starts nothing that calls the GPU.
    bool asleep{};
    bool stay_awake_enabled{};
    basalt::platform::StayAwake stay_awake{};
    void init_stay_awake() {
        stay_awake_enabled = basalt::core::current_device_integrated() && basalt::platform::gpu_memory_pages() &&
                             basalt::platform::StayAwake::supported();
        sync_stay_awake();
    }
    // the decisions live in stay_awake_sync.hpp over the steps above, so they can be tested without an engine
    void set_asleep(bool next) {
        StayAwakeSyncSteps steps{stay_awake_enabled, asleep, stay_awake};
        serve::set_asleep(steps, next);
    }
    void sync_stay_awake() {
        StayAwakeSyncSteps steps{stay_awake_enabled, asleep, stay_awake};
        serve::sync_stay_awake(steps);
    }
    int admit_slot{};
    int solo_slot{};
    long long admit_max_new{};
    // The cells admit_room() backed for the request (n + cap): a respell may grow the prompt not past them, the
    // read writes K/V up to its length and backs nothing of its own.
    long long admit_backed{};
    // BGEN ... more=1: the server has another request waiting for admission, so the next round waits for its lines
    // (up to kAdmitHoldMs) instead of running between the two admissions
    bool admit_hold{};
    static constexpr int kAdmitHoldMs = 20;
    // a slot's conversation held in RAM (`hold_slot`) while its KV cells back the request that continues it, when the
    // two do not fit side by side; copy_from_slot restores from it
    struct SlotHeld {
        int b = -1;
        std::vector<basalt::core::ConversationCheckpoint> ck;
        std::vector<std::vector<basalt::core::ConversationKv>> kv;
    };
    SlotHeld slot_held{};
    std::vector<ImgKey> imgs_below(const std::vector<ImgKey>& all, int64_t L);
    bool next_line(std::string& out);
    std::vector<int64_t> cur{};
    int next_line_within(std::string& out, int ms);
    bool halted();
    bool ram_stopped() {
        std::lock_guard<std::mutex> lock(ram_stop_mu);
        return !ram_stop_reason.empty();
    }
    bool batch_on();
    bool try_next_line(std::string& out);
};

}  // namespace basalt::program::serve
