// src/program/serve/protocol.cpp - protocol operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/protocol.hpp"
#include "input_reader.hpp"
#include "state.hpp"
#include "basalt_git.h"
#include "basalt_version.h"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::program::serve {

// ---- what the watchdog prints before it stops a stalled engine
// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in
std::string stage_text() {
    const basalt::core::Progress& p = basalt::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

// the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): many threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    const basalt::platform::ThreadWaits w = basalt::platform::threads_in_disk_wait();
    if (w.threads == 0) return;
    std::string list;
    for (const auto& [name, n] : w.where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", w.waiting, w.threads, list.c_str(),
                 w.waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (--ple-io ram), or a drive too slow for the reads asked of it" : "");
}

void stall_report(std::FILE* f, uint64_t layers_during) {
    basalt::core::Progress& p = basalt::core::progress();
    std::fprintf(f, "basalt serve: error: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", BASALT_VERSION, stage_text().c_str(),
                 (long long) ((basalt::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = basalt::core::diag_pool_fn().load()) fn(f);
        if (auto fn = basalt::core::diag_verify_fn().load()) fn(f);
        disk_wait_threads(f);
        const auto m = basalt::platform::process_memory();
        std::fputs(m.stall_line().c_str(), f);
        std::fflush(f);
    }
}

// the recorder's last look at an engine that is ending (a stall the watchdog found, or any other abrupt exit):
// the recorder's own thread writes the file, so this works while the command thread is stuck.  Bounded: it must
// never keep the engine from ending.  Nothing on stdout.  `why` names the dump and the log line ("stall", "error").
void last_look_dump(const char* why) {
    auto& rec = basalt::core::trace::Recorder::get();
    if (!rec.running()) return;   // no recorder running: nothing to ask for
    int slices = 100;   // 20 ms slices: the asking and the waiting together stay within 2 s
    uint64_t ticket = 0;
    while (slices > 0 && (ticket = rec.request_dump(why)) == 0) {   // refused while a dump is being written:
        if (!rec.running()) break;                                  // ask again every 20 ms; a recorder that
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); // ended is not asked for again
        --slices;
    }
    if (ticket == 0) {
        basalt::log::error("basalt serve", "no %s dump: the recorder refused one", why);
        return;
    }
    std::string path, err;
    for (int i = 0; i < slices; ++i) {   // 20 ms polls, what is left of the 2 s
        const auto st = rec.take_result(ticket, path, err);
        if (st == basalt::core::trace::DumpState::done) {
            if (err.empty()) basalt::log::error("basalt serve", "%s dump %s", why, path.c_str());
            else basalt::log::error("basalt serve", "%s dump failed: %s", why, err.c_str());
            return;
        }
        if (st == basalt::core::trace::DumpState::gone) {
            basalt::log::error("basalt serve", "no %s dump: its result is gone", why);
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    basalt::log::error("basalt serve", "no %s dump: still being written after 2 s", why);
}

void Runtime::report_conversations(long long restored, double restored_ms) {
    if (!conversations) return;
    report_park_pool();
    // The disk tier's figures ride along, under their own names: a write or a read that went to disk is not the RAM
    // tier's, and a counter that mixes them cannot tell a tier that is working from one that is refused.
    basalt::protocol::DiskFigures df;
    const basalt::protocol::DiskFigures* disk_figures = nullptr;
    if (disk.enabled()) {
        const auto st = disk.stats();
        df.files = st.files;
        df.bytes = st.bytes;
        df.counted = st.counted;
        df.budget = st.budget;
        df.written = st.written;
        df.written_bytes = st.written_bytes;
        df.whole_bytes = st.whole_bytes;
        df.read_bytes = st.read_bytes;
        df.restored = st.restored;
        df.evicted = st.evicted;
        df.dropped = st.dropped;
        df.streamed = st.streamed;
        df.streamed_bytes = st.streamed_bytes;
        df.kv_in_files = st.kv_in_files;
        df.refused_budget = st.refused_budget;
        df.refused_volume = st.refused_volume;
        df.refused_queue = st.refused_queue;
        disk_figures = &df;
    }
    basalt::protocol::emit_text(basalt::protocol::conversation_line(conversations->size(), conversations->bytes(),
                                                                    conversations->retained_bytes(),
                                                                    conversations->evictions(), conversations->dropped(),
                                                                    parking_refusals.total(),
                                                                    restored, restored_ms, disk_figures,
                                                                    (long long) (conversations->locked_bytes() >> 20),
                                                                    (long long) (conversations->lock_skipped_bytes() >> 20), &park_figures));
}

bool Runtime::capture_admit(uint64_t need, basalt::core::ConversationFloor floor, basalt::core::Admission* verdict) {
    uint64_t guard_avail = 0, sample_guard_floor = 0;
    const bool guard_ok =
        basalt::platform::ram_guard_level(&guard_avail, &sample_guard_floor) == basalt::platform::RamLevel::Ok;
    uint64_t eff_guard_floor = sample_guard_floor;
    if (eff_guard_floor == 0) (void) basalt::platform::ram_guard_level(nullptr, &eff_guard_floor);
    // (what checkpoints and the image encoder may still take stays free)
    const auto judge = [&] {
        return basalt::core::host_admission(guard_ok, eff_guard_floor, host_memory(), need, floor, basalt::platform::promised_ram());
    };
    basalt::core::Admission a = judge();
    // Device memory that is lent only while nobody wants it is charged to RAM plus page file too: it goes before a
    // conversation is refused or another one dropped.
    if (!a && a.commit && basalt::core::lent_memory_covers(a.need + a.floor, a.available)) a = judge();
    if (verdict) *verdict = a;
    return (bool) a;
}

bool Runtime::capture_admit_shedding(uint64_t need, basalt::core::ConversationFloor floor, basalt::core::Admission* verdict) {
    basalt::core::Admission why;
    if (capture_admit(need, floor, &why)) return true;
    if (!conversations || why.check == basalt::core::AdmitCheck::NoTelemetry) {
        if (verdict) *verdict = why;
        return false;
    }
    (void) shed_park_pool();
    (void) conversations->take_freed();
    basalt::platform::release_free_heap();
    if (capture_admit(need, floor, &why)) return true;
    // Physical-pressure eviction can also drop idle slots, but never the retained reuse buffers.
    if (!why.may_admit_after_reclaim(conversations->evictable_bytes())) {
        if (verdict) *verdict = why;
        return false;
    }
    size_t handed = 0;
    const size_t shed = conversations->evict_until_fits(
        [&] {
            (void) conversations->take_freed();
            basalt::platform::release_free_heap();
            return capture_admit(need, floor);
        },
        [&] {
            // spilling keeps an evicted park in RAM until the disk tier takes it, and only the RAM guard drains that
            // queue otherwise: this gate hands the parks over itself, or the shed frees nothing
            handed += hand_spilled();
        });
    if (shed)
        basalt::log::info("basalt serve", "conversation cache: RAM admission short, shed %zu parked conversation%s (%zu handed to the disk tier) and retried (need %zu MiB plus %llu MiB floor)",
                          shed, shed == 1 ? "" : "s", handed, (size_t) (need >> 20), (unsigned long long) (why.floor >> 20));
    return capture_admit(need, floor, verdict);
}

size_t Runtime::hand_spilled() {
    size_t handed = 0;
    for (auto& sc : conversations->take_spilled())
        (void) basalt::platform::with_host_memory([&] {   // (one refused does not take the others along)
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.adapter) &&
                disk.put(std::move(sc), disk_queue_cap()))
                ++handed;
        });
    return handed;
}

Runtime::Kept Runtime::keep_image(basalt::core::SavedConversation&& image) {
    Kept kept = Kept::No;
    if (image.from_slot) {
        conversations->put_slot(std::move(image), std::max<size_t>(bs.size(), 1));   // (what it refuses is spilled)
        kept = Kept::Ram;
    } else if (conversations->put(std::move(image))) {
        kept = Kept::Ram;
    } else if (disk.enabled()) {   // (an image the RAM tier refuses is left as it was)
        const uint64_t bytes = image.bytes();
        const bool long_enough = (int64_t) image.live.ids.size() >= disk_min_floor();
        if (long_enough && (disk_has(image.live.ids, image.live.imgs, image.checkpoints, image.adapter) ||
                            (disk.fits(bytes, disk_queue_cap()) && disk.put(std::move(image), disk_queue_cap()))))
            kept = Kept::Disk;
    }
    hand_spilled();
    return kept;
}

basalt::core::ConversationFloor Runtime::untiered_park_floor() const {
    return basalt::core::ConversationFloor::combine(
        basalt::core::ConversationFloor::exact((uint64_t) o.conversation_cache_min_free_mib << 20),
        basalt::core::ConversationFloor::from_reserve(basalt::platform::ram_reserve()));
}

basalt::core::ConversationFloor Runtime::guard_park_floor() const {
    return basalt::core::ConversationFloor::from_reserve(
        std::max<uint64_t>(guard_floor, basalt::platform::ram_reserve()));
}

size_t Runtime::park_recycle_limit(std::optional<size_t> full_segments) {
    basalt::core::Admission room;
    if (!capture_admit(0, untiered_park_floor(), &room)) return 0;
    const size_t headroom = (size_t) (room.available - room.floor);
    return full_segments ? std::min(headroom, *full_segments * basalt::core::ConversationBuffer::segment_bytes)
                         : headroom;
}

void Runtime::refuse_parking(const basalt::core::Admission& why, const char* what, size_t tokens, uint64_t snapshot_bytes) {
    park_figures.note(why);
    if (parking_refusals.refused()) {
        const bool ram = conversations && conversations->enabled();
        basalt::log::warn("basalt serve", "conversation cache: %s refused for %zu tokens (snapshot %llu MiB): %s; %s closed "
                          "until free RAM recovers", what, tokens,
                          (unsigned long long) (snapshot_bytes >> 20), basalt::core::conversation_refusal(why).c_str(),
                          ram && disk.enabled() ? "both tiers (RAM and disk)" : disk.enabled() ? "the disk tier" : "the RAM tier");
    }
    report_conversations();
}

void Runtime::parking_admitted() {
    if (const uint64_t n = parking_refusals.admitted())
        basalt::log::info("basalt serve", "conversation cache: RAM admission open again: %llu refusal%s while it was closed, "
                          "%llu since startup", (unsigned long long) n, n == 1 ? "" : "s",
                          (unsigned long long) parking_refusals.total());
}

bool Runtime::admit_parking(uint64_t need, basalt::core::ConversationFloor floor, const char* what, size_t tokens,
                            uint64_t snapshot_bytes, bool shed) {
    basalt::core::Admission a;
    if ((shed ? capture_admit_shedding(need, floor, &a) : capture_admit(need, floor, &a))) {
        parking_admitted();
        return true;
    }
    refuse_parking(a, what, tokens, snapshot_bytes);
    return false;
}

void Runtime::pop_front_locked(std::string& out) {
    out = std::move(in_lines.front());
    in_lines.pop_front();
    if (!in_seqs.empty()) {
        const uint64_t seq = in_seqs.front();
        in_seqs.pop_front();
        if (seq == kClearStopSeq) active_cmd_seq_ = 0;
        else if (seq > 0) active_cmd_seq_ = seq;
    }
}

bool Runtime::next_line(std::string& out) {
    const Clock::time_point t0 = Clock::now();
    std::unique_lock<std::mutex> lk(in_mu);
    in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
    gap_idle_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();   // idle (decode_gaps.hpp)
    if (in_lines.empty()) return false;
    pop_front_locked(out);
    return true;
}

// the same, waiting at most `ms`: 1 a line, 0 none came, -1 the input ended
int Runtime::next_line_within(std::string& out, int ms) {
    const Clock::time_point t0 = Clock::now();
    std::unique_lock<std::mutex> lk(in_mu);
    const bool came = in_cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return !in_lines.empty() || in_eof; });
    gap_idle_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();   // idle (decode_gaps.hpp)
    if (!came) return 0;
    if (in_lines.empty()) return -1;
    pop_front_locked(out);
    return 1;
}

bool Runtime::halted() {
    if (stop_requested()) return true;
    if (basalt::platform::ram_guard_level() != basalt::platform::RamLevel::Critical) return false;
    std::lock_guard<std::mutex> lock(ram_stop_mu);
    if (!ram_stop_reason.empty()) return true;
    uint64_t avail = 0, floor = 0;
    bool cgroup = false, commit = false;
    basalt::platform::MemoryStalls stalls;
    if (basalt::platform::ram_guard_level(&avail, &floor, &stalls, &cgroup, &commit) != basalt::platform::RamLevel::Critical) return false;
    if (commit) {
        ram_stop_reason = basalt::platform::commit_exhausted_message(": request stopped");
        return true;
    }
    const basalt::platform::ProcessMemory pm = basalt::platform::process_memory();
    const uint64_t footprint = (uint64_t) pm.footprint_mib << 20;
    const uint64_t cache = (uint64_t) pm.file_cache_mib << 20;
    const uint64_t rss = (uint64_t) pm.rss_mib << 20;
    // Pages of the pack's mapped view grow the working set and its buffered reads grow the system file cache; neither
    // shows in the private commit, so the larger of the two process growths plus the cache growth counts as ours.
    const uint64_t priv_grew = ready_footprint > 0 && footprint > ready_footprint ? footprint - ready_footprint : 0;
    const uint64_t rss_grew = ready_rss > 0 && rss > ready_rss ? rss - ready_rss : 0;
    const uint64_t own = std::max(priv_grew, rss_grew) + (cache > ready_file_cache ? cache - ready_file_cache : 0);
    const uint64_t ready_base = cgroup ? ready_cgroup_avail : ready_avail;
    const uint64_t drop = ready_base > avail ? ready_base - avail : 0;
    ram_stop_reason = basalt::platform::ram_stop_message(avail, floor, basalt::platform::ram_hard_floor(floor),
                                                         stalls, drop > own ? drop - own : 0, own);
    return true;
}

bool Runtime::try_next_line(std::string& out) {
    std::lock_guard<std::mutex> lk(in_mu);
    if (in_lines.empty()) return false;
    pop_front_locked(out);
    return true;
}

void Runtime::hand_over(std::string&& to_main) {
    const bool stoppable =
        to_main.rfind("ENC ", 0) == 0 || to_main.rfind("ENCM ", 0) == 0 || to_main.rfind("ENCV ", 0) == 0 ||
        to_main.rfind("GEN ", 0) == 0 || to_main.rfind("GENI ", 0) == 0 || to_main.rfind("SGEN ", 0) == 0 ||
        to_main == kRefusedRun;
    const bool clears_stop = to_main.rfind("BGEN ", 0) == 0;
    while (!basalt::platform::with_host_memory([&] {
        std::lock_guard<std::mutex> lk(in_mu);
        const uint64_t seq = stoppable ? (in_seq_next_ + 1) : clears_stop ? kClearStopSeq : uint64_t{0};
        in_seqs.push_back(seq);
        try {
            in_lines.push_back(std::move(to_main));   // (refused, it leaves the line as it was)
        } catch (...) {
            in_seqs.pop_back();
            throw;
        }
        if (stoppable) ++in_seq_next_;
        in_cv.notify_one();
    })) {
        if (reader_stop_.load()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

int Runtime::init_protocol() {

    text_tokenizer_note = "this pack has no tokenizer tables this engine can read";
    {
        std::vector<uint8_t> vj, mj, tj, cj;
        std::string terr;
        if (basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, terr) &&
            basalt::core::read_range(model_file.range("tokenizer/merges.txt"), mj, terr) &&
            basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, terr) &&
            basalt::core::read_range(model_file.range("tokenizer/tokenizer.json"), cj, terr) &&
            [&] {   // the pre-tokenizer the pack's tokenizer.json names (the adapter's first one when it lists none)
                const std::string_view json((const char*) cj.data(), cj.size());
                auto named = [&](const basalt::model::ModelAdapter::PreTokenizer& p) {
                    return json.find("\"pre\": \"" + std::string(p.name) + "\"") != std::string_view::npos;
                };
                for (const auto& p : pres_)
                    if (named(p)) { pre_ = p; return true; }
                return named(pre_);
            }()) {
            text_tokenizer.set_pretokenize(pre_.split);
            text_tokenizer.set_ignore_merges(pre_.ignore_merges);
            text_tokenizer.set_sentencepiece(pre_.sentencepiece);
            if (text_tokenizer.load(std::string_view((const char*) vj.data(), vj.size()),
                                    std::string_view((const char*) mj.data(), mj.size()),
                                    std::string_view((const char*) tj.data(), tj.size()), terr))
                text_tokenizer_note.clear();
            else
                text_tokenizer_note = terr;
        }
    }

    gent_seq = 0;
    stop_req.store(false);
    stdin_lost.store(false);   // set once at EOF: the peer is gone, so no request keeps running
    stop_seq_.store(0);
    in_seq_next_ = 0;
    active_cmd_seq_ = 0;
    in_seqs.clear();

    in_eof = false;
    // Places for the lines on their way to the main loop, so that handing one over needs no memory: the queue keeps the
    // places of the lines taken out of it where a block holds one line (MSVC). hand_over waits for one otherwise.
    for (int i = 0; i < kLinesReady; ++i) { in_lines.emplace_back(); in_seqs.emplace_back(0); }
    for (int i = 0; i < kLinesReady; ++i) { in_lines.pop_back(); in_seqs.pop_back(); }
    {   // the first word a process takes out of a string stream sets up its locale, which ends the process when refused
        std::istringstream first("0");
        std::string word;
        first >> word;
    }
    // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
    // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
    reader_stop_.store(false);
    const auto read_input = [this] {
        // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for
        // stdin's lock, which getline holds while it waits for input - an engine ending on an error (every
        // std::exit) would hang in exit(), and the server would wait for it forever
        // The bytes are waited for in slices so that the runtime's end stops this thread before its state goes.
        // A command the host has no memory for is answered with that, and the next one is read (input_reader.hpp).
        using Got = InputReader::Got;
        InputReader input([&](char* to, size_t n) -> std::ptrdiff_t {
            while (!basalt::platform::pipe_wait_readable(0, 100))
                if (reader_stop_.load()) return -2;
            return (std::ptrdiff_t) basalt::platform::pipe_read(0, to, n);
        });
        // PROMPT <nbytes> [plain=a:b,...] [cut=c,...] + nbytes of text: the same, held by handle and answered at once
        // "PROMPT <handle> <n>" (or "PROMPT ERR <why>"); the main loop never sees it.  PROMPTI [img] <ids> likewise.
        // GENT/SGENT/BGENT <...> <max_new> [k=v ...] <nbytes> [plain=a:b,...] [cut=c,...] + nbytes of UTF-8: tokenize
        // here (`plain` byte spans are text; pre-tokenizing starts afresh at each `cut` byte offset) and hand the main
        // loop the matching GEN/SGEN/BGEN line, with "@<seq>" where the ids would be.
        auto run_text = [&](const std::string& head_line, const std::string& payload, std::string& line_out) {
            std::vector<std::string> tk;
            {
                std::istringstream is(head_line);
                for (std::string w; is >> w;) tk.push_back(w);
            }
            const size_t lead = text_lead(tk[0]);
            std::string head = tk[0] == "PROMPT" ? tk[0] : tk[0].substr(0, tk[0].size() - 1);
            std::string plain_text, cut_text;
            bool sp = true;   // sp=0: tokenize the payload as plain text (no special tokens; the raw-completion API)
            for (size_t i = 1; i < tk.size(); ++i) {
                if (i < lead) head += " " + tk[i];
                else if (tk[i].rfind("plain=", 0) == 0) plain_text = tk[i].substr(6);
                else if (tk[i].rfind("cut=", 0) == 0) cut_text = tk[i].substr(4);
                else if (tk[i] == "sp=0") sp = false;
                else if (tk[i].find('=') != std::string::npos) head += " " + tk[i];
            }
            if (!text_tokenizer_note.empty()) { line_out = "ERR_GENT " + text_tokenizer_note; return; }
            std::vector<basalt::program::Tokenizer::Span> spans;
            for (size_t p = 0; p < plain_text.size();) {
                char* e1 = nullptr;
                const unsigned long long a = std::strtoull(plain_text.c_str() + p, &e1, 10);
                if (*e1 != ':') break;
                char* e2 = nullptr;
                const unsigned long long b = std::strtoull(e1 + 1, &e2, 10);
                spans.push_back({(size_t) a, (size_t) b});
                p = (size_t) (e2 - plain_text.c_str());
                if (p < plain_text.size() && plain_text[p] == ',') ++p;
            }
            std::vector<size_t> cuts;
            for (size_t p = 0; p < cut_text.size();) {
                char* e = nullptr;
                const unsigned long long c = std::strtoull(cut_text.c_str() + p, &e, 10);
                if (e == cut_text.c_str() + p || (!cuts.empty() && c <= cuts.back()) || c > payload.size()) {
                    line_out = "ERR_GENT bad cut list: ascending byte offsets into the text";
                    return;
                }
                cuts.push_back((size_t) c);
                p = (size_t) (e - cut_text.c_str());
                if (p < cut_text.size() && cut_text[p] == ',') ++p;
            }
            std::vector<int32_t> tids;
            std::string terr;
            if (!text_tokenizer.encode(payload, sp, spans, cuts, tids, terr)) { line_out = "ERR_GENT tokenizer: " + terr; return; }
            if (tids.empty()) { line_out = "ERR_GENT empty prompt"; return; }
            if (tk[0] == "PROMPT") {
                const size_t n = tids.size();
                const uint64_t handle = hold_prompt({std::move(tids), false});
                std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);   // (the last: nothing here is refused after it)
                std::fflush(stdout);
                line_out.clear();
                return;
            }
            std::lock_guard<std::mutex> lk(gent_mu);
            const uint64_t seq = ++gent_seq;
            line_out = head + " @" + std::to_string(seq);
            gent_ids[seq] = std::move(tids);
            constexpr size_t kGentIdsMax = 256;
            while (gent_ids.size() > kGentIdsMax) gent_ids.erase(gent_ids.begin());   // cap unclaimed requests
        };
        const auto answer = [](std::string& line_out, const char* text) {   // `text`, or the refusal without memory for it
            if (!basalt::platform::with_host_memory([&] { line_out = text; })) line_out = kRefusedRun;
        };
        // The same with the text read behind the line, or dropped where it finds no memory.  False: the input ends inside it.
        auto take_text = [&](const std::string& head_line, std::string& line_out) -> bool {
            const long long nbytes = payload_bytes(head_line.c_str(), text_lead(head_line.substr(0, head_line.find(' '))));
            if (nbytes < 0 || nbytes > (1LL << 31)) {
                answer(line_out, "ERR_GENT bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...] [cut=c,...]");
                return true;
            }
            std::string payload;
            const Got got = input.bytes((size_t) nbytes, payload);
            if (got == Got::ended) { answer(line_out, "ERR_GENT the prompt text was cut short"); return false; }
            if (got == Got::refused || !basalt::platform::with_host_memory([&] { run_text(head_line, payload, line_out); })) {
                std::string().swap(payload);
                line_out = kRefusedRun;
            }
            return true;
        };
        // The answer to a command the host had no memory for, from whoever answers it.  False: where the next command begins
        // is not known.
        const auto refuse = [&](const std::string& name) {
            const bool text = text_lead(name) > 0;
            if (name.empty() || (text && input.refused_text() < 0)) return false;
            const bool more = !text || input.drop((size_t) input.refused_text());
            if (name == "PROMPT" || name == "PROMPTI" || name == "PHEAD") {
                std::printf("%s ERR %s\n", name == "PHEAD" ? "PHEAD" : "PROMPT", kHostRefused);
                std::fflush(stdout);
            } else {
                hand_over(kRefusedRun);
            }
            return more;
        };
        std::string l;
        for (Got got; (got = input.line(l)) != Got::ended;) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (got == Got::refused) {
                if (!refuse(l)) throw std::bad_alloc();
                continue;
            }
            if (l == "STOP") {
                std::lock_guard<std::mutex> lk(in_mu);
                stop_seq_.store(in_seq_next_, std::memory_order_release);
                continue;
            }
            if (l == "TRACE") {   // a flight-recorder dump on request: the recorder's ticket is taken here (its
                // calls are thread-safe), the one answer line comes from the command thread; a TRACE while one
                // is outstanding is dropped (the server sends one at a time).  The reader writes nothing.
                if (trace_state_.load() != 0) continue;
                auto& rec = basalt::core::trace::Recorder::get();
                if (!rec.running()) trace_state_.store(3);
                else if (const uint64_t t = rec.request_dump("command")) {
                    trace_ticket_.store(t);   // the ticket before state 1, so the command thread finds it
                    trace_state_.store(1);
                } else trace_state_.store(2);
            }
            if (l.rfind("PROMPTI", 0) == 0) {
                if (!basalt::platform::with_host_memory([&] { take_prompt_ids(l); })) (void) refuse("PROMPTI");
                continue;
            }
            if (l.rfind("PHEAD ", 0) == 0) {
                if (!basalt::platform::with_host_memory([&] { prompt_heads(l); })) (void) refuse("PHEAD");
                continue;
            }
            // (with slots a part read may wait for this prompt, whatever the main loop does; without, the line that runs the
            // prompt may still be queued ahead of this one, so it keeps its place)
            if (l.rfind("PFREE ", 0) == 0 && o.batch > 0) {
                if (!basalt::platform::with_host_memory([&] { prompt_free_input(l); }))
                    hand_over(std::move(l));   // (the main loop frees it then)
                continue;
            }
            if (l.rfind("GENT ", 0) == 0 || l.rfind("SGENT ", 0) == 0 || l.rfind("BGENT ", 0) == 0 ||
                l.rfind("PROMPT ", 0) == 0) {
                const bool prompt = l.rfind("PROMPT ", 0) == 0;
                std::string rewritten;
                const bool framed = take_text(l, rewritten);
                if (prompt && !rewritten.empty()) {   // refused: said at once, like the answer
                    std::printf("PROMPT ERR %s\n", rewritten == kRefusedRun ? kHostRefused
                                                   : rewritten.rfind("ERR_GENT ", 0) == 0 ? rewritten.c_str() + 9 : rewritten.c_str());
                    std::fflush(stdout);
                    rewritten.clear();
                }
                if (prompt) {
                    if (!framed) break;
                    continue;
                }
                l = std::move(rewritten);
                if (!framed) {   // the input ended inside the payload: report it
                    hand_over(std::move(l));
                    break;
                }
            }
            hand_over(std::move(l));
        }
    };
    reader_ = std::thread([this, read_input] {
        basalt::platform::ready_for_refusals();
        // An exception that leaves a thread aborts the process, and every reply that runs is lost with it.
        if (!basalt::platform::with_host_memory(read_input))
            basalt::log::error("basalt serve", "the engine cannot read its input any more: %s; it stops", kHostRefused);
        stdin_lost.store(true);
        stop_req.store(true);
        std::lock_guard<std::mutex> lk(in_mu);
        in_eof = true;
        in_cv.notify_one();
    });

    {
        std::lock_guard<std::mutex> lock(ram_stop_mu);
        ram_stop_reason.clear();
    }

    after_input_start();
    return 0;
}

// What is left once everything is allocated, which init_after_input calls after the start's last allocations: a GPU
// filled to the brim may not fail but page, and a page-in while the verify graph spins on a host flag stalls the request
// for good
void Runtime::note_free_vram() {
    size_t free_b = 0, total_b = 0;
    const cudaError_t e = basalt::core::gpu_mem_info(&free_b, &total_b);
    if (e != cudaSuccess) {
        basalt::log::warn("basalt", "could not measure free VRAM after loading (%s)", cudaGetErrorString(e));
        return;
    }
    const int64_t free_mib = (int64_t) (free_b >> 20);
    const int floor = vram_floor_mib();
    if (free_mib >= floor) {
        basalt::log::info("basalt serve", "%lld MiB of VRAM free with everything loaded", (long long) free_mib);
    } else {
        basalt::log::warn("basalt", "requests may stall with %lld MiB of VRAM free after loading (below the %d MiB floor). %s",
                          (long long) free_mib, floor, low_vram_advice(o.batch).c_str());
    }
}

int Runtime::announce() {
    print_info();
    {
        std::string ends;
        for (const int64_t id : o.eos_ids) ends += (ends.empty() ? "" : ",") + std::to_string((long long) id);
        std::printf("INFO eos_ids=%s\n", ends.c_str());
    }
    if (text_tokenizer_note.empty()) std::printf("INFO text_prompt=1\n");
    std::printf("INFO think_cap=2\n");   // think_cap= on a GEN line is honoured, 2: also its `e` (think_cap.hpp)
    {   // the build's commit, and the processors that share each L3 cache (the console's load per CCD)
        std::string l3;
        for (const std::vector<int>& g : basalt::platform::cpu_l3_groups()) {
            std::string part;
            for (size_t i = 0; i < g.size(); ++i) {
                size_t j = i;
                while (j + 1 < g.size() && g[j + 1] == g[j] + 1) ++j;
                part += (part.empty() ? "" : ",") + std::to_string(g[i]) + (j > i ? "-" + std::to_string(g[j]) : "");
                i = j;
            }
            l3 += (l3.empty() ? "" : ";") + part;
        }
        std::printf("INFO commit=%s%s%s%s\n", BASALT_BENCH_GIT, BASALT_BENCH_DIRTY ? "-dirty" : "",
                    l3.empty() ? "" : " cpu_l3=", l3.c_str());
    }
    if (!o.lossy.empty()) {   // the flags that change the output, for a client that labels what it measures
        std::string flags;
        for (const auto& f : o.lossy) flags += (flags.empty() ? "" : ",") + f.flag;
        std::printf("INFO lossy=%s\n", flags.c_str());
    }
    // a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on a flag nobody
    // will raise - end the engine with where it was, so the server starts it again instead of the GPU spinning
    // forever.  Before it does, it reports what every part was doing (stall_report), so one occurrence says where
    // the wait is.
    {
        const int limit = o.stall_seconds;   // one step (a prompt layer, a verify window) takes seconds
        if (limit > 0)
            std::thread([limit] {
                basalt::core::Progress& p = basalt::core::progress();
                uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = p.beats.load();
                    if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    basalt::log::error("basalt serve", "no progress for %d s during a request (%s) - stopping "
                                         "the engine so the server starts it again (--stall-seconds)",
                                 limit, stage_text().c_str());
                    stall_report(basalt::log::stream(), p.ticks.load() - ticks_at);
                    basalt::core::end_engine(basalt::core::kStallExit);   // its last look first (last_look -> the
                        // recorder's own thread, at most 2 s), then: no spin kernel outlives the process, and no
                        // fault report holds the process's memory
                }
            }).detach();
    }
    return 0;
}

}  // namespace basalt::program::serve
