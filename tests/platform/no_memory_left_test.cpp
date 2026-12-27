// tests/platform/no_memory_left_test.cpp - what the engine survives when Windows gives it no more memory: a log line behind
// a refused scope, a conversation the disk tier does not take, a refill on the read thread, a prompt on the input
// thread. The refusals are real: every case is a child process that limits its own memory with a Job Object and takes
// all of it but a few KB (refused_memory_test.cpp injects the refusals and so cannot show what needs the last page).
// CPU only. Elsewhere there is no such limit, and the test passes without a case.
#include "../core/conversation_store_fixture.hpp"
#include "../program/serving_session_fixture.hpp"
#include "vision/cpu_pool.hpp"

#if !defined(_WIN32)
int main() {
    std::printf("no_memory_left_test: Windows only\n");
    return 0;
}
#else

#include "basalt/core/conversation_store.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/platform/win.hpp"

#include <psapi.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <new>
#include <stdexcept>

namespace basalt::program::tokenizer { void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends); }
std::string convert_a_frame(void (*before_it_fails)(), int frames);   // no_memory_left_video.cpp

using namespace basalt;

namespace {

// ---------------------------------------------------------------------------------------------- the child's side

// Written without the C runtime: there is nothing left to buffer a line in.
void say(const char* s) {
    DWORD n = 0;
    WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), s, (DWORD) std::strlen(s), &n, nullptr);
}

[[noreturn]] void end(int code) { platform::hard_exit(code); }   // (a normal end would need memory of its own)

// From here on Windows gives this process `leave` more bytes and then refuses.
void use_up(size_t leave) {
    Sleep(100);   // the threads started so far have come to where they wait (ready_for_refusals is behind them)
    void* kept = leave > 0 ? VirtualAlloc(nullptr, leave, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) : nullptr;
    PROCESS_MEMORY_COUNTERS_EX now{};
    now.cb = sizeof now;
    const HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*) &now, sizeof now) || job == nullptr ||
        !AssignProcessToJobObject(job, GetCurrentProcess()))
        end(90);
    limit.ProcessMemoryLimit = now.PrivateUsage + (16u << 20);
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof limit)) end(91);
    for (size_t n = 4u << 20; n >= 4096; n /= 2)
        while (VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) != nullptr) {}
    for (size_t n = 1u << 20; n >= 16; n = n > 1024 ? n / 2 : n - 16)   // the heap's own free blocks too, of every small size
        while (HeapAlloc(GetProcessHeap(), 0, n) != nullptr) {}
    if (kept != nullptr) VirtualFree(kept, 0, MEM_RELEASE);
}

// What a park, a checkpoint or a disk read does, refused inside the scope that is there to survive it, and its log line.
void refused_work(const std::string& long_text) {
    const bool ok = platform::with_host_memory([] {
        std::vector<char> v(8u << 20);
        v[5] = 1;
        say(v[5] == 1 ? "got\n" : "");
    });
    if (ok) end(92);
    log::warn("basalt serve", "conversation cache: %s: allocation failed", "a conversation is not written to disk");
    log::warn("basalt serve", "a long line: %s", long_text.c_str());
    log::raw("a raw line: %s\n", long_text.c_str());
    say("survived\n");
}

int child_log(size_t leave, bool on_thread) {
    const std::string long_text(6000, 'x');
    std::atomic<int> step{0};
    if (!on_thread) {
        use_up(leave);
        refused_work(long_text);
        end(0);
    }
    std::thread t([&] {
        platform::ready_for_refusals();
        step = 1;
        while (step != 2) Sleep(1);
        refused_work(long_text);
        end(0);
    });
    while (step != 1) Sleep(1);
    use_up(leave);
    step = 2;
    t.join();
    return 93;
}

// 2,000 blobs, on the read thread, out of a mapped view or through the file's own reads.
constexpr size_t kBlobs = 2000, kBlob = 512;
alignas(4096) uint8_t g_dst[kBlobs * kBlob];

int child_refill(size_t leave, const std::string& path, bool view) {
    std::string err;
    auto file = platform::MappedFile::open_ro(path, &err);
    const int fd = platform::open_fd_utf8(path);
    core::FileReads reads;
    if (!file || fd < 0 || !(view ? reads.open_view(file->data(), file->size(), err) : reads.open(path, fd, err))) end(94);
    std::vector<core::FileReads::ReadState> states(kBlobs);
    std::vector<core::FileReads::Blob> blobs;
    for (size_t i = 0; i < kBlobs; ++i) blobs.push_back({i * 5000, kBlob, g_dst + i * kBlob, &states[i]});
    // The first batch holds the thread in its fence while the memory goes; the second is queued by then.
    std::atomic<int> step{0};
    uint8_t one[16];
    reads.start({{0, sizeof one, one}}, [&] {
        step = 1;
        while (step != 2) Sleep(1);
    });
    reads.start(blobs);
    while (step != 1) Sleep(1);
    use_up(leave);
    step = 2;
    const bool ok = reads.wait(err);
    size_t good = 0;
    for (size_t i = 0; i < kBlobs; ++i)
        good += states[i].load() == core::FileReads::State::Ready && std::memcmp(g_dst + i * kBlob, file->data() + i * 5000, kBlob) == 0;
    say(ok && good == kBlobs ? "landed\n" : "not landed\n");
    end(0);
}

// The disk tier is handed a conversation it has no memory to queue, and asked again once there is some.
int child_store(size_t leave, const std::string& dir) {
    std::string err;
    core::ConversationStore store;
    if (!store.open(dir, 7, 1ull << 30, err)) end(95);
    const auto image = [] {
        core::SavedConversation s;
        for (int32_t i = 0; i < 40000; ++i) s.live.ids.push_back(i);
        return s;
    };
    core::SavedConversation first = image(), second = image();
    void* const back = VirtualAlloc(nullptr, 8u << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    use_up(leave);
    const bool took = store.put(std::move(first), 1ull << 30);
    say(took ? "took it\n" : "did not take it\n");
    VirtualFree(back, 0, MEM_RELEASE);
    say(store.put(std::move(second), 1ull << 30) || took ? "then took one\n" : "took none\n");
    end(0);
}

// A chat of 20,000 tokens in the disk tier, whose reading and writing start helper threads while the engine works. `warm` and
// `cold`: read back, with the read buffers of an earlier read or without; `write`: another one is saved.
int child_saved(size_t leave, const std::string& dir, const std::string& what) {
    using conversation_store_test::image;
    std::string err;
    core::ConversationStore store;
    store.set_row_cells(kernels::qsa_real_shapes().idx_block);
    if (!store.open(dir, 7, 4ull << 30, err)) end(95);
    std::vector<int32_t> ids(20000);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) i;
    if (store.stats().files == 0) {
        if (!store.put(image(ids, {10000}), 1ull << 30)) end(96);
        store.flush();
    }
    if (what == "write") {
        for (int32_t& id : ids) id += 7;
        core::SavedConversation other = image(ids, {});
        use_up(leave);
        const bool took = store.put(std::move(other), 1ull << 30);
        store.flush();
        say(took ? "survived\n" : "survived, not queued\n");
        end(0);
    }
    std::vector<int32_t> prompt = ids;
    prompt.push_back(5);
    static std::atomic<uint64_t> got{0};
    const core::ConversationKvSink sink = [](size_t, int, uint64_t, const uint8_t*, uint64_t n) { got += n; return true; };
    const auto open_kv = [&](std::unique_ptr<core::ConversationKvRead>& kv, core::SavedConversation& out) {
        const auto m = store.best(prompt.data(), prompt.size(), {}, 0);
        if (m.tokens == 0 || !store.load(m, out, err, &kv)) end(97);
    };
    core::SavedConversation a, b;
    std::unique_ptr<core::ConversationKvRead> first, kv;
    if (what == "warm") {
        open_kv(first, a);
        if (!first->read(sink, err)) end(98);
    }
    open_kv(kv, b);
    if (what == "cold") core::ConversationStoreFixture::lose_read_buffers(store);
    use_up(leave);
    bool ok = false;
    const bool ran = platform::with_host_memory([&] { ok = kv->read(sink, err); });
    say(ran && ok ? "survived, read\n" : "survived, refused\n");
    end(0);
}

// Rows of a table through the unbuffered reader: a request it has no memory for says so, and only once nothing writes
// into the caller's buffer any more; the next one is read.
int child_rows(size_t leave, const std::string& path) {
    constexpr uint32_t kRow = 1024, kRows = 9000;
    std::string err;
    auto file = platform::MappedFile::open_ro(path, &err);
    ngram::PleReader reader;
    if (!file || !reader.open(path, 0, kRows, 64, 0, err, kRow)) end(94);
    std::vector<uint32_t> rows;
    for (uint32_t i = 0; i < kRows; ++i) rows.push_back(i);
    std::vector<uint8_t> out((size_t) kRows * kRow);
    const auto read = [&](const char* right, const char* refused) {
        std::fill(out.begin(), out.end(), (uint8_t) 0);
        bool ok = false;
        const bool asked = platform::with_host_memory([&] { ok = reader.collect(reader.issue(rows.data(), rows.size(), out.data()), err); });
        say(!asked || !ok ? refused : std::memcmp(out.data(), file->data(), out.size()) == 0 ? right : "wrong rows\n");
    };
    void* const back = VirtualAlloc(nullptr, 16u << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    use_up(leave);
    read("read\n", "refused\n");
    VirtualFree(back, 0, MEM_RELEASE);
    read("then read\n", "then refused\n");
    end(0);
}

int child_hint(size_t leave, const std::string& path) {
    std::string err;
    auto file = platform::MappedFile::open_ro(path, &err);
    if (!file) end(94);
    std::vector<const void*> at;
    std::vector<uint64_t> n;
    for (size_t i = 0; i < kBlobs; ++i) at.push_back(file->data() + i * 5000), n.push_back(kBlob);
    use_up(leave);
    platform::advise_willneed(at.data(), n.data(), at.size());
    say("survived\n");
    end(0);
}

// An exception nobody catches, on a thread that is not the main one.
int child_uncaught(size_t leave, bool bad_alloc) {
    std::atomic<int> step{0};
    std::thread t([&]() {
        platform::ready_for_refusals();
        step = 1;
        while (step != 2) Sleep(1);
        if (bad_alloc) throw std::bad_alloc();
        throw std::runtime_error("lost on a helper thread");
    });
    while (step != 1) Sleep(1);
    if (leave > 0) use_up(leave);
    step = 2;
    t.join();
    return 96;
}

// A video's frame, whose converter thread finds nothing left while it words an error.
int child_video() {
    const std::string error = convert_a_frame([] { use_up(0); }, 1);
    say(error == "out of memory" ? "survived\n" : "another error\n");
    end(0);
}

// A chunk of a prompt read beside running slots, refused on its worker thread: the refusal reaches the thread that asked for it.
int child_beside() {
    serving_session_test::Fixture fixture(false, 1u << 20, 1);
    fixture.sessions[0]->on_read = [] {
        use_up(0);
        std::vector<char> v(8u << 20);
        say(v[5] == 0 ? "got\n" : "");
    };
    const std::vector<int32_t> ids(100, 5);
    program::serve::SessionRequest request(*fixture.runtime);
    model::PrefillRequest read;
    read.tokens = ids.data();
    read.n_tokens = (int) ids.size();
    bool failed = false;
    say(platform::with_host_memory([&] { (void) request.read_beside(read, failed); }) ? "read\n" : "survived\n");
    end(0);
}

// The memory is little already when a request starts its helper threads: a video's converters, whose frame then asks for 1 MB.
int child_video_start(size_t leave) {
    use_up(leave);
    std::string error;
    const bool ran = platform::with_host_memory([&] {
        error = convert_a_frame([] {
            std::vector<char> v(1u << 20);
            say(v[5] == 0 ? "" : "got\n");
        }, 5);
    });
    say(!ran || error == "out of memory" ? "survived\n" : "another error\n");
    end(0);
}

// The same for a chunk of a prompt read beside running slots; the chunk itself asks for nothing, so it is read whatever is left.
int child_beside_start(size_t leave) {
    serving_session_test::Fixture fixture(false, 1u << 20, 1);
    const std::vector<int32_t> ids(100, 5);
    program::serve::SessionRequest request(*fixture.runtime);
    model::PrefillRequest read;
    read.tokens = ids.data();
    read.n_tokens = (int) ids.size();
    fixture.sessions[0]->cells.reserve(4096);
    bool failed = false, ok = false;
    use_up(leave);
    const bool ran = platform::with_host_memory([&] { ok = request.read_beside(read, failed).ok(); });
    say(ran && ok && !failed && fixture.sessions[0]->cells.size() == ids.size() ? "survived\n" : "not read\n");
    end(0);
}

// ... with a reply running beside it, for whose rounds the chunk waits. Without a thread for the chunk nobody runs them: it has to be
// read here all the same, waiting for none. (With one, a round may be refused its memory; the chunk still ends.)
int child_beside_reply(size_t leave) {
    serving_session_test::Fixture fixture(false, 1u << 20, 2);
    fixture.sessions[1]->step_tokens_ = 64;   // the chunk costs more than any share
    fixture.admit(0, fixture.hold(std::vector<int32_t>(64, 5)), false, 4000);
    const std::vector<int32_t> ids(100, 5);
    program::serve::SessionRequest request(*fixture.runtime);
    model::PrefillRequest read;
    read.tokens = ids.data();
    read.n_tokens = (int) ids.size();
    for (auto* s : fixture.sessions) s->cells.reserve(8192);
    fixture.runtime->set_active(1);
    const std::thread::id here = std::this_thread::get_id();
    bool alone = false, failed = false, ok = false;
    fixture.sessions[1]->on_read = [&] { alone = std::this_thread::get_id() == here; };
    if (!fixture.runtime->read_window_ready()) end(95);
    std::thread([] {   // (a wait without an end would hang the test)
        Sleep(10000);
        say("hangs\n");
        end(94);
    }).detach();
    use_up(leave);
    const bool ran = platform::with_host_memory([&] { ok = request.read_beside(read, failed).ok(); });
    const bool whole = ran && ok && !failed && fixture.sessions[1]->cells.size() == ids.size();
    say(alone ? whole ? "survived, alone\n" : "not read\n" : "survived\n");
    end(0);
}

// The same for the threads that prepare a picture on the CPU.
int child_picture_start(size_t leave) {
    use_up(leave);
    std::atomic<int> units{0};
    const auto some = [&](int from, int to) { units += to - from; };
    const bool ran = platform::with_host_memory([&] { vision::vision_parallel_for(8, 8, some); });
    say(!ran || units == 8 ? "survived\n" : "not whole\n");
    end(0);
}

// The input thread as the server drives it. The main thread only says what reaches it; `late`: once much waits for it.
int child_reader(size_t leave, bool late) {
    serving_session_test::Fixture fixture(false, 1u << 20, 1);
    auto& rt = *fixture.runtime;
    if (rt.init_protocol() != 0) end(97);
    std::string err;
    rt.text_tokenizer.set_pretokenize(program::tokenizer::pretok_qwen35);
    if (!rt.text_tokenizer.load("{\"a\":0,\"b\":1,\"\xC4\xA0\":2,\"h\":3}", "", "[1,1,1,1]", err)) end(98);
    rt.text_tokenizer_note.clear();
    std::printf("READY\n");   // (stdout has its buffer now)
    std::fflush(stdout);
    std::string line;
    line.reserve(512);
    use_up(leave);
    say("FULL\n");
    if (late) Sleep(500);
    while (rt.next_line(line)) {
        if (line.size() > 100) line.resize(100);
        say("MAIN ");
        say(line.c_str());
        say("\n");
    }
    say(rt.stop_req.load() && rt.stdin_lost.load() ? "ENDED\n" : "ended without a stop\n");
    end(0);
}

// --------------------------------------------------------------------------------------------- the parent's side

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("no_memory_left %-78s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) ++g_fail;
}

struct Ran {
    int code = -1;
    std::string out, err;
};

std::string g_self, g_dir;

Ran run(std::vector<std::string> args, const std::string& input = {}) {
    Ran r;
    platform::PipedChild c;
    std::string why;
    const std::string log = g_dir + "/child.err";
    args.insert(args.begin(), g_self);
    if (!platform::spawn_piped(args, log, c, why)) {
        r.err = "cannot start: " + why;
        return r;
    }
    char buf[4096];
    int64_t n = 0;
    if (!input.empty())   // the child has taken its memory before the first byte comes
        while (r.out.find("FULL\n") == std::string::npos && (n = platform::pipe_read(c.out_fd, buf, sizeof buf)) > 0)
            r.out.append(buf, (size_t) n);
    std::thread feed([&] {
        if (!input.empty()) (void) platform::pipe_write_all(c.in_fd, input.data(), input.size());
        platform::close_fd(c.in_fd);
    });
    while ((n = platform::pipe_read(c.out_fd, buf, sizeof buf)) > 0) r.out.append(buf, (size_t) n);
    feed.join();
    r.code = platform::child_wait(c.child, 30000);
    platform::close_fd(c.out_fd);
    platform::child_close(c.child);
    std::ifstream f(log, std::ios::binary);
    r.err.assign(std::istreambuf_iterator<char>(f), {});
    return r;
}

std::string shown(const Ran& r) {
    char code[16];
    std::snprintf(code, sizeof code, "%08x", (unsigned) r.code);
    return std::string(" (exit ") + code + ", out '" + r.out.substr(0, 300) + "', err '" + r.err.substr(0, 400) + "')";
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

void expect(const Ran& r, bool ok, const std::string& what) { check(ok, ok ? what : what + shown(r)); }

// `text` repeated to `n` bytes: every byte of it is in the child's small vocabulary.
std::string prompt(size_t n) {
    std::string s;
    while (s.size() < n) s += "ab ab a b ";
    s.resize(n);
    return s;
}

void reader(size_t kb) {
    const std::string big = prompt(400000), at = std::to_string(kb) + " KB left, ";
    std::string ids = "PROMPTI 1";
    while (ids.size() < 600000) ids += ",1";
    constexpr size_t kMore = 150;   // short lines behind them, more than the queue to the main thread has places ready
    std::string more;
    for (size_t i = 0; i < kMore; ++i) more += "PFREE 99\nBSTOP " + std::to_string(i) + "\n";
    const Ran r = run({"--reader", std::to_string(kb), kb == 0 ? "late" : ""},
                      "PROMPT 400000\n" + big + "PROMPT 5\nh a b" + ids + "\nPROMPTI 1,2,3\n" + "GENT 4 400000\n" + big +
                          "GENT 4 plain=0:1 5\nh a bGEN 9 " + ids.substr(8) + "\n" + more + "LAST\n");
    std::vector<std::string> lines;
    {
        std::istringstream in(r.out);
        for (std::string l; std::getline(in, l);)
            if (l != "READY" && l != "FULL") lines.push_back(l);
    }
    // The input thread's own answers, in the order it was asked, and what reached the main loop, in its order.
    std::vector<std::string> held, main;
    for (const std::string& l : lines) (l.rfind("MAIN ", 0) == 0 ? main : held).push_back(l);
    const std::string refused = "PROMPT ERR the host refused an allocation";
    const auto is = [](const std::string& l, const char* head, const char* tail) {
        return l.rfind(head, 0) == 0 && l.size() >= std::strlen(tail) && l.compare(l.size() - std::strlen(tail), std::string::npos, tail) == 0;
    };
    const bool shape = held.size() == 5 && main.size() == 4 + kMore;
    expect(r, r.code == 0 && shape && held.back() == "ENDED", at + "input thread: every command has its one answer");
    if (!shape) return;
    expect(r, held[0] == refused || is(held[0], "PROMPT ", " 400000"), at + "a prompt of 400 KB is held or refused");
    // (64 KB are little even for five bytes and their tokens: refused is an answer there, a length never is)
    expect(r, is(held[1], "PROMPT ", " 5") || (kb <= 64 && held[1] == refused), at + "the prompt after it is read from its first byte");
    expect(r, held[2] == refused || is(held[2], "PROMPT ", " 299997"), at + "a line of 600 KB is held or refused");
    expect(r, is(held[3], "PROMPT ", " 3") || (kb <= 64 && held[3] == refused), at + "the line after it is read from its first byte");
    const std::string refused_run = std::string("MAIN ") + program::serve::Runtime::kRefusedRun;
    expect(r, main[0] == refused_run || is(main[0], "MAIN GEN 4 @", ""),
           at + "a run with 400 KB of text runs or is refused");
    expect(r, is(main[1], "MAIN GEN 4 @", "") || (kb <= 64 && main[1] == refused_run), at + "the run after it");
    expect(r, main[2] == refused_run || is(main[2], "MAIN GEN 9 1,1", ""),
           at + "a run with 600 KB of ids runs or is refused");
    bool in_order = true;
    for (size_t i = 0; i < kMore; ++i) in_order = in_order && main[3 + i] == "MAIN BSTOP " + std::to_string(i);
    expect(r, in_order, at + "the short lines after it, each and in order");
    expect(r, main.back() == "MAIN LAST", at + "the last line is whole");
    if (kb <= 300) expect(r, held[0] == refused && held[2] == refused, at + "the large ones were refused");
    if (kb >= 30000) expect(r, held[0] != refused && held[2] != refused && !has(r.out, "ERR"), at + "nothing is refused");
}

}  // namespace

int main(int argc, char** argv) {
    platform::set_stdio_binary();
    const std::string mode = argc > 1 ? argv[1] : "";
    const size_t leave = argc > 2 ? (size_t) std::atoi(argv[2]) << 10 : 0;
    const std::string path = argc > 3 ? argv[3] : "";
    if (!mode.empty()) {
        platform::install_crash_handler();
        platform::ready_for_refusals();   // (the engine's main thread has loaded a model by now: its stack has the pages)
        if (mode == "--log") return child_log(leave, false);
        if (mode == "--log-thread") return child_log(leave, true);
        if (mode == "--refill-view") return child_refill(leave, path, true);
        if (mode == "--refill-file") return child_refill(leave, path, false);
        if (mode == "--store") return child_store(leave, path);
        if (mode == "--saved") return child_saved(leave, path, argc > 4 ? argv[4] : "");
        if (mode == "--hint") return child_hint(leave, path);
        if (mode == "--rows") return child_rows(leave, path);
        if (mode == "--uncaught") return child_uncaught(leave, false);
        if (mode == "--uncaught-bad-alloc") return child_uncaught(leave, true);
        if (mode == "--reader") return child_reader(leave, path == "late");
        if (mode == "--video") return child_video();
        if (mode == "--beside") return child_beside();
        if (mode == "--video-start") return child_video_start(leave);
        if (mode == "--beside-start") return child_beside_start(leave);
        if (mode == "--beside-reply") return child_beside_reply(leave);
        if (mode == "--picture-start") return child_picture_start(leave);
        return 99;
    }
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "basalt_no_memory_left_test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir / "store");
    g_self = argv[0];
    g_dir = dir.string();
    const std::string blobs = (dir / "blobs.bin").string();
    {
        std::ofstream f(blobs, std::ios::binary);
        for (size_t i = 0; i < kBlobs * 5000; ++i) f.put((char) (i * 31 >> 3));
    }
    for (const size_t kb : {(size_t) 0, (size_t) 64}) {
        const std::string left = std::to_string(kb), at = left + " KB left, ";
        for (const char* m : {"--log", "--log-thread"}) {
            const Ran r = run({m, left});
            expect(r, r.code == 0 && has(r.out, "survived") &&
                          has(r.err, "basalt serve: warning: conversation cache: a conversation is not written to disk: allocation failed"),
                   at + m + ": the refused work says so and the engine goes on");
            expect(r, has(r.err, "basalt serve: warning: a long line: xxxx") && has(r.err, "a raw line: xxxx"),
                   at + m + ": a line too long for the memory is cut");
        }
        for (const char* m : {"--refill-view", "--refill-file"}) {
            const Ran r = run({m, left, blobs});
            expect(r, r.code == 0 && has(r.out, "landed") && !has(r.out, "not landed"), at + m + ": 2,000 blobs land");
        }
        const Ran s = run({"--store", left, (dir / "store").string()});
        expect(s, s.code == 0 && has(s.out, "then took one"), at + "--store: a save is given up, a later one is not");
        if (kb == 0) expect(s, has(s.out, "did not take it") && has(s.err, "not written to disk: allocation failed"), at + "--store: the save says why");
        const Ran h = run({"--hint", left, blobs});
        expect(h, h.code == 0 && has(h.out, "survived"), at + "--hint: a prefetch is left out");
        const Ran u = run({"--uncaught-bad-alloc", left});
        expect(u, u.code != 0 && has(u.err, "basalt crash: error:") && has(u.err, "bad allocation"),
               at + "--uncaught-bad-alloc: the last line names the cause");
    }
    for (const char* left : {"0", "64", "400", "900", "1500", "4000"}) {
        const Ran r = run({"--rows", left, blobs});
        expect(r, r.code == 0 && has(r.out, "then read") && !has(r.out, "wrong rows"),
               std::string(left) + " KB left, --rows: 9,000 rows are read or refused, and read afterwards");
    }
    const Ran u = run({"--uncaught"});
    expect(u, u.code != 0 && has(u.err, "lost on a helper thread"), "an exception on a helper thread is named");
    for (const char* m : {"--video", "--beside"}) {
        const Ran r = run({m});
        expect(r, r.code == 0 && has(r.out, "survived"), std::string("0 KB left, ") + m + ": a helper thread's refusal ends its work alone");
    }
    for (const char* m : {"--video-start", "--beside-start", "--picture-start"})
        for (int kb = 0; kb <= 640; kb += kb < 320 ? 16 : 64) {   // (a thread takes about 150 KB before its work begins)
            const Ran r = run({m, std::to_string(kb)});
            expect(r, r.code == 0 && has(r.out, "survived"), std::to_string(kb) + " KB left, " + m + ": threads that start then end nothing else");
        }
    for (const int kb : {0, 64, 128, 320, 640}) {
        const Ran r = run({"--beside-reply", std::to_string(kb)});
        expect(r, r.code == 0 && has(r.out, kb <= 64 ? "survived, alone" : "survived"),
               std::to_string(kb) + " KB left, a reply running, --beside-reply: the chunk without a thread waits for no round");
    }
    for (const char* what : {"warm", "cold", "write"}) {
        const std::string saved = (dir / "saved").string();
        std::filesystem::create_directories(saved);
        int read = 0;
        for (int kb = 0; kb <= 320; kb += kb == 0 ? 64 : 16) {
            const Ran r = run({"--saved", std::to_string(kb), saved, what});
            expect(r, r.code == 0 && has(r.out, "survived"), std::to_string(kb) + " KB left, a saved chat, " + what + ": it is refused or done, and nothing else ends");
            read += has(r.out, "survived, read");
        }
        if (std::string(what) == "warm") check(read > 0, "a saved chat is read back on fewer threads when no more start");
    }
    for (const size_t kb : {(size_t) 0, (size_t) 2, (size_t) 5, (size_t) 8, (size_t) 20, (size_t) 64, (size_t) 300, (size_t) 600, (size_t) 1200, (size_t) 3000, (size_t) 40000}) reader(kb);
    std::filesystem::remove_all(dir, ec);
    if (g_fail) return 1;
    std::printf("no_memory_left_test: ok\n");
    return 0;
}
#endif
