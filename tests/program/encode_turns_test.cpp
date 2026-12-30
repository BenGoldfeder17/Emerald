// tests/program/encode_turns_test.cpp - an ENC, ENCM or ENCV command beside running slots (CPU only, a scripted encoder): the slots
// write on between two pictures, two pairs of a video and while it is decoded, never while the encoder has their memory; the command
// says that it moves, ends when it is told to, and a window that fails is not taken for a refusal of the picture.
#include "serving_session_fixture.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <utility>

using namespace serving_session_test;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {
fs::path folder;

std::string text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}
int count(const std::string& in, const std::string& what) {
    int n = 0;
    for (size_t at = 0; (at = in.find(what, at)) != std::string::npos; at += what.size()) ++n;
    return n;
}

// This process's standard output, which the engine writes to, is a file: what came since the last call.
fs::path out_file() { return folder / "stdout.txt"; }
std::string said_since() {
    static size_t at = 0;
    std::fflush(stdout);
    const std::string all = text(out_file());
    return all.substr(std::exchange(at, all.size()));
}
// (a failed check leaves its reason there, and exits)
void last_words() {
    std::fflush(stdout);
    const std::string all = text(out_file());
    std::fprintf(stderr, "%s", all.substr(all.size() - std::min<size_t>(all.size(), 400)).c_str());
    std::fclose(stdout);
    std::error_code ignored;
    fs::remove_all(folder, ignored);
}

// A server of three slots; slot 1 writes a long reply (`running`).
struct Server {
    Fixture f{false, 16u << 20, 3};
    Pictures pics;
    std::string said;
    explicit Server(bool running = true, int outputs = 100000) {
        for (Session* s : f.sessions) s->pictures = &pics;
        pics.each = 70ms;
        pics.on_window = [] { std::this_thread::sleep_for(1ms); return Result{}; };
        if (!running) return;
        f.admit(1, f.hold({5, 6, 7, 8, 9}), false, outputs);
        check(slot().active, "the reply runs");
    }
    Runtime::BSlot& slot() { return f.runtime->bs[1]; }
    static fs::path in(int i) { return folder / ("p" + std::to_string(i) + ".png"); }
    static fs::path out(int i) { return folder / ("p" + std::to_string(i) + ".part"); }
    static int files() {
        int n = 0;
        for (const auto& e : fs::directory_iterator(folder)) n += e.path().extension() == ".part";
        return n;
    }
    static void clear() {
        std::vector<fs::path> gone;
        for (const auto& e : fs::directory_iterator(folder))
            if (e.path().extension() == ".part") gone.push_back(e.path());
        for (const auto& p : gone) fs::remove(p);
    }
    Flow command(const std::string& line) {
        (void) said_since();
        const struct Keep {   // (also when the command throws)
            std::string& to;
            ~Keep() { to = said_since(); }
        } keep{said};
        {
            std::lock_guard<std::mutex> lock(f.runtime->in_mu);
            f.runtime->in_lines.push_back(line);
        }
        return f.runtime->dispatch();
    }
    Flow pictures(int n) {
        clear();
        std::string line = "ENC";
        for (int i = 0; i < n; ++i) {
            std::ofstream(in(i), std::ios::binary) << "picture";
            line += " " + in(i).generic_string() + " " + out(i).generic_string();
        }
        return command(line);
    }
    Flow video(int frames, int pairs) {
        clear();
        pics.frames = frames, pics.pairs = pairs;
        std::ofstream(in(0), std::ios::binary) << "video";
        return command("ENCV " + in(0).generic_string() + " " + out(0).generic_string());
    }
    // The reply has the tokens a run alone gives it: each token follows from all before it.
    void reply_right() {
        const Session& s = *f.sessions[1];
        uint64_t h = 0;
        for (size_t i = 0; i < s.cells.size(); ++i) {
            if (i >= 5) check(s.cells[i] == (int32_t) (h % 200) + 1, "the reply's tokens are those of a run alone");
            h = Session::step(h, s.cells[i]);
        }
        check(pics.lent_windows == 0, "no window ran while the encoder had the windows' memory");
    }
};

void pictures_beside_a_reply() {
    Server alone(false);
    check(alone.pictures(4) == Flow::next && alone.pics.done == 1, "with nobody writing nothing is given back between two pictures");
    check(count(alone.said, "ENC OK ") == 4, "four pictures are answered");
    const std::string rows = text(Server::out(3));

    Server s;
    std::set<int> between;   // the pictures after which windows ran
    s.pics.on_window = [&] { between.insert(s.pics.encoded); std::this_thread::sleep_for(1ms); return Result{}; };
    check(s.pictures(16) == Flow::next, "sixteen pictures are read");
    // (a turn whose last window ran long takes from the next, which may be left out for it)
    check(between.size() >= 8 && *between.begin() == 1 && *between.rbegin() >= 12, "the reply is written on between the pictures");
    check(count(s.said, "ENC OK ") == 16 && s.said.find("ENC ERR") == std::string::npos, "every picture is answered");
    check(count(s.said, "ENC AT ") >= 1 && s.said.find("ENC AT 0 16\n") != std::string::npos, "the command says that it moves");
    check(s.said.rfind("BT 1 ") < s.said.find("ENC OK "), "the answers come at the end");
    check(text(Server::out(3)) == rows, "the rows are those of a command alone");
    check(s.slot().active && s.pics.done == (int) between.size() + 1, "the encoder gave its memory back for each turn and at the end");
    s.reply_right();
}

void share_of_the_time() {
    Server s;
    s.pics.each = 100ms;
    const auto t0 = Clock::now();
    const int before = s.pics.windows;
    double in_windows = 0;
    s.pics.on_window = [&] {
        const auto a = Clock::now();
        std::this_thread::sleep_for(2ms);
        in_windows += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
        return Result{};
    };
    check(s.pictures(8) == Flow::next && s.pics.windows > before, "windows ran");
    const double all = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    // seven turns of half a picture beside eight pictures: 30%; a busy machine stretches both
    check(in_windows > 0.15 * all && in_windows < 0.40 * all, ("the replies get about a third of the time, got " + std::to_string(in_windows / all)).c_str());
}

// Several requests with a picture each are a command each, and hardly a window fits between two.
void share_beside_commands_of_one_picture() {
    Server s;
    s.pics.each = 100ms;
    double in_windows = 0;
    std::set<int> between;
    s.pics.on_window = [&] {
        const auto a = Clock::now();
        between.insert(s.pics.encoded);
        std::this_thread::sleep_for(2ms);
        in_windows += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
        return Result{};
    };
    const auto t0 = Clock::now();
    auto last = t0;   // when the last of them began
    for (int i = 0; i < 8; ++i) {
        last = Clock::now();
        check(s.pictures(1) == Flow::next && count(s.said, "ENC OK ") == 1, "one picture is read");
    }
    const double owed = std::chrono::duration<double, std::milli>(Clock::now() - last).count() / 2 + 30;   // (30: too little for a turn before)
    const double all = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    check(in_windows > 0.15 * all && in_windows < 0.40 * all,
          ("the replies get about a third of the time here too, got " + std::to_string(in_windows / all)).c_str());
    check(!between.count(0), "and nothing before the first picture");
    // what they write between two commands counts: half of the time the last one really took is the most it left owing
    for (const double before = in_windows; in_windows - before < owed;) check(s.f.runtime->next_batch_window(), "a window between two commands");
    const int windows = s.pics.windows;
    s.pics.on_picture = [&](int) { check(s.pics.windows == windows, "then the next command begins at once"); };
    check(s.pictures(1) == Flow::next, "another picture is read");
    s.reply_right();
}

// The same where a picture takes long: a limit on what one command leaves owing to the next would leave the replies next to nothing.
void share_beside_long_pictures() {
    Server s;
    s.pics.each = 5s;
    double in_windows = 0;
    s.pics.on_window = [&] {
        const auto a = Clock::now();
        std::this_thread::sleep_for(2ms);
        in_windows += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
        return Result{};
    };
    const auto t0 = Clock::now();
    for (int i = 0; i < 3; ++i) check(s.pictures(1) == Flow::next && count(s.said, "ENC OK ") == 1, "one long picture is read");
    const double all = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    // two turns of half a picture beside three pictures: a quarter
    check(in_windows > 0.20 * all && in_windows < 0.40 * all,
          ("the replies get at least a fifth of the time beside long pictures, got " + std::to_string(in_windows / all)).c_str());
    s.reply_right();
}

// What was owed to a reply is not paid to another one: that would only hold up the next picture.
void share_of_a_reply_that_ended() {
    Server s;
    s.pics.each = 300ms;
    check(s.pictures(1) == Flow::next, "a picture is read beside a reply");
    s.slot().stop = true;
    check(s.f.runtime->next_batch_window() && !s.slot().active, "the reply ends");
    s.f.admit(1, s.f.hold({5, 6, 7, 8, 9}), false, 100000);
    check(s.slot().active, "another one runs");
    const int windows = s.pics.windows;
    int before = -1;
    s.pics.on_picture = [&](int) { before = s.pics.windows - windows; };
    check(s.pictures(1) == Flow::next, "another picture is read");
    check(before == 0, ("the next picture begins at once, windows before it: " + std::to_string(before)).c_str());
    s.reply_right();
}

// What the encoder gives back for a turn costs time: the turns come no more often than that is worth.
void a_give_back_that_takes_long() {
    Server s;
    s.pics.each = 10ms, s.pics.give_back = 50ms;
    // The rule, against the times really measured (a busy machine stretches them): after a turn the encoder works at least three times
    // as long as its last give-back took, 60 ms at the least and 400 ms at the most.
    Clock::time_point wrote;   // the end of the last window
    Clock::duration took{};    // the last give-back, 0 before the first
    std::string early;
    s.pics.on_window = [&] { std::this_thread::sleep_for(1ms); wrote = Clock::now(); return Result{}; };
    s.pics.on_give_back = [&](Clock::time_point began, Clock::time_point ended) {
        const auto rest = std::clamp<Clock::duration>(took * 3, 60ms, 400ms);
        if (s.pics.encoded < 60 && took > Clock::duration::zero() && began - wrote < rest)   // (the last one is the command's end)
            early += " " + std::to_string((began - wrote) / 1ms) + " of " + std::to_string(rest / 1ms) + " ms";
        took = ended - began;
    };
    check(s.video(0, 60) == Flow::next && count(s.said, "ENC OK 60 ") == 1, "the video is read");
    check(early.empty(), ("the encoder gave its memory back too early:" + early).c_str());
    // sixty steps of 10 ms or more: the first turn after 60 ms, the second at most 400 ms later, then the end
    check(s.pics.done >= 3, ("the encoder gave its memory back " + std::to_string(s.pics.done) + " times").c_str());
    s.reply_right();
}

void video_beside_a_reply() {
    Server s;
    std::set<int> between;
    int while_decoding = 0, done_then = 0;
    s.pics.on_window = [&] {
        between.insert(s.pics.encoded);
        if (s.pics.encoded == 0) ++while_decoding, done_then = s.pics.done;
        std::this_thread::sleep_for(1ms);
        return Result{};
    };
    check(s.video(60, 5) == Flow::next && count(s.said, "ENC OK 5 2 1 ") == 1, "the video is read");
    check(while_decoding > 0 && done_then == 0, "the reply is written on while the file is decoded, and nothing has to be given back for it");
    check(between.count(1) && *between.rbegin() >= 3, "and between two pairs");
    check(Server::files() == 1, "its rows are in the file");
    s.reply_right();
}

void stopped() {
    Server s;
    s.pics.on_picture = [&](int n) { if (n == 2) s.f.runtime->stop_req = true; };
    check(s.pictures(5) == Flow::next && s.said.find("ENC ERR stopped\n") != std::string::npos, "a stop between two pictures ends the command");
    check(s.pics.encoded == 2 && !s.pics.lent, "at once, with nothing lent");
    check(count(s.said, "ENC OK 2 ") == 2 && s.said.rfind("ENC OK ") < s.said.find("ENC ERR ") && Server::files() == 2,
          "the pictures that were finished are answered first, and their rows stay");
    s.f.runtime->stop_req = true;
    s.pics.on_picture = {}, s.pics.encoded = 0;
    check(s.pictures(3) == Flow::next && s.pics.encoded == 0 && count(s.said, "ENC ERR stopped\n") == 1, "one that is there already reads no picture");
    check(s.video(50, 5) == Flow::next && s.pics.decoded == 0 && s.said.find("ENC ERR stopped\n") != std::string::npos, "and decodes no frame");
    s.f.runtime->stop_req = false;
    s.pics.on_picture = [&](int n) { if (n == 2) s.f.runtime->stop_req = true; };
    check(s.video(5, 6) == Flow::next && s.said.find("ENC ERR stopped\n") != std::string::npos, "a stop between two pairs ends a video");
    check(s.pics.encoded == 2 && Server::files() == 0 && !s.pics.lent && s.slot().active, "with no file left, and the reply runs on");
    s.f.runtime->stop_req = false;
    s.pics.on_picture = {}, s.pics.encoded = 0;
    check(s.pictures(2) == Flow::next && count(s.said, "ENC OK ") == 2 && Server::files() == 2, "the next command is read");
    s.reply_right();
}

// A slot without room for its next window cannot write: nothing is given back for it again and again, but its stop is heard.
void slot_without_room() {
    Server s;
    s.pics.each = 65ms;
    s.f.sessions[1]->refuse_backs = 1 << 30;
    bool waited = false;
    s.pics.on_picture = [&](int n) {
        if (n != 11) return;
        waited = s.slot().active && s.pics.done == 1;
        std::lock_guard<std::mutex> lock(s.f.runtime->in_mu);
        s.f.runtime->in_lines.push_back("BSTOP 1");
    };
    check(s.pictures(13) == Flow::next && count(s.said, "ENC OK ") == 13, "the pictures are read");
    check(waited, "the slot waits, and the encoder gave its memory back once for it");
    const size_t end = s.said.find("BDONE 1 ");
    check(end != std::string::npos && s.said.find(" cancel", end) != std::string::npos && s.said.find(" room") == std::string::npos,
          "the stopped reply ends while the pictures are read, and not for want of room");
}

void last_reply_ends_beside() {
    Server s(true, 2);   // (its last window is the first turn's first)
    const int before = s.f.sessions[0]->between;
    std::set<int> between;   // the pictures after which windows ran: a second turn when the first one's window took the turn's whole time
    s.pics.on_window = [&] { between.insert(s.pics.encoded); std::this_thread::sleep_for(1ms); return Result{}; };
    // (a second turn comes at most 400 ms after the first: nine pictures leave some to read with nobody writing)
    check(s.pictures(9) == Flow::next && !s.slot().active && s.said.find("BDONE 1 2 ") != std::string::npos, "the reply ends between two pictures");
    check(s.f.sessions[0]->between == before + 1, "what is due once nobody writes is done after the command");
    check(!between.empty() && between.size() <= 2 && *between.rbegin() < 8, "the reply ends early");
    check(s.pics.done == (int) between.size() + 1, "with nobody left the encoder keeps its memory again");
}

void failing_window() {
    {
        Server s;
        s.pics.on_window = [&]() -> Result { if (s.pics.encoded > 0) throw std::bad_alloc(); return {}; };
        bool thrown = false;
        try { (void) s.pictures(4); } catch (const std::bad_alloc&) { thrown = true; }
        check(thrown, "a window without memory ends the engine as anywhere else");
        check(s.said.find("ENC ERR") == std::string::npos && s.pics.encoded == 1 && s.pics.done == 1 && Server::files() == 0,
              "and is no refusal of the picture; nothing is borrowed again");
    }
    {
        Server s;
        s.pics.on_window = [&]() -> Result { return s.pics.encoded > 0 ? Result{Status::Error, "the window failed"} : Result{}; };
        check(s.pictures(4) == Flow::error, "a window that fails ends the engine");
        check(count(s.said, "ERR the window failed\n") == 1 && s.said.find("ENC ERR") == std::string::npos, "with its own reason");
    }
    {   // a picture's own refusal costs its request alone
        Server s;
        s.pics.on_picture = [](int n) { if (n == 3) throw std::bad_alloc(); };
        check(s.pictures(4) == Flow::next && s.said.find("ENC ERR out of memory") != std::string::npos, "a picture without memory is refused");
        check(!s.pics.lent && s.slot().active && Server::files() == 0, "and the reply runs on");
        s.reply_right();
    }
}

void memory_that_does_not_come_back() {
    Server s;
    s.pics.on_picture = [&](int n) { s.pics.lost = n == 2; };
    const int before = s.pics.windows;
    int after = 0;
    s.pics.on_window = [&] { after += s.pics.lost; return Result{}; };
    check(s.pictures(4) == Flow::quit && s.pics.windows > before, "the engine ends in order");
    check(after == 0 && s.pics.encoded == 2 && s.said.find("\nERR ") != std::string::npos && s.said.find("ENC ERR") == std::string::npos,
          "no window runs in what is gone, and the reason is said");
}

// The input thread: a STOP from before an encode is not the encode's, one right behind it is. The engine whose input is read is a
// child of this process (`input_of_a_child`), which answers each command with the stop's state as it arrived.
int input_of_a_child() {
    Fixture f(false, 1u << 20, 1);
    Runtime& rt = *f.runtime;
    if (rt.init_protocol() != 0) return 1;
    for (std::string l; rt.next_line_within(l, 20000) == 1;) {
        if (l == "QUIT") return 0;
        if (l == "WAIT2" || l == "WAIT3") {
            const size_t want = l == "WAIT3" ? 3 : 2;
            std::unique_lock<std::mutex> lk(rt.in_mu);
            rt.in_cv.wait_for(lk, std::chrono::seconds(5), [&] { return rt.in_lines.size() >= want; });
            continue;
        }
        rt.trace_state_ = 0;
        std::printf("%s %d\n", l.c_str(), (int) (rt.stop_req.load() || rt.stdin_lost.load()));
        std::fflush(stdout);
    }
    return 1;
}

void stop_and_the_input(const std::string& self) {
    basalt::platform::PipedChild child;
    std::string err;
    check(basalt::platform::spawn_piped({self, "input"}, (folder / "child.txt").string(), child, err), "the child starts");
    const auto answer = [&](const std::string& commands, int lines) {
        check(basalt::platform::pipe_write_all(child.in_fd, commands.data(), commands.size()), "the commands are sent");
        std::string got;
        for (char c = 0; count(got, "\n") < lines && basalt::platform::pipe_read(child.out_fd, &c, 1) == 1;) got += c;
        got.erase(std::remove(got.begin(), got.end(), '\r'), got.end());
        return got;
    };
    for (const std::string command : {"ENC a b", "ENCM a b", "ENCV a b"}) {
        check(answer("STOP\n" + command + "\n", 1) == command + " 0\n", "an older stop is not the encode's");
        check(answer("STOP\nTRACE\n", 1) == "TRACE 1\n", "one that comes behind it is");
    }
    for (const std::string verb : {"BGEN", "BGENI", "SGEN", "SGENI", "GEN", "GENI"}) {
        const std::string run = verb + " 0 1 1";
        check(answer("ENC a b\n", 1) == "ENC a b 0\n" && answer("WAIT2\n" + run + "\nSTOP\nTRACE\n", 2) == run + " 1\nTRACE 1\n",
              ("a STOP behind a " + verb + " is its own").c_str());
    }
    (void) answer("QUIT\n", 0);
    check(basalt::platform::child_wait(child.child, 20000) == 0, "the child ends");
    basalt::platform::child_close(child.child);
    basalt::platform::close_fd(child.in_fd);
    basalt::platform::close_fd(child.out_fd);
}

// (last: from here on the guard finds no memory) The replies write on, and the encoder's weights stay for the next picture.
void short_of_ram() {
    Server s;   // (before that: no request is admitted at the critical level)
    basalt::platform::set_ram_reserve(1ull << 50);
    basalt::platform::start_ram_guard(1ull << 50);
    for (int i = 0; i < 500 && basalt::platform::ram_guard_level() != basalt::platform::RamLevel::Critical; ++i) std::this_thread::sleep_for(20ms);
    check(basalt::platform::ram_guard_level() == basalt::platform::RamLevel::Critical, "RAM reads critical");
    s.pics.weights = 1000;
    std::set<int> between;
    bool stay = true;
    s.pics.on_window = [&] { between.insert(s.pics.encoded); return Result{}; };
    s.pics.on_picture = [&](int) { stay = stay && s.pics.weights == 1000; };
    check(s.pictures(3) == Flow::next && count(s.said, "ENC OK ") == 3, "pictures are read at that level, as before");
    check(between.count(1), "and the reply is written on between them");
    check(stay, "the weights stay while pictures are read");
    s.pics.on_window = {};
    check(s.command("BYIELD") == Flow::next && s.f.runtime->shed_unused() && s.pics.weights == 0, "after the command the weights go back");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) return input_of_a_child();
    folder = fs::path(reinterpret_cast<const char8_t*>(basalt::platform::temp_dir().c_str())) /
             ("basalt-encode-turns-" + std::to_string(basalt::platform::process_id()));
    fs::create_directories(folder);
    if (std::freopen(out_file().string().c_str(), "wb", stdout) == nullptr) return 1;
    std::atexit(last_words);
    pictures_beside_a_reply();
    share_of_the_time();
    share_beside_commands_of_one_picture();
    share_beside_long_pictures();
    share_of_a_reply_that_ended();
    a_give_back_that_takes_long();
    video_beside_a_reply();
    stopped();
    slot_without_room();
    last_reply_ends_beside();
    failing_window();
    memory_that_does_not_come_back();
    stop_and_the_input(argv[0]);
    short_of_ram();
    std::printf("encode_turns_test: %d checks ok\n", assertions);
    return 0;
}
