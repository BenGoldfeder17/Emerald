// tests/kernels/host_wait_end_test.cu - a kernel's wait for the host (host_wait.cuh) ends through the GPU's clock when nobody
// answers, and the time a laptop sleeps does not count.
//
//     host_wait_end_test                    (the paths, with a bound of 200 ms)
//     host_wait_end_test --unanswered S     (S = 3 or 15: prints "waiting" and leaves one kernel waiting that long, for a script
//                                            that kills this process in the wait and looks at the GPU)
//
// No wait here depends on the bound alone: each also ends after kMostPolls polls.
#include "basalt/kernels/host_wait.cuh"
#include "basalt/kernels/wait_abort.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

namespace bk = basalt::kernels;
using Clock = std::chrono::steady_clock;

constexpr unsigned long long kSecond = 1000000000ull;
static_assert(bk::kHostWaitNs == 600 * kSecond, "far above any answer from a slow drive");
static_assert(bk::host_wait_passed(5 * kSecond, 5 * kSecond + 70000) == 70000, "an ordinary look counts in full");
static_assert(bk::host_wait_passed(5 * kSecond, 8 * 3600 * kSecond) == bk::kHostWaitLookNs, "a night asleep counts as one look");
static_assert(bk::host_wait_passed(5 * kSecond, 1 * kSecond) == bk::kHostWaitLookNs, "a clock that starts again does not end the wait");

struct Bell {
    uint32_t flag = 0, polls = 0, capped = 0, done = 0;
};

template <unsigned long long BoundNs>
__global__ void wait_kernel(Bell* bell, unsigned most_polls, unsigned long long* word) {
    const volatile uint32_t* const flag = &bell->flag;
    unsigned polls = 0;
    bool capped = false;
    bk::host_wait<BoundNs>([&] {
        if (*flag != 0) return true;
        capped = ++polls >= most_polls;
        return capped;
    }, word, 9u);
    bell->polls = polls;
    bell->capped = capped ? 1 : 0;
    __threadfence_system();
    bell->done = 1;
}

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("host_wait_end_test: %s: %s\n", what, cudaGetErrorString(e));
    std::fflush(stdout);
    std::_Exit(1);
}

int g_fail = 0;
void check(bool ok, const char* what, double ms, const Bell& b) {
    std::printf("  %-66s %s (%.1f ms, %u polls)\n", what, ok ? "ok" : "FAIL", ms, b.polls);
    if (!ok) ++g_fail;
}

struct Rig {
    Bell *h = nullptr, *d = nullptr;
    cudaStream_t s = nullptr;
    Rig() {
        ck(cudaHostAlloc((void**) &h, sizeof(Bell), cudaHostAllocMapped), "bell");
        ck(cudaHostGetDevicePointer((void**) &d, h, 0), "bell alias");
        ck(cudaStreamCreate(&s), "stream");
    }
    // ms until the kernel has ended; the host answers after `answer_ms` (never: < 0)
    template <unsigned long long BoundNs>
    double run(unsigned most_polls, unsigned long long* word, int answer_ms, bool say = false) {
        *h = Bell{};
        const Clock::time_point t0 = Clock::now();
        const auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
        wait_kernel<BoundNs><<<1, 1, 0, s>>>(d, most_polls, word);
        ck(cudaGetLastError(), "launch");
        cudaError_t q = cudaStreamQuery(s);
        if (say) {
            std::printf("waiting\n");
            std::fflush(stdout);
        }
        for (; q == cudaErrorNotReady; q = cudaStreamQuery(s)) {
            if (answer_ms >= 0 && ms() > answer_ms) *(volatile uint32_t*) &h->flag = 1;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ck(q, "wait");
        return ms();
    }
};

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    bk::wait_abort_init();
    bk::wait_abort_clear();
    unsigned long long* const word = bk::wait_abort_device_word();
    if (word == nullptr) { std::printf("host_wait_end_test: no abort word\n"); return 1; }
    Rig r;
    if (argc > 2 && std::strcmp(argv[1], "--unanswered") == 0) {
        constexpr unsigned kMostPolls = 400000000u;   // at 64 ns or more a poll: 25 s at the least, minutes at the most
        const int s = std::atoi(argv[2]);
        if (s != 3 && s != 15) { std::printf("host_wait_end_test: --unanswered 3 or 15\n"); return 2; }
        const double ms = s == 3 ? r.run<3 * kSecond>(kMostPolls, word, -1, true) : r.run<15 * kSecond>(kMostPolls, word, -1, true);
        std::printf("ended after %.0f ms, %u polls%s\n", ms, r.h->polls, r.h->capped ? " (by the polls)" : "");
        return 0;
    }
    constexpr unsigned kMostPolls = 40000000u;
    constexpr unsigned long long kBound = kSecond / 5;
    std::printf("host_wait_end_test:\n");
    double ms = r.run<kBound>(kMostPolls, word, 20);
    check(!r.h->capped && r.h->done && bk::wait_abort_code() == 0, "an answer after 20 ms: no wait gave up", ms, *r.h);

    ms = r.run<kBound>(kMostPolls, word, -1);
    const std::string who = bk::wait_abort_text(bk::wait_abort_code());
    check(!r.h->capped && r.h->done && ms >= 200, "no answer: the GPU's clock ends the wait after its bound", ms, *r.h);
    check(who.rfind("the host's answer: kind 9", 0) == 0, ("the word says who gave up: " + who).c_str(), ms, *r.h);

    ms = r.run<kBound>(kMostPolls, word, -1);
    check(!r.h->capped && r.h->done && ms < 150, "the next wait ends at once, through the word", ms, *r.h);
    bk::wait_abort_clear();

    ms = r.run<kBound>(kMostPolls, nullptr, 400);
    check(!r.h->capped && r.h->done && ms >= 390 && bk::wait_abort_code() == 0, "without a word the wait goes on until the answer", ms, *r.h);
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
