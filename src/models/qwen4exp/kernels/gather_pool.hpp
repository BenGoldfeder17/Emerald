// src/models/qwen4exp/kernels/gather_pool.hpp - the threads that share a batch gather's rows (ngram.cpp).
#pragma once

#include <atomic>
#ifdef BASALT_PLE_CAPTURE_SEAM
#include <chrono>
#endif
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

namespace basalt::kernels {

// A few persistent helper threads that split a batch gather's rows (the rows are independent pure reads and decodes,
// so any split gives the same bytes).  The caller works too and waits on a counter; the threads sleep between calls.
//
// Every gather owns its claim state (a GatherJob): run() publishes it under mu and waits on ITS counters, and a
// helper copies the job pointer under mu and claims on that job's own counters.  A helper descheduled between
// waking and its first claim therefore claims the exhausted job of the generation it woke for - every one of its
// chunks is taken - and returns to the park without touching that gather's context, a stack local of the caller
// that is already dead.  No counter is shared between generations, so there is nothing to reset and no captured
// generation can outlive its gather.
struct GatherJob {
    void (*fn)(const void*, size_t) = nullptr;
    const void* ctx = nullptr;
    size_t n = 0;
    std::atomic<size_t> next{0}, done{0};
};

struct GatherPool {
    static constexpr int kHelpers = 3;
    std::mutex mu;
    std::condition_variable cv;
    uint64_t gen = 0;
    std::shared_ptr<GatherJob> cur;
    // Keeps one gather's run() body away from another's for throughput (the helpers stay on a single split);
    // correctness does not rest on it - concurrent gathers are safe by construction above.
    std::mutex call_mu;
#ifdef BASALT_PLE_CAPTURE_SEAM
    // Test seam: a helper sleeps this long after capturing a generation and before its first claim, widening
    // the window in which a capture can overlap the next gather (0 = off).
    static inline std::atomic<double> capture_delay_us{0};
#endif
    GatherPool() {
        for (int i = 0; i < kHelpers; ++i)
            std::thread([this] {
                uint64_t seen = 0;
                for (;;) {
                    std::shared_ptr<GatherJob> job;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return gen != seen; });
                        seen = gen;
                        job = cur;
                    }
#ifdef BASALT_PLE_CAPTURE_SEAM
                    const double delay = capture_delay_us.load();
                    if (delay > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::micro>(delay));
#endif
                    for (size_t c; (c = job->next.fetch_add(1)) < job->n;) {
                        job->fn(job->ctx, c);
                        // The job's shared_ptr copy keeps it alive across this notify: the caller may have
                        // returned already.
                        if (job->done.fetch_add(1) + 1 == job->n) job->done.notify_one();
                    }
                }
            }).detach();
    }
    void run(void (*f)(const void*, size_t), const void* ctx, size_t n) {
        std::lock_guard<std::mutex> call(call_mu);
        auto job = std::make_shared<GatherJob>();
        job->fn = f;
        job->ctx = ctx;
        job->n = n;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur = job;
            ++gen;
        }
        cv.notify_all();
        for (size_t c; (c = job->next.fetch_add(1)) < n;) {
            f(ctx, c);
            if (job->done.fetch_add(1) + 1 == n) job->done.notify_one();
        }
        // The caller worked chunks too; the wait parks on the completion counter (C++20 atomic wait) rather
        // than spinning, so a descheduled helper costs the caller nothing and no timer granularity is tuned.
        for (size_t d; (d = job->done.load()) < n;) job->done.wait(d);
    }
};
inline GatherPool& gather_pool() { static GatherPool* p = new GatherPool; return *p; }

}  // namespace basalt::kernels
