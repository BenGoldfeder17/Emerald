// src/core/copy_crew.cpp - see copy_crew.hpp.
#include "basalt/core/copy_crew.hpp"

#include "basalt/platform/compiler.hpp"
#include "basalt/platform/refused.hpp"

#include <algorithm>
#include <cstring>
#include <system_error>

namespace basalt::core {
namespace {

constexpr uint32_t kMaxPieces = 0xffff;

}  // namespace

void CopyCrew::start(int helpers) {
    try {
        while ((int) threads_.size() < helpers) threads_.emplace_back([this] { work(); });
    } catch (const std::system_error&) {   // no more threads: the caller copies alone, or with those that started
    }
}

void CopyCrew::stop() {
    quit_.store(true, std::memory_order_release);
    calls_.fetch_add(1, std::memory_order_release);
    calls_.notify_all();
    for (std::thread& t : threads_) t.join();
    threads_.clear();
    quit_.store(false, std::memory_order_relaxed);
}

// Copies the next piece; false when none is left.
bool CopyCrew::take() {
    uint64_t h = head_.load(std::memory_order_acquire);
    for (;;) {
        if ((h & 0xffff) >= (h >> 16 & 0xffff)) return false;
        // a claim that succeeds belongs to the call under way, whose pieces stay until this one is counted
        if (head_.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire)) break;
    }
    const Copy& p = pieces_[(size_t) (h & 0xffff)];
    std::memcpy(p.dst, p.src, (size_t) p.bytes);
    done_.fetch_add(1, std::memory_order_release);
    return true;
}

void CopyCrew::work() {
    uint32_t seen = 0;
    for (;;) {
        calls_.wait(seen, std::memory_order_acquire);
        if (quit_.load(std::memory_order_acquire)) return;
        seen = calls_.load(std::memory_order_acquire);
        while (take()) {}
    }
}

void CopyCrew::run(const std::vector<Copy>& copies) {
    size_t at = 0;
    uint64_t from = 0;   // of copies[at]
    while (at < copies.size()) {
        pieces_.clear();
        const size_t first = at;
        const uint64_t first_from = from;
        if (!platform::with_host_memory([&] {
                for (; at < copies.size() && pieces_.size() < kMaxPieces;) {
                    const Copy& c = copies[at];
                    const uint64_t n = std::min(kPiece, c.bytes - from);
                    if (n > 0) pieces_.push_back({c.dst + from, c.src + from, n});
                    from += n;
                    if (from >= c.bytes) ++at, from = 0;
                }
            })) {   // no memory for the list: the caller copies what is left alone
            for (at = first, from = first_from; at < copies.size(); ++at, from = 0) {
                const Copy& c = copies[at];
                if (c.bytes > from) std::memcpy(c.dst + from, c.src + from, (size_t) (c.bytes - from));
            }
            return;
        }
        const uint32_t n = (uint32_t) pieces_.size();
        if (n == 0) return;
        done_.store(0, std::memory_order_relaxed);
        const uint64_t epoch = (head_.load(std::memory_order_relaxed) >> 32) + 1;
        head_.store(epoch << 32 | (uint64_t) n << 16, std::memory_order_release);
        if (n > 1 && !threads_.empty()) {
            calls_.fetch_add(1, std::memory_order_release);
            calls_.notify_all();
        }
        while (take()) {}
        while (done_.load(std::memory_order_acquire) != n) platform::cpu_relax();
    }
}

}  // namespace basalt::core
