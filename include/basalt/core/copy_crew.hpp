// include/basalt/core/copy_crew.hpp - a few threads that copy blobs side by side and sleep between two calls.
//
// For copies out of a mapped file that must be in place before a kernel goes on: most of their time is page faults, which
// several threads take at once. The caller copies too, so a call whose bytes are at hand does not wait for a sleeper.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class CopyCrew {
public:
    struct Copy {
        uint8_t* dst = nullptr;
        const uint8_t* src = nullptr;
        uint64_t bytes = 0;
    };
    /// A blob is cut in pieces of this size, which the threads take one after another.
    static constexpr uint64_t kPiece = 512ull << 10;

    CopyCrew() = default;
    ~CopyCrew() { stop(); }
    CopyCrew(const CopyCrew&) = delete;
    CopyCrew& operator=(const CopyCrew&) = delete;

    /// `helpers` threads beside the caller's own (fewer when the system gives no more; none is allowed).
    void start(int helpers);
    void stop();
    int helpers() const { return (int) threads_.size(); }
    /// Every copy done when it returns. One caller at a time.
    void run(const std::vector<Copy>& copies);

private:
    void work();
    bool take();

    std::vector<std::thread> threads_;
    std::vector<Copy> pieces_;
    /// epoch << 32 | pieces << 16 | next piece: a claim made for an earlier call fails, whatever that thread was doing.
    std::atomic<uint64_t> head_{0};
    std::atomic<uint32_t> done_{0};
    std::atomic<uint32_t> calls_{0};   ///< the sleepers wait on it
    std::atomic<bool> quit_{false};
};

}  // namespace basalt::core
