// include/basalt/core/lent_memory.hpp - device memory that is in use only while nothing else wants it.
//
// A holder (the n-gram table's part in GPU memory, ngram::TableLoan) fills memory that is free anyway and gives it back in
// pieces.  Two rules keep the rest of the engine as it is without a holder:
//
//   * the held bytes count as free: gpu_mem_info adds them, so every plan and every fit test decides as if they were;
//   * whoever takes device memory says so first (`device_memory_wanted`), and the holder then gives back what the take and
//     its own margin lack.  The driver's virtual memory functions (core/vmm.cpp), behind every KV page and every expert
//     cache segment, say it themselves; a large cudaMalloc says it where it is made.  Small ones live in the margin.
//
// One holder, on one card.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>

namespace basalt::core {

/// How memory is wanted.
enum class LentAsk {
    Take,      ///< it is taken next
    Ready,     ///< that much is taken soon, in parts that ask again each: one give-back instead of one a part
    Refused,   ///< the driver just said it has none, whatever it reports as free
    Host,      ///< not device memory: what the host can commit, where device memory is charged there too (Windows)
};

class LentMemory {
public:
    /// Gives back what is needed for `bytes` more to be taken.  Returns once the memory is the device's again, on the thread
    /// that captures graphs and launches work; from another one it comes soon after (ngram::TableLoan::want).
    using Give = void (*)(void* self, uint64_t bytes, LentAsk how);

    static LentMemory& get() {
        static LentMemory m;
        return m;
    }
    void set_holder(Give give, void* self) {
        const std::lock_guard<std::mutex> lk(mu_);
        give_ = give;
        self_ = self;
        held_ = true;
    }
    /// Ends the holder's part; no call into it runs any more.  It still takes what it holds off the count itself.
    void clear_holder(void* self) {
        const std::lock_guard<std::mutex> lk(mu_);
        if (self_ != self) return;
        give_ = nullptr;
        self_ = nullptr;
        held_ = false;
    }
    uint64_t bytes() const { return bytes_.load(std::memory_order_relaxed); }
    void add(uint64_t b) { bytes_.fetch_add(b); }
    void sub(uint64_t b) { bytes_.fetch_sub(b); }

    void wanted(uint64_t b, LentAsk how) {
        if (!held_.load(std::memory_order_relaxed) || own()) return;
        const std::lock_guard<std::mutex> lk(mu_);
        if (give_ != nullptr) give_(self_, b, how);
    }
    /// While one lives, this thread's own takes are the holder's and ask nobody.
    struct Own {
        bool was = own();
        Own() { own() = true; }
        ~Own() { own() = was; }
    };

private:
    static bool& own() {
        thread_local bool v = false;
        return v;
    }
    std::mutex mu_;
    Give give_ = nullptr;
    void* self_ = nullptr;
    std::atomic<bool> held_{false};   // there is a holder
    std::atomic<uint64_t> bytes_{0};
};

/// `bytes` of device memory are about to be taken on the current device.
inline void device_memory_wanted(uint64_t bytes) { LentMemory::get().wanted(bytes, LentAsk::Take); }
/// They are about to be taken in parts, each of which says so itself.
inline void device_memory_expected(uint64_t bytes) { LentMemory::get().wanted(bytes, LentAsk::Ready); }
/// `need` bytes of what the host can commit are wanted and `have` are there: whether lent device memory makes up the rest, which
/// is then given back, or soon will be when this is not the engine's thread.  False, and nothing given, where it is too little.
inline bool lent_memory_covers(uint64_t need, uint64_t have) {
    if (need <= have || LentMemory::get().bytes() < need - have) return false;
    LentMemory::get().wanted(need, LentAsk::Host);
    return true;
}
/// `take`, which returns whether it got `bytes` of device memory: said first, and tried once more when it was refused while a
/// holder has some.
template <class Take>
bool take_device_memory(uint64_t bytes, Take&& take) {
    device_memory_wanted(bytes);
    if (take()) return true;
    if (LentMemory::get().bytes() == 0) return false;
    LentMemory::get().wanted(bytes, LentAsk::Refused);
    return take();
}

}  // namespace basalt::core
