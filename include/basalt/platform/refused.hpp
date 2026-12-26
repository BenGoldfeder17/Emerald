// include/basalt/platform/refused.hpp - what a refused host allocation looks like, and the scope that ends at one.
//
// Windows refuses host memory once RAM plus page file is used up, while RAM may still look free (memory.hpp). An
// allocation then throws std::bad_alloc, and starting a thread, whose stack is memory too, throws std::system_error.
// Work the engine can go on without (a conversation's parking, a checkpoint, a disk read, a picture) runs in
// `with_host_memory`, so a refusal ends that work and not the engine.
//
// What is said about a refusal is said after the scope, never in a catch block: the block runs on top of the stack of the
// throw, and with nothing left to give Windows ends the process (0xC00000FD) whose stack needs one more page.
#pragma once

#include <new>
#include <string>
#include <system_error>
#include <utility>

namespace basalt::platform {

/// Whether `e` says that the system had no memory (or no thread) to give.
inline bool host_refused(const std::system_error& e) {
    return e.code() == std::errc::resource_unavailable_try_again || e.code() == std::errc::not_enough_memory;
}

/// For the start of a thread that catches refusals (`with_host_memory`, or a catch of its own), while there is memory:
/// takes what a throw needs, some pages of the thread's stack and the C++ runtime's record of the exception in flight.
/// Without that record the first throw of a thread ends the process, whatever would catch it. The main thread has it.
void ready_for_refusals();

/// Runs `work`; false when the host refused it memory. What `work` changed before that stays as it is, so it must
/// leave what others read whole at any allocation. Every other exception passes through.
template <class Work>
bool with_host_memory(Work&& work) {
    try {
        std::forward<Work>(work)();
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    } catch (const std::system_error& e) {
        if (!host_refused(e)) throw;
        return false;
    }
}

/// `out` takes `text`, or is empty when the host refused it the memory: for the reason of a refusal, which must not
/// throw a second one.
inline void set_text(std::string& out, const char* text) noexcept {
    if (!with_host_memory([&] { out = text; })) out.clear();
}

}  // namespace basalt::platform
