// include/basalt/platform/helper_thread.hpp - a helper thread that starts while the engine works, and how its start is refused.
//
// A thread takes memory before its first statement: the part of its stack it uses, its thread-local data, the C++ runtime's
// records. Windows and the runtime cannot report a refusal there: they end the process or let the thread wait. So a thread
// that starts for a request is asked for first, on the thread that starts it, where a refusal can be borne (refused.hpp).
#pragma once

#include "basalt/platform/refused.hpp"

#include <semaphore>
#include <thread>
#include <utility>

namespace basalt::platform {

/// Whether the host has the memory now that a thread takes until its work begins. Always true where a thread's stack is not
/// charged when it starts.
bool room_for_a_thread() noexcept;

/// Starts `work` on a thread that can bear refusals (`ready_for_refusals`) and returns once it can, so that several started in a
/// row do not take each other's memory. Throws what `with_host_memory` catches when the host does not give a thread its memory.
template <class Work>
std::thread start_helper(Work work) {
    if (!room_for_a_thread()) throw std::bad_alloc();
    std::binary_semaphore ready{0};
    std::thread thread([&ready, work = std::move(work)]() mutable {
        ready_for_refusals();
        ready.release();
        work();
    });
    ready.acquire();
    return thread;
}

}  // namespace basalt::platform
