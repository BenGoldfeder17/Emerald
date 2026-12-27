// include/basalt/kernels/host_wait.cuh - a kernel's wait for a word the host writes, with an end.
//
// A window's kernels wait for the host's answers (the CPU experts, the n-gram rows) in mapped memory. If the process dies inside
// a window - killed, crashed, its console closed - the answer never comes. Without an end the kernel then spins for good: on
// Windows the dead process keeps its RAM and VRAM and the card runs at 100% until the machine restarts. So the wait gives up
// after kHostWaitNs, and through the sticky word (wait_abort.hpp) every later wait of this kind then ends at once: the graph
// runs out and the process goes away. A live host that takes longer loses the window and has to be restarted, whatever
// --stall-seconds allows, so the time is far above any answer from a slow drive. Without a word there is no end: nobody
// would learn that the wait gave up.
//
// The time is counted from look to look, and one look never counts for more than kHostWaitLookNs: a laptop that sleeps in the
// middle of a reply (the GPU's clock runs on, or starts again) has not waited those hours, and its host answers after waking.
#pragma once

#include "basalt/kernels/wait_abort.hpp"

#include <cstdint>

namespace basalt::kernels {

constexpr unsigned long long kHostWaitNs = 600000000000ull;
constexpr unsigned long long kHostWaitLookNs = 1000000000ull;

/// The waiting time between two looks at the GPU's clock.
__host__ __device__ constexpr unsigned long long host_wait_passed(unsigned long long before, unsigned long long now) {
    return now - before < kHostWaitLookNs ? now - before : kHostWaitLookNs;   // (a clock that went back wraps to a large number)
}

template <unsigned long long BoundNs>
static __device__ __noinline__ bool host_wait_give_up(unsigned long long* word, unsigned long long waited, unsigned long long code) {
    return wait_give_up_inline(word, waited, BoundNs, code);
}

/// Until `ready()`: polls it every `nap` ns. `word`: wait_abort_device_word(). Only a test gives another bound.
template <unsigned long long BoundNs = kHostWaitNs, class Ready>
__device__ __forceinline__ void host_wait(Ready&& ready, unsigned long long* word, unsigned kind, unsigned nap = 64) {
    unsigned long long last = 0, waited = 0;
    for (unsigned spins = 1; !ready(); ++spins) {
        __nanosleep(nap);
        if ((spins & 1023u) != 0u) continue;
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (last != 0) waited += host_wait_passed(last, now);
        last = now;
        if (word != nullptr && waited >= kWaitPollNs && host_wait_give_up<BoundNs>(word, waited, wait_abort_code_of(kWaitHostAnswer, kind, 0u, 0u))) return;
    }
}

}  // namespace basalt::kernels
