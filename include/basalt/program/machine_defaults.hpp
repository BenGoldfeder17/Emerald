// include/basalt/program/machine_defaults.hpp - what a start chooses by itself on a laptop whose GPU is part of the
// processor, under Windows, for the settings nobody gave.
//
// Such a machine has little RAM beside the GPU's own share, and the CPU cores and the GPU share one power budget. The
// flags' general defaults (data/flags.toml) are for a desktop card: they leave Windows 2 GiB, keep one core busy while it
// waits for the GPU, and copy known text a few tokens at a time. The choice needs the main card, so the start makes it
// once the cards are chosen (cli/gpu.cpp), --gpu-plan's dry run included. A setting that was given is never changed.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/options.hpp"

#include <cstdint>
#include <string>

namespace basalt::program {

inline constexpr int64_t kLaptopRamReserveMib = 4096;

/// Fills in what was not given. `integrated_windows`: the main card is an integrated GPU and the OS is Windows; `cards`:
/// how many cards the start uses. Returns the settings chosen, as flags with their values ("" when there is none).
inline std::string choose_machine_defaults(CommonOptions& o, const model::ModelAdapter* adapter, bool integrated_windows,
                                           size_t cards) {
    std::string chosen;
    if (!integrated_windows) return chosen;
    const auto say = [&chosen](const std::string& words) { chosen += (chosen.empty() ? "" : ", ") + words; };
    if (!o.ram_reserve_given) {
        o.ram_reserve_mib = kLaptopRamReserveMib;
        platform::set_ram_reserve((uint64_t) o.ram_reserve_mib << 20);
        say("--ram-reserve-mib " + std::to_string(o.ram_reserve_mib));
    }
    if (!o.gpu_wait_given) {
        o.gpu_wait = "lazy";
        say("--gpu-wait lazy");
    }
    // the wide windows only copy: they need prompt lookup, and a drafter for the text that repeats nothing (planned_spec:
    // the pack has one). A cap on the drafter's own windows says how wide the user wants them.
    const int rows = adapter != nullptr ? adapter->widest_copy_window(o) : 0;
    if (rows > 0 && o.serve && cards == 1 && !o.spec_given && o.suffix_draft > 0 && o.mtp_max_t == 0 && o.spec_oracle.empty() &&
        adapter->planned_spec(o) >= 2) {
        o.spec = rows;
        o.spec_given = true;   // from here on it is the --spec of this start: the model's own default does not replace it
        say("--spec " + std::to_string(rows));
    }
    return chosen;
}

}  // namespace basalt::program
