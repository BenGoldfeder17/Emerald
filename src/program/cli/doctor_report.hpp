// src/program/cli/doctor_report.hpp - the text of `basalt doctor --report`: a short description of the computer, of the
// settings that matter for memory and of what the engine makes of them, for the owner to post in public.
//
// Privacy: nothing is passed on as it was read. A setting is printed only when its name is in a fixed list, and its value
// only as a number or a word of a second list; a plan and a log give numbers; a model is named from a list of known files.
// The only free words are what the firmware and the drivers call the hardware, and hardware_name() checks those. So a path,
// a name, a key, an address or a prompt has no way into the text, also not through an error message.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace basalt::program::cli {

/// The computer, as it was read. Bytes; 0 and empty are unknown.
struct ReportMachine {
    std::string version, commit;
    std::string maker, model;
    std::string gpu;
    uint64_t gpu_share = 0;
    std::string driver;
    int driver_cuda = 0;                         ///< as cudaDriverGetVersion gives it
    uint64_t ram_total = 0, ram_free = 0;
    std::optional<uint64_t> page_file, page_growth, commit_free;
    std::vector<std::string> private_names;      ///< the user's and the computer's: a hardware name with one of them is not printed
};

/// What the report asks about the models. A function that throws or has no answer makes its line "not known".
struct ReportSource {
    std::optional<std::string> config;           ///< the text of the config file; nullopt when there is none
    std::string model;                           ///< a pack named on the command line instead of a config
    /// The architecture of the pack, one of those this build has; empty when the file is not there or is no pack of theirs.
    std::function<std::string(const std::string& model)> arch;
    /// Whether a model of `arch` takes the engine flag `--name`.
    std::function<bool(const std::string& flag, const std::string& arch)> takes;
    /// What the engine prints for `--gpu-plan` with these flags.
    std::function<std::string(const std::string& model, const std::vector<std::string>& words)> plan;
    /// The engine log of the model's last starts (its end is enough); empty without one.
    std::function<std::string(const std::string& model)> log;
    /// The free space on the drive of `model`; an empty name asks for the drive of the installation.
    std::function<uint64_t(const std::string& model)> disk_free;
};

/// The report: plain ASCII lines, the same for the same computer except for what is free at the moment.
std::string report_text(const ReportMachine& m, const ReportSource& s);

/// `raw` when it is a plain name of a device: letters, digits and a few signs, at most 80 of them, no path, and none of
/// `private_names` in it. Else "not known".
std::string hardware_name(const std::string& raw, const std::vector<std::string>& private_names);

/// The name of the folder in ~/.cache/basalt that belongs to a pack, as serve/engine/modelfile.py (cache_dir) makes it from
/// the pack's header (its first 64 KiB). `before` is the header the pack had before a drafter was added, or empty. An empty
/// answer when `head` is no header.
std::string pack_cache_name(const std::string& head, const std::string& before);

}  // namespace basalt::program::cli
