// include/basalt/platform/machine_facts.hpp - what a report about the computer says of it (`basalt doctor --report`), and
// the names that must never be in one.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt::platform {

/// The maker and the model as the firmware states them; empty where it does not. No serial number is read.
struct ComputerModel {
    std::string maker, model;
};
ComputerModel computer_model();

/// The page file in bytes: its size now and what it may still grow by. nullopt where there is no commit limit.
struct PageFile {
    uint64_t bytes = 0, growth = 0;
};
std::optional<PageFile> page_file();

/// The user's name, the name of their folder, the computer's names and its domain's, as far as the system gives them.
std::vector<std::string> personal_names();

/// The final folder name of a home directory path, with any trailing `/` or `\` stripped; empty when there is none.
std::string home_leaf_name(std::string home);

/// The user's own folder, as Python's Path.home() finds it; empty when unknown.
std::string home_dir();

}  // namespace basalt::platform
