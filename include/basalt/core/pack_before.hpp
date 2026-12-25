// include/basalt/core/pack_before.hpp - a model file as it was before a section was added to it in place.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core {

/// What a model file's identity read of it before a section was added in place: its size, and its first and last sample. The
/// samples between lie in sections that stayed.
struct PackBefore {
    uint64_t bytes = 0;                ///< 0: nothing was added
    std::vector<uint8_t> head, tail;
};

}  // namespace basalt::core
