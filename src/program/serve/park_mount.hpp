// src/program/serve/park_mount.hpp - what becomes of a parked conversation whose restore the KV pool refused.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <cstddef>
#include <optional>
#include <utility>

namespace basalt::program::serve {

/// A refused image back to the tier it came from; `incoming` is empty after it, also when the tier does not take the image
/// back: the request reads its prompt.
inline void repark_refused(core::ConversationCache& cache, std::optional<core::SavedConversation>& incoming,
                           std::size_t slots) {
    if (incoming->from_slot) cache.put_slot(std::move(*incoming), slots);
    else (void) cache.put(std::move(*incoming));
    incoming.reset();
}

}  // namespace basalt::program::serve
