// include/basalt/model/others_turn.hpp - the turn of the other sessions' decode windows inside a prompt chunk.
#pragma once

namespace basalt::model {

/// What PrefillRequest::others_turn did: no window was due or could run, windows ran, or one failed (its error is out).
enum class OthersTurn { None, Ran, Failed };

}  // namespace basalt::model
