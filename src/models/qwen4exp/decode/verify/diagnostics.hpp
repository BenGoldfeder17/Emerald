#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include <cstdio>
#include <string>

namespace basalt::core::verify_detail {
constexpr int kLiveMax = 16;
void register_live_verifier(Verifier* v);
void unregister_live_verifier(Verifier* v);
void diag_active_verifier(std::FILE* f);
void release_live_verifiers(std::FILE* f);
std::string released_note(bool drained);
}
