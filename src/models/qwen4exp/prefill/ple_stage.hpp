// src/models/qwen4exp/prefill/ple_stage.hpp - the two page-locked host buffers a chunk's n-gram rows pass through: what is
// written into them, and how many bytes that takes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::prefill::detail {

/// What a chunk writes into its host buffer.
enum class PleFeed {
    Tokens,    ///< the token ids: the card hashes them and reads the rows from a table it can reach (ple_dev)
    Packed,    ///< the rows as the table stores them (IQ4_NL: 18 bytes for 32 values): the card decodes them after the upload
    Decoded,   ///< the rows as FP32: a format the card does not decode, or a buffer that could not be page-locked
};

/// The bytes one buffer holds for a chunk of `rows` tokens: `packed_token` a token's rows as stored, `n_embd` its decoded
/// values.  The token ids start with the two before the chunk.
inline size_t ple_stage_bytes(PleFeed feed, int64_t rows, size_t packed_token, int64_t n_embd) {
    if (rows <= 0) return 0;
    switch (feed) {
    case PleFeed::Tokens: return ((size_t) rows + 2) * sizeof(int32_t);
    case PleFeed::Packed: return (size_t) rows * packed_token;
    default: return (size_t) rows * (size_t) n_embd * sizeof(float);
    }
}

/// The bytes that say which of `rows` tokens' rows (`heads` each) the card has itself (ple_dev_select_rows): the first such
/// row's number, then every row's.
inline size_t ple_select_bytes(int64_t rows, int heads) { return rows > 0 ? (1 + (size_t) rows * (size_t) heads) * sizeof(uint32_t) : 0; }

/// The tokens the buffers are made for at the start: the longest chunk a read takes when the caller named it
/// (`read_rows`, 0: not named), at most the largest one the prompt path is laid out for.  A longer chunk grows them.
inline int64_t ple_stage_rows(int64_t chunk, int64_t read_rows) {
    return read_rows > 0 ? std::min(read_rows, chunk) : chunk;
}

}  // namespace basalt::prefill::detail
