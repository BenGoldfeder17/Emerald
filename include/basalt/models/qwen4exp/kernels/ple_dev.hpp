// include/basalt/models/qwen4exp/kernels/ple_dev.hpp - the PLE rows gathered on the GPU from the RAM table.
//
// The hash (ngram_rows) and the row decode (PleTable::read_row) run on the device, reading the `--ple-io ram` table
// through a host registration, so a window's PLE input needs no host step once its token is on the device.  The result
// is bitwise the host gather's.
#pragma once

#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <cstdint>
#include <string>

namespace basalt::kernels {

struct PleDev {
    const uint8_t* rows = nullptr;     ///< the table, device-visible
    uint64_t n_rows = 0;
    uint32_t row_bytes = 0;
    int hd = 0, fmt = -1, exl3_k = 0;
    int device = -1;                   ///< GPU ordinal when in VRAM (-1: host-mapped, portable across GPUs)
    const float* bias = nullptr;       ///< EXL3: 16 x hd, device
    const float* mul1 = nullptr;       ///< EXL3: 1021 values, device
    PleConsts consts{};
};

/// The table registered once per process (it lives as long as the process's table).  Null when the table is not in
/// host memory or VRAM, its format has no device decode, or the registration fails - the host gather then stays.
const PleDev* ple_dev_get(const PleTable& table, const PleConsts& consts, std::string& why);

/// Drops the cached PleDev entry if it points at `base` (called when a VRAM-backed PleTable closes).
void ple_dev_release(const uint8_t* base);

/// Rows of T tokens into `out` (T x 16 x hd floats, head-slowest per token, as PleTable::gather_batch).  Token t's
/// predecessors are prev2 (oldest first) followed by tokens[0 .. t).
void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream);

/// Decodes `n_rows` explicit row indices (`rows[0..n_rows)`, device-readable) into `out` (`n_rows * d.hd` floats).
void ple_dev_gather_rows(const PleDev& d, const uint32_t* rows, size_t n_rows, float* out, void* stream);

/// Whether the card decodes `table`'s rows from their stored bytes alone (PleTable::gather_packed): `d` is then what
/// ple_dev_decode_packed takes.  False for a table in GPU memory (its rows are read there) and for a format that needs
/// more than the row (EXL3: its head's bias) or has no decode on the card.
bool ple_dev_packed(const PleTable& table, PleDev& d);
/// Decodes `n_rows` rows stored one after another at `packed` (d.row_bytes each, 2-byte aligned, device-readable) into
/// `out` (`n_rows * d.hd` floats): bit for bit what PleTable::gather_rows returns for them.
void ple_dev_decode_packed(const PleDev& d, const uint8_t* packed, size_t n_rows, float* out, void* stream);

/// Rows a table lent to the card (kernels/ple_loan.hpp) holds in part.  `sel` is the first row it holds, then `n_rows` row
/// numbers (all device-readable, read when the launch runs): a number from the first on is decoded where the table has it on
/// the card (`d.rows` is row 0's address there), any other row i is the host's: stored bytes at `host` + i * d.row_bytes when
/// `packed`, else d.hd floats at i * d.hd.  Into `out`, as the other gathers.  A captured launch serves every later window.
void ple_dev_select_rows(const PleDev& d, const uint32_t* sel, const void* host, bool packed, size_t n_rows, float* out,
                         void* stream);
/// The words of `sel` for `n_rows` rows.
inline size_t ple_dev_select_words(size_t n_rows) { return 1 + n_rows; }

/// Synchronous host fallback for a VRAM-backed table: uploads `h_rows`, decodes on GPU, and copies `h_out` back.
bool ple_dev_gather_rows_host(const PleDev& d, const uint32_t* h_rows, size_t n_rows, float* h_out, std::string& err);

}  // namespace basalt::kernels
