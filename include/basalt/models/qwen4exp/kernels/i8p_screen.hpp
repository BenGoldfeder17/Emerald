// include/basalt/models/qwen4exp/kernels/i8p_screen.hpp - the int8 output head (i8p_head.hpp) screened by a 2-bit copy of
// its rows: a verify window's columns, up to 64 a sweep, read 2 bits a weight once instead of 6 bits a weight per eight
// columns, then the rows near a column's best are scored exactly by the head's own kernel.
//
// The copy.  Row r's codes q[k] are written q[k] = g (mu[k] + D[k] (m u[k] + e[k])): g the row's rms, mu and D the mean and
// the spread of q / g over the rows at position k, u in {-1.5, -0.5, 0.5, 1.5} the two bits kept, m the row's scale that
// leaves the error e uncorrelated with the row, so that a row the window points at is not scored low.  The five positions
// where e is largest are kept beside the row, with their errors: rows of frequent tokens have a few codes far out.  With
// f[k] = D[k] x[k], itself rounded to int8 once a column (f = s' x' + e'), the logit's approximation is
// g s_row s_x (mu . x + m s' u . x' + the five e f), one int8 product of the whole row and a few products of floats.
//
// The margin.  The approximation misses the logit by g s_row s_x (e . f + m u . e'), 2043 terms of either sign whose spread
// is sigma = g s_row s_x sqrt(<e^2> |f|^2 + |e'|^2), <e^2> the row's own mean square error, stored with it.  A row's upper
// edge is its approximation and i8p_screen_sigmas(K) sigma.  The column's threshold is the K-th largest exact logit of a few
// rows with high edges: never above the K-th largest of the column, whatever the copy says.  Every row whose upper edge
// reaches it is scored exactly, however many they are.  So the K largest entries of a column, their order and their bits are
// the exact head's as long as no row's logit lies above its upper edge; every other entry is its own logit or its upper edge,
// below the threshold.  Unlike the six-bit screen's interval this is a margin, not a proof: i8p_screen_parity.cpp measures how
// far the logits get, on synthetic rows and on a pack's head with the inputs of real windows.  At run time every row scored
// exactly is held against its edge: one that comes within a fifth of the margin of it sends the window to the whole head.
// That notices a copy or a kind of input the margin does not fit; it cannot see a single row that was never scored.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The columns of one sweep of the copy.
constexpr int kI8pScreenCols = 64;
/// How far above its approximation a row's upper edge lies, in standard deviations of the copy's error.  The best row alone,
/// which is all a greedy pick needs, stands so far above the rest that a wider margin costs next to nothing.  Over 157,000
/// columns of Qwen4 and its abliterated variant (languages, code, JSON, long chats, thinking, temperature 1; 4e10 pairs) the
/// farthest logit lay at 8.1, the farthest of a column's 64 best at 7.5 and of its best row at 5.3.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr float i8p_screen_sigmas(int k) { return k <= 1 ? 14.0f : 11.0f; }
/// Whether the screen is faster than the exact head for lists of `k` rows over `ncols` columns: every column lists rows of its
/// own, some thousands each at k 20.  Measured on the N1X: the best row alone pays at any width, k 20 up to 8 columns, k 64
/// up to 6.
constexpr bool i8p_screen_pays(int k, int ncols) { return k <= 1 || (ncols <= 8 && k * ncols <= 400); }

/// Whether a head of this shape has a copy.
bool i8p_screen_supported(int n_in, int64_t n_out);
/// The copy's bytes.
size_t i8p_screen_bytes(int64_t n_out);
/// Packs the copy from the head's bit planes (i8p_pack's, with their scales).
void i8p_screen_pack(const void* planes, int n_in, int64_t n_out, void* screen, void* stream);

/// The two-stage head over any number of columns, i8p_vhead's contract with a margin in the place of its proof.  `k`
/// (device): the exact list's length, 1..kI8pKeepMax.  0: every row exact, i8p_head's bits (the screen's launches do nothing,
/// or i8p_head's does).  `scratch`: i8p_screen_scratch_bytes(), whose contents do not matter (zeros for
/// i8p_screen_fallbacks).  A window wider than eight columns with more rows near the thresholds than the whole head is worth
/// takes the whole head.
size_t i8p_screen_scratch_bytes(int64_t n_out);
void i8p_screen_vhead(const void* screen, const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y,
                      const int* k, void* scratch, void* stream);
/// The windows so far that a row near its edge sent to the whole head; negative: not read.
long i8p_screen_fallbacks(const void* scratch, void* stream);
/// The first stage alone, up to kI8pScreenCols columns: y[t * n_out + r] = row r's approximation and `sigmas` deviations
/// (negative: i8p_screen_sigmas of k).
void i8p_screen_edges(const void* screen, int n_in, int n_out, const void* x_key, int ncols, float sigmas, float* y,
                      const int* k, void* scratch, void* stream);

}  // namespace basalt::kernels
