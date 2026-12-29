// include/basalt/spec/drawn_rows.hpp - how the rows of a sampled window are drawn when a grammar or the script filter refuses
// tokens.
#pragma once

#include <cstddef>
#include <vector>

namespace basalt::spec {

/// Counts how often each row of a window is drawn again, by the script filter or the grammar: every draw takes a random
/// number of its own (ModelSession::resample_row's attempt).
class RowRedraws {
public:
    int next(int row) {
        if ((size_t) row >= n_.size()) n_.resize((size_t) row + 1, 0);
        return ++n_[(size_t) row];
    }

private:
    std::vector<int> n_;   // (empty, and no allocation, in a window without a refused token)
};

}  // namespace basalt::spec
