// include/basalt/models/qwen4exp/kernels/ple_loan.hpp - the n-gram table in the GPU memory conversations do not use yet.
//
// A table read from its copy on the SSD (PleTable::read_from_copy) gets a ngram::TableLoan: one address range for the whole
// table, backed from its end by the driver's virtual memory functions, filled from the copy.  The address of a row never
// changes, so graphs captured before, during and after the filling read it; which rows are there is told to them with every
// window (ple_dev_select_rows).
#pragma once

#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/ngram/table_loan.hpp"

#include <cstdint>
#include <string>

namespace basalt::kernels {

/// Gives `table` its loan on the current device (`options.piece` is rounded up to the driver's granularity).  Nothing is taken
/// before TableLoan::start.  False with `why` when the table is not read from a copy of its own around the file cache, its
/// rows need more than their bytes to be decoded, or the device has no virtual memory management.
bool ple_loan_open(PleTable& table, ngram::LoanOptions options, std::string& why);

/// What ple_dev_select_rows takes for `table`'s loan; false without one, or on another card than `device`.
bool ple_loan_dev(const PleTable& table, int device, PleDev& d);

}  // namespace basalt::kernels
