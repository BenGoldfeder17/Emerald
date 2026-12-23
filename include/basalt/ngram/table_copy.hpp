// include/basalt/ngram/table_copy.hpp - the n-gram table as a file of its own.
//
// Where the process maps the model file, some systems read it only through the OS file cache (DirectFile's
// `mapped_elsewhere`), and there a row read that misses the cache waits on the drive about one page at a time. A copy
// of the table in a file that nothing maps is read around the cache, many pages at once (PleReader::open with
// `mapped_elsewhere` false).
//
// The copy's first page is a header that names the model file it was made from (size and write time) and the table's
// place in it; the rows follow, with row 0 at the same offset inside its page as in the model file. A check compares the
// header with the model file and a spread of the copy's pages with the model file's own, so a copy that is out of step
// is made again (or refused), never read.
//
// Models that hold the same table share one copy: each has its own name for it, a hard link, so the bytes stay until the
// last of them is deleted. A model takes another's copy only after every row of it was compared with its own table. What
// was compared, equal or not, is kept in a small text file beside the copy (`.same` added to its name) and holds while
// the model file's size and write time and the copy stay as they were. A copy is never written in place: a model that
// needs another one puts a new file under its own name, and the other names keep the old one.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::ngram {

/// The n-gram table inside a model file.
struct TableSource {
    std::string path;          ///< the model file
    uint64_t offset = 0;       ///< byte of row 0 in it
    uint64_t n_rows = 0;
    uint32_t row_bytes = 0;    ///< 1..4096
};

struct TableCopyOptions {
    bool make = true;                  ///< write a copy when there is none, or the one there is out of step
    uint64_t keep_free = 4ull << 30;   ///< a copy is made only when its volume keeps this much free after it
    uint32_t sample_pages = 64;        ///< the copy's pages a check compares with the model file's (at least 2)
};

struct TableCopy {
    uint64_t offset = 0;       ///< byte of row 0 in the copy
    uint64_t bytes = 0;        ///< the copy's size
    bool made = false;         ///< this call wrote it
    bool compared = false;     ///< this call compared every row of a copy with the model file
    bool shared = false;       ///< the copy was made from another model file that holds the same table
    std::string linked_with;   ///< the copy of another model this call took over; empty when it took none
    bool freed = false;        ///< it replaced a copy of the model's own, whose bytes are free again
    double seconds = 0;        ///< the time the check, and the making, took
};

/// The copy's place when none is named: beside the model file, its name with `.ngram` added.
std::string table_copy_path(const std::string& model_path);

/// Where the comparisons made for the copy at `copy_path` are kept.
std::string table_copy_notes_path(const std::string& copy_path);

/// A copy of `src`'s table at `path` that is in step with the model file: the one there, or with `opt.make` one that
/// another model of the folder made (a file there that ends in `.ngram`) when it holds the same rows, or else a new one,
/// written through a temporary file beside it that is put in place only once written, synced and checked. With
/// `opt.make` a copy of the model's own that equals another model's gives way to a link to that one. A file at `path`
/// that is not a table copy is never replaced, and the model file is only read. False, with the reason in `why`, when
/// there is no copy to read.
bool prepare_table_copy(const TableSource& src, const std::string& path, const TableCopyOptions& opt, TableCopy& out,
                        std::string& why);

}  // namespace basalt::ngram
