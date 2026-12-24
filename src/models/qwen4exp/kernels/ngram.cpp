// src/models/qwen4exp/kernels/ngram.cpp - the PLE n-gram hash and the IQ4_NL table read.
//
// See include/basalt/models/qwen4exp/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_table.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/table_copy.hpp"
#include "basalt/ngram/table_loan.hpp"
#include "gather_pool.hpp"
#include <cuda_runtime.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <bit>
#include <limits>
#include <mutex>
#include <memory>
#include <vector>
#include <stdexcept>
#include "basalt/log.hpp"


namespace basalt::kernels {

PleConsts ple_artifact_consts() {
    // the GGUF metadata, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

std::string ple_consts_from_meta(const GgufFile& g, PleConsts& out) {
    auto array = [&](const char* key, int want, uint64_t* into) -> std::string {
        const MetaValue* v = g.get(key);
        if (!v || v->type != MetaType::ARRAY) return std::string("missing ") + key;
        if (v->items.size() != (size_t) want)
            return std::string(key) + " has " + std::to_string(v->items.size()) + " values, the engine hashes " + std::to_string(want);
        for (int i = 0; i < want; ++i) into[i] = v->items[(size_t) i].u;
        return {};
    };
    PleConsts c{};
    for (const std::string& e : {array("qwen4exp.ple.layer_multipliers", NGRAM_SIZE, c.mult),
                                array("qwen4exp.ple.head_vocab_sizes", PLE_N_HEADS, c.vocab),
                                array("qwen4exp.ple.head_offsets", PLE_N_HEADS, c.offset)})
        if (!e.empty()) return e;
    if (const MetaValue* v = g.get("qwen4exp.ple.eos_token_id")) c.eos = (int32_t) v->u;
    out = c;
    return {};
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out160, int hd) {
    for (int b = 0; b < hd / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

namespace {
// The mul1 codebook by byte sum (0 .. 1020), the one the CPU EXL3 kernels use.
struct Mul1BySum {
    float v[1021];
    Mul1BySum() {
        for (int s = 0; s <= 1020; ++s) v[s] = cpu::exl3_mul1_of_sum(s);
    }
};
}  // namespace

void exl3_ring_dequant_row(const uint8_t* row, int k, const float* bias160, float* out160, int hd) {
    static const Mul1BySum cb;
    uint16_t w[1 + PLE_HEAD_DIM * 8 / 16];
    const int words = hd * k / 16;
    static_assert(std::endian::native == std::endian::little, "the row's uint16 words are little-endian");
    std::memcpy(w, row, (size_t) 2 * (1 + words));
    const float scale = f32_from_f16(w[0]);
    const uint16_t* st = w + 1;
    const uint32_t mask = (1u << k) - 1;
    auto symbol = [&](int i) {
        const int bit = i * k, lo = bit >> 4, hi = lo + 1 == words ? 0 : lo + 1;
        return ((((uint32_t) st[hi] << 16) | st[lo]) >> (bit & 15)) & mask;
    };
    // the state before step 0 holds the ring's last steps
    uint32_t state = 0;
    for (int i = hd - (15 + k) / k; i < hd; ++i) state = (state << k) | symbol(i);
    for (int i = 0; i < hd; ++i) {
        state = ((state << k) | symbol(i)) & 0xffffu;
        const float v = cb.v[cpu::exl3_bytesum(state)] * scale;
        out160[i] = bias160 != nullptr ? v + bias160[i] : v;
    }
}

// ---------------------------------------------------------------------------------------------------
enum class PleFormat { IQ4_NL, Q5_0, Q5_1, Q8_0, BF16, F8_E4M3, EXL3 };

struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    PleFormat fmt = PleFormat::IQ4_NL;
    float f8_scale = 1.f;
    mutable std::atomic<uint64_t> bytes_read{0};
    // Direct mode: the mapping above is released after the header parse and every row comes
    // from an SSD read into `raw` (see PleReader).
    PleIo mode = PleIo::Mmap;
    std::string source_path;
    uint64_t table_offset = 0;
    std::string copy_path;            // the table's copy the reader reads, empty: the model file (read_from_copy)
    uint64_t copy_offset = 0;         // byte of row 0 in it
    std::unique_ptr<basalt::ngram::TableLoan> loan;   // the rows free GPU memory holds meanwhile (lend_card)
    /// `rows` without those the loan holds, in `out`: false when it holds them all.  What a prefetch asks the SSD for.
    bool off_card(const uint32_t* rows, size_t n, uint32_t* out) const {
        return basalt::ngram::TableLoan::below(rows, n, loan->first_row(), out) > 0;
    }
    PleIoOptions io;                  // the options of the open, to open the reader again on the copy
    uint8_t* vram = nullptr;
    int vram_dev = 0;
    mutable const PleDev* vram_dev_view = nullptr;
    basalt::ngram::PleReader reader;
    basalt::core::RamTable ram;   // --ple-io ram: the table whole in memory
    // `ring_mu` guards the single-token slot (ticket, pending, rows) and the prefetch ring (n_prefetch,
    // prefetch_tickets, prefetch_keys). It is held only to read or change those fields, never across a reader
    // wait or an SSD read. The ring and the slot belong to the decode path; the prompt path uses `gather_rows`.
    std::mutex ring_mu;
    basalt::ngram::PleReader::Ticket ticket;
    bool pending = false;
    bool locked = false;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    // The ring holds `n_prefetch` tokens in order: token t's rows at prefetch_keys[t * 16], their bytes at
    // prefetch_raw + t * 16 * rb. Each reader request (`n_tickets` of them) covers a run of consecutive tokens.
    static constexpr size_t kMaxPrefetch = 64;
    size_t n_prefetch = 0;
    size_t n_tickets = 0;
    basalt::ngram::PleReader::Ticket prefetch_tickets[kMaxPrefetch] = {};
    uint32_t prefetch_keys[kMaxPrefetch * PLE_N_HEADS] = {};
    uint8_t prefetch_raw[kMaxPrefetch * PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    /// Appends `n` tokens' rows to the ring as one reader request (`ring_mu` held, room checked by the caller).
    void ring_issue(const uint32_t* rows, size_t n) {
        uint32_t* keys = prefetch_keys + n_prefetch * PLE_N_HEADS;
        std::memcpy(keys, rows, n * PLE_N_HEADS * sizeof(uint32_t));
        prefetch_tickets[n_tickets++] = reader.issue(keys, n * PLE_N_HEADS, prefetch_raw + n_prefetch * PLE_N_HEADS * rb);
        n_prefetch += n;
    }
    uint32_t rb = PLE_ROW_BYTES;      // bytes per row
    int hd = PLE_HEAD_DIM;            // values per row: the table's own (n_embd / 16)
    // EXL3 rows: bits per value and each head's bias
    int exl3_k = 0;
    PleConsts consts{};
    std::vector<float> head_bias;
    const float* bias_of(uint32_t row) const {
        int h = PLE_N_HEADS - 1;
        while (h > 0 && row < consts.offset[h]) --h;
        return head_bias.data() + (size_t) h * hd;
    }
    void decode(uint32_t index, const uint8_t* row, float* out160) const {
        switch (fmt) {
        case PleFormat::EXL3:
            // an out-of-range row reads as zeros in both modes (the head bias is not added to it)
            if (index >= n_rows) std::memset(out160, 0, (size_t) hd * sizeof(float));
            else exl3_ring_dequant_row(row, exl3_k, bias_of(index), out160, hd);
            break;
        case PleFormat::Q5_0:
            for (int b = 0; b < hd / 32; ++b) basalt::dequantize_q5_0(row + (size_t) b * 22, out160 + b * 32);
            break;
        case PleFormat::Q5_1:
            for (int b = 0; b < hd / 32; ++b) basalt::dequantize_q5_1(row + (size_t) b * 24, out160 + b * 32);
            break;
        case PleFormat::Q8_0:
            for (int b = 0; b < hd / 32; ++b) basalt::dequantize_q8_0(row + (size_t) b * 34, out160 + b * 32);
            break;
        case PleFormat::F8_E4M3:
            for (int j = 0; j < hd; ++j) out160[j] = basalt::e4m3_to_fp32(row[j]) * f8_scale;
            break;
        case PleFormat::BF16:
            for (int j = 0; j < hd; ++j) {
                uint16_t u;
                std::memcpy(&u, row + 2 * (size_t) j, 2);
                const uint32_t w = (uint32_t) u << 16;
                float f;
                std::memcpy(&f, &w, 4);
                out160[j] = f;
            }
            break;
        default: iq4nl_dequant_row(row, out160, hd); break;
        }
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

namespace {
bool parse_ple_format(const TensorInfo& t, int hd, PleFormat& fmt, int& exl3_k, uint32_t& rb) {
    exl3_k = 0;
    if (std::strcmp(t.type_name(), "IQ4_NL") == 0) fmt = PleFormat::IQ4_NL;
    else if (std::strcmp(t.type_name(), "Q5_0") == 0) fmt = PleFormat::Q5_0;
    else if (std::strcmp(t.type_name(), "Q5_1") == 0) fmt = PleFormat::Q5_1;
    else if (std::strcmp(t.type_name(), "Q8_0") == 0) fmt = PleFormat::Q8_0;
    else if (std::strcmp(t.type_name(), "BF16") == 0) fmt = PleFormat::BF16;
    else if (std::strcmp(t.type_name(), "F8_E4M3") == 0) fmt = PleFormat::F8_E4M3;
    else if (t.type > (uint32_t) PLE_EXL3_TYPE_BASE && t.type <= (uint32_t) PLE_EXL3_TYPE_BASE + 8) {
        fmt = PleFormat::EXL3;
        exl3_k = (int) t.type - PLE_EXL3_TYPE_BASE;
    } else {
        return false;
    }
    rb = fmt == PleFormat::EXL3       ? (uint32_t) ple_exl3_row_bytes(exl3_k, hd)
         : fmt == PleFormat::Q8_0     ? (uint32_t) (hd / 32) * 34
         : fmt == PleFormat::Q5_0     ? (uint32_t) (hd / 32) * 22
         : fmt == PleFormat::Q5_1     ? (uint32_t) (hd / 32) * 24
         : fmt == PleFormat::F8_E4M3  ? (uint32_t) hd
         : fmt == PleFormat::BF16     ? (uint32_t) hd * 2
                                      : (uint32_t) (hd / 32) * 18;
    return rb > 0;
}
}  // namespace

uint64_t PleTable::table_bytes(const std::string& gguf_path) {
    try {
        GgufFile file(gguf_path);
        const TensorInfo* t = file.find("per_layer_token_embd.weight");
        if (t == nullptr || t->shape.size() != 2 || t->shape[0] % 32 != 0 || t->shape[0] == 0 ||
            t->shape[0] > (uint64_t) PLE_HEAD_DIM)
            return 0;
        PleFormat fmt = PleFormat::IQ4_NL;
        int exl3_k = 0;
        uint32_t rb = 0;
        if (!parse_ple_format(*t, (int) t->shape[0], fmt, exl3_k, rb)) return 0;
        if (t->shape[1] > UINT64_MAX / (uint64_t) rb) return 0;
        return t->shape[1] * (uint64_t) rb;
    } catch (...) {
        return 0;
    }
}

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    impl_->consts = io.consts;
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.  The row width is
    // the model's (n_embd / 16): whole 32-value blocks, at most Flash-Next's 160.
    if (t->shape.size() != 2 || t->shape[0] % 32 != 0 || t->shape[0] == 0 || t->shape[0] > (uint64_t) PLE_HEAD_DIM) {
        err = "per_layer_token_embd.weight has an unexpected shape (rows of whole 32-value blocks, at most 160)";
        close();
        return false;
    }
    impl_->hd = (int) t->shape[0];
    const int hd = impl_->hd;
    // IQ4_NL, Q5_0, Q5_1, Q8_0, BF16, scaled F8_E4M3 or EXL3 rows
    if (!parse_ple_format(*t, hd, impl_->fmt, impl_->exl3_k, impl_->rb)) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() +
              ", not IQ4_NL, Q5_0, Q5_1, Q8_0, BF16, F8_E4M3 or EXL3R_<K>";
        close();
        return false;
    }
    if (impl_->fmt == PleFormat::F8_E4M3) {
        // The codes share one table scale. Reading them without it silently changes every embedding.
        const MetaValue* v = impl_->file->get("basalt.ple.scale");
        const double scale = v && v->is_num() && v->type != MetaType::BOOL ? v->num() : 0.;
        if (!(scale > 0 && scale <= (std::numeric_limits<float>::max)() && (float) scale > 0)) {
            err = "F8_E4M3 per_layer_token_embd.weight needs a positive finite FP32 basalt.ple.scale";
            close();
            return false;
        }
        impl_->f8_scale = (float) scale;
    }
    if (impl_->fmt == PleFormat::EXL3) {
        // each head's bias is its own small tensor beside the table
        const TensorInfo* b = impl_->file->find("per_layer_token_embd.head_bias");
        if (b == nullptr || b->type != 1 || b->shape.size() != 2 || b->shape[0] != (uint64_t) hd ||
            b->shape[1] != (uint64_t) PLE_N_HEADS) {
            err = "per_layer_token_embd.head_bias (F16, row width x 16) is not in " + gguf_path;
            close();
            return false;
        }
        const uint64_t bias_bytes = (uint64_t) PLE_N_HEADS * hd * 2;
        const uint64_t payload = impl_->file->file_size() - impl_->file->data_start();
        if (b->offset > payload || bias_bytes > payload - b->offset) {
            err = "per_layer_token_embd.head_bias lies outside " + gguf_path;
            close();
            return false;
        }
        impl_->head_bias.resize((size_t) PLE_N_HEADS * hd);
        const uint8_t* bd = impl_->file->tensor_data(*b);
        for (size_t i = 0; i < impl_->head_bias.size(); ++i) {
            uint16_t v;
            std::memcpy(&v, bd + 2 * i, 2);
            impl_->head_bias[i] = f32_from_f16(v);
        }
    }
    // PleReader's row_bytes is a runtime parameter: every format's rows go through the same generic path
    // (ple_reader_test --selftest covers straddling, caching, in-flight tickets, keep-alive).
    impl_->n_rows = t->shape[1];
    impl_->data = impl_->file->tensor_data(*t);

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (alone ? need != have : t->offset + need > have) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        close();
        return false;
    }
    impl_->source_path = gguf_path;
    impl_->table_offset = impl_->file->data_start() + t->offset;
    impl_->io = io;
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->table_offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err,
                                impl_->rb)) {
            close();
            return false;
        }
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->n_rows = n_rows;
    }
    if (io.mode == PleIo::Mmap && io.lock && impl_->data != nullptr) {
        // --ple-io ram: the table whole in anonymous memory on 2 MiB pages, held in RAM (core::RamTable, as
        // DeepSeek-V4.1 and Hy4-flash keep theirs) instead of a 4 KiB-stuck file view.  Its bytes come with the
        // start's pass (io.reads), or with a pass of their own here.
        const uint64_t table_offset = impl_->table_offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        core::LoadPlan own;
        if (!impl_->ram.open(gguf_path, table_offset, n_rows * (uint64_t) impl_->rb, core::RamTable::kNgramPart,
                             io.reads != nullptr ? *io.reads : own, err, /*defer_attach=*/io.reads != nullptr)) {
            close();
            return false;
        }
        if (io.reads == nullptr) {
            core::Loader loader;
            if (!loader.run(own, err)) {
                close();
                return false;
            }
        }
        impl_->n_rows = n_rows;
        impl_->data = impl_->ram.data();
        impl_->locked = impl_->ram.held();
    }
    if (io.mode == PleIo::Vram) {
        impl_->mode = PleIo::Mmap;
        std::string note;
        if (!promote_vram(io.reads, 0, err, &note)) {
            if (err.empty()) err = note.empty() ? "cannot place n-gram table in VRAM" : note;
            close();
            return false;
        }
        return true;
    }
    impl_->mode = io.mode;
    return true;
}

uint64_t PleTable::table_bytes() const { return impl_->n_rows * (uint64_t) impl_->rb; }

bool PleTable::promote_vram(core::LoadPlan* reads, uint64_t min_free_bytes, std::string& err, std::string* note) {
    err.clear();
    if (impl_->mode == PleIo::Vram && impl_->vram != nullptr) return true;
    if (impl_->n_rows == 0 || impl_->source_path.empty()) {
        if (note) *note = "--ple-io vram: n-gram table is not open";
        return false;
    }
    if ((impl_->fmt != PleFormat::IQ4_NL && impl_->fmt != PleFormat::EXL3 && impl_->fmt != PleFormat::Q8_0) ||
        impl_->hd > PLE_HEAD_DIM || impl_->rb > (uint32_t) PLE_ROW_BYTES_MAX || (impl_->rb & 1) != 0) {
        if (note) *note = std::string("--ple-io vram: format ") + format() + " has no device decode; staying on direct SSD";
        return false;
    }
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    int dev = 0;
    size_t free_b = 0, total_b = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        if (note) *note = "--ple-io vram: could not query free VRAM; staying on direct SSD";
        return false;
    }
    if ((uint64_t) free_b < need || (uint64_t) free_b - need < min_free_bytes) {
        if (note) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "--ple-io vram: %.2f GiB n-gram table (+ %.2f GiB headroom) does not fit in %.2f GiB free on CUDA%d; "
                          "staying on direct SSD",
                          (double) need / 1073741824.0, (double) min_free_bytes / 1073741824.0,
                          (double) free_b / 1073741824.0, dev);
            *note = buf;
        }
        return false;
    }
    uint8_t* d_vram = nullptr;
    const cudaError_t ae = cudaMalloc((void**) &d_vram, (size_t) need);
    if (ae != cudaSuccess || d_vram == nullptr) {
        (void) cudaGetLastError();
        if (note) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "--ple-io vram: cudaMalloc(%.2f GiB) failed (%s); staying on direct SSD",
                          (double) need / 1073741824.0, cudaGetErrorString(ae));
            *note = buf;
        }
        return false;
    }
    core::LoadPlan own;
    core::LoadPlan& plan = reads != nullptr ? *reads : own;
    core::LoadItem it;
    it.file = plan.file(impl_->source_path);
    it.off = impl_->table_offset;
    it.bytes = need;
    it.dev = d_vram;
    it.device = dev;
    plan.add(it);
    if (reads == nullptr) {
        core::Loader loader;
        if (!loader.prepare({dev}, err) || !loader.run(own, err)) {
            cudaFree(d_vram);
            return false;
        }
    }
    wait_prefetches();
    impl_->reader.close();
    impl_->ram.close();
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->locked = false;
    impl_->vram = d_vram;
    impl_->vram_dev = dev;
    impl_->vram_dev_view = nullptr;
    impl_->mode = PleIo::Vram;
    size_t free_after = 0;
    if (basalt::core::gpu_mem_info(&free_after, &total_b) != cudaSuccess) (void) cudaGetLastError();
    const uint64_t expected_free = (uint64_t) free_b > need ? (uint64_t) free_b - need : 0;
    const uint64_t reported_free = free_after > 0 ? std::min<uint64_t>((uint64_t) free_after, expected_free) : expected_free;
    if (note) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "--ple-io vram: %.2f GiB n-gram table (%s) in CUDA%d VRAM (%.2f GiB free)",
                      (double) need / 1073741824.0, format(), dev, (double) reported_free / 1073741824.0);
        *note = buf;
    }
    return true;
}

void PleTable::wait_prefetches() {
    basalt::ngram::PleReader::Ticket claimed[Impl::kMaxPrefetch];
    size_t n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        n = impl_->n_tickets;
        std::memcpy(claimed, impl_->prefetch_tickets, n * sizeof(claimed[0]));
        impl_->n_prefetch = 0;
        impl_->n_tickets = 0;
    }
    std::string dummy;
    for (size_t i = 0; i < n; ++i) (void) impl_->reader.collect(claimed[i], dummy);
}

void PleTable::prefetch_rows(const uint32_t* rows16) {
    if (impl_->mode != PleIo::Direct) {
        if (impl_->mode == PleIo::Mmap && !impl_->locked && impl_->ram.data() == nullptr && impl_->data != nullptr)
            basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
        return;
    }
    if (!impl_->reader.is_open()) return;
    uint32_t left[PLE_N_HEADS];
    if (impl_->loan) {   // as gather_batch will ask for them
        if (impl_->loan->full()) return;
        (void) impl_->off_card(rows16, PLE_N_HEADS, left);
        rows16 = left;
    }
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(impl_->ring_mu);
            for (size_t i = 0; i < impl_->n_prefetch; ++i)
                if (std::memcmp(impl_->prefetch_keys + i * PLE_N_HEADS, rows16, sizeof(uint32_t) * PLE_N_HEADS) == 0) return;
            if (impl_->n_prefetch < Impl::kMaxPrefetch) {
                impl_->ring_issue(rows16, 1);
                return;
            }
        }
        wait_prefetches();    // the ring is full: drain it outside the lock, then take a slot
    }
}

void PleTable::prefetch_batch(const uint32_t* rows, size_t n_tokens) {
    if (impl_->mode != PleIo::Direct) {
        if (impl_->mode == PleIo::Mmap && !impl_->locked && impl_->ram.data() == nullptr && impl_->data != nullptr)
            basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows, n_tokens * PLE_N_HEADS);
        return;
    }
    if (!impl_->reader.is_open() || n_tokens == 0 || n_tokens > Impl::kMaxPrefetch) return;
    uint32_t left[Impl::kMaxPrefetch * PLE_N_HEADS];
    if (impl_->loan) {   // as gather_batch will ask for them
        if (impl_->loan->full()) return;
        (void) impl_->off_card(rows, n_tokens * PLE_N_HEADS, left);
        rows = left;
    }
    std::lock_guard<std::mutex> lk(impl_->ring_mu);
    const size_t have = std::min(impl_->n_prefetch, n_tokens);
    // The ring holds other tokens: leave it. Draining it here would wait for its reads on the caller's thread;
    // `gather_batch` drains it and reads the window itself.
    if (std::memcmp(impl_->prefetch_keys, rows, have * PLE_N_HEADS * sizeof(uint32_t)) != 0) return;
    // the ring starts with the window's first tokens (drafted ones prefetched one by one): read the rest
    if (have < n_tokens) impl_->ring_issue(rows + have * PLE_N_HEADS, n_tokens - have);
}

void PleTable::close() {
    impl_->loan.reset();
    wait_prefetches();
    impl_->reader.close();
    impl_->ram.close();
    if (impl_->vram != nullptr) {
        ple_dev_release(impl_->vram);
        cudaFree(impl_->vram);
        impl_->vram = nullptr;
    }
    impl_->vram_dev = 0;
    impl_->vram_dev_view = nullptr;
    impl_->source_path.clear();
    impl_->table_offset = 0;
    impl_->copy_path.clear();
    impl_->copy_offset = 0;
    impl_->pending = false;
    impl_->locked = false;
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
    impl_->rb = PLE_ROW_BYTES;
    impl_->hd = PLE_HEAD_DIM;
    impl_->fmt = PleFormat::IQ4_NL;
    impl_->f8_scale = 1.f;
    impl_->exl3_k = 0;
    impl_->head_bias.clear();
}

bool PleTable::await_ready(std::string& err) {
    if (!ram_staged()) return true;
    if (!impl_->ram.await_ready(err)) return false;
    impl_->data = impl_->ram.data();   // a private fallback replaced the shared mapping
    impl_->locked = impl_->ram.held();
    return true;
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->vram != nullptr || impl_->reader.is_open(); }
bool PleTable::locked() const { return impl_->locked; }
bool PleTable::ram_staged() const { return impl_->ram.data() != nullptr; }
const char* PleTable::format() const {
    return impl_->fmt == PleFormat::EXL3 ? ggml_type_name((uint32_t) (PLE_EXL3_TYPE_BASE + impl_->exl3_k))
         : impl_->fmt == PleFormat::Q8_0 ? "Q8_0" : impl_->fmt == PleFormat::Q5_0 ? "Q5_0"
           : impl_->fmt == PleFormat::Q5_1 ? "Q5_1"
           : impl_->fmt == PleFormat::BF16 ? "BF16" : impl_->fmt == PleFormat::F8_E4M3 ? "F8_E4M3" : "IQ4_NL";
}
PleIo PleTable::mode() const { return impl_->mode; }

bool PleTable::reads_bypass_cache() const { return impl_->mode == PleIo::Direct && impl_->reader.bypasses_cache(); }
const std::string& PleTable::copy_path() const { return impl_->copy_path; }
uint64_t PleTable::copy_offset() const { return impl_->copy_offset; }
basalt::ngram::TableLoan* PleTable::loan() const { return impl_->loan.get(); }
void PleTable::set_loan(std::unique_ptr<basalt::ngram::TableLoan> loan) { impl_->loan = std::move(loan); }

bool PleTable::read_from_copy(const std::string& copy_path, std::string& note, std::string& err) {
    note.clear();
    err.clear();
    Impl& m = *impl_;
    if (m.mode != PleIo::Direct || !m.reader.is_open() || m.source_path.empty()) {
        note = "the n-gram table is not read from the SSD, so it needs no copy";
        return true;
    }
    {
        std::lock_guard<std::mutex> lk(m.ring_mu);
        if (m.pending || m.n_prefetch > 0) {
            note = "the n-gram table is read from the model file: rows were already being read";
            return true;
        }
    }
    basalt::ngram::TableSource src;
    src.path = m.source_path;
    src.offset = m.table_offset;
    src.n_rows = m.n_rows;
    src.row_bytes = m.rb;
    basalt::ngram::TableCopy copy;
    std::string why;
    if (!basalt::ngram::prepare_table_copy(src, copy_path, basalt::ngram::TableCopyOptions{}, copy, why)) {
        note = "the n-gram table is read from the model file: " + why;
        return true;
    }
    const uint64_t rows = m.n_rows;
    const auto reopen = [&](const std::string& path, uint64_t offset, bool mapped) {
        if (!m.reader.open(path, offset, rows, m.io.max_inflight, m.io.cache_rows, err, m.rb, mapped)) return false;
        m.reader.set_keepalive(m.io.keepalive_ms, m.io.keepalive_window_s);
        return true;
    };
    if (!reopen(copy_path, copy.offset, /*mapped=*/false)) {
        const std::string copy_err = err;
        err.clear();
        if (!reopen(m.source_path, m.table_offset, /*mapped=*/true)) return false;
        note = "the n-gram table is read from the model file: its copy " + copy_path + " does not open (" + copy_err + ")";
        return true;
    }
    m.copy_path = copy_path;
    m.copy_offset = copy.offset;
    char buf[160];
    std::snprintf(buf, sizeof buf, " (%.1f GiB, %s in %.1f s%s)", (double) copy.bytes / 1073741824.0,
                  copy.made ? "made" : copy.compared ? "compared with the model file" : "checked", copy.seconds,
                  m.reader.bypasses_cache() ? "" : "; read through the file cache all the same");
    note = "the n-gram table's rows are read from its copy " + copy_path + buf;
    if (!copy.linked_with.empty()) {
        std::snprintf(buf, sizeof buf, "%s", copy.freed ? "; the second copy of it is gone from the disk" : "");
        note += ". It holds the same rows as " + copy.linked_with + ", so the two are one file now" + buf;
    } else if (copy.shared) {
        note += ". It is one file with the copy of another model that holds the same table";
    }
    return true;
}

bool PleTable::host_view(PleHostView& v) const {
    const bool is_vram = impl_->mode == PleIo::Vram && impl_->vram != nullptr;
    if (!is_vram && (impl_->mode != PleIo::Mmap || impl_->data == nullptr)) return false;
    if (impl_->fmt != PleFormat::IQ4_NL && impl_->fmt != PleFormat::EXL3 && impl_->fmt != PleFormat::Q8_0) return false;
    static const Mul1BySum cb;
    v.data = is_vram ? impl_->vram : impl_->data;
    v.device = is_vram ? impl_->vram : impl_->ram.device();
    v.n_rows = impl_->n_rows;
    v.row_bytes = impl_->rb;
    v.hd = impl_->hd;
    v.fmt = impl_->fmt == PleFormat::IQ4_NL ? 0 : impl_->fmt == PleFormat::EXL3 ? 1 : 2;
    v.exl3_k = impl_->exl3_k;
    v.vram = is_vram;
    v.device_id = is_vram ? impl_->vram_dev : -1;
    v.head_bias = impl_->fmt == PleFormat::EXL3 ? impl_->head_bias.data() : nullptr;
    v.mul1_by_sum = cb.v;
    return true;
}
uint32_t PleTable::row_bytes() const { return impl_->rb; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
int PleTable::head_dim() const { return impl_->hd; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out160) const {
    if (impl_->mode == PleIo::Vram && impl_->vram != nullptr) {
        std::string err;
        if (impl_->vram_dev_view == nullptr) impl_->vram_dev_view = ple_dev_get(*this, impl_->consts, err);
        if (impl_->vram_dev_view == nullptr || !ple_dev_gather_rows_host(*impl_->vram_dev_view, &row, 1, out160, err)) {
            std::memset(out160, 0, (size_t) impl_->hd * sizeof(float));
            return;
        }
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) impl_->hd * sizeof(float));
            return;
        }
        impl_->decode(row, raw, out160);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) impl_->hd * sizeof(float));
        return;
    }
    impl_->decode(row, impl_->data + (size_t) row * impl_->rb, out160);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    wait_prefetches();
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (impl_->mode == PleIo::Direct) {
            if (impl_->pending) return false;              // one token in flight per table
            std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
            impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
            impl_->pending = true;
            return true;
        }
        std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
        impl_->pending = true;
    }
    if (impl_->mode == PleIo::Mmap && !impl_->locked && impl_->ram.data() == nullptr && impl_->data != nullptr)
        basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    basalt::ngram::PleReader::Ticket t;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
        impl_->pending = false;
        t = impl_->ticket;
    }
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(t, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->decode(impl_->rows[h], impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * impl_->hd);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    if (impl_->mode == PleIo::Vram) return gather_rows(impl_->rows, 1, out2560, err);
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out2560 + (size_t) h * impl_->hd);
    return true;
}

#ifdef BASALT_PLE_CAPTURE_SEAM
void ple_gather_set_capture_delay_us(double us) { GatherPool::capture_delay_us.store(us); }
#endif

bool PleTable::gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err, bool spin) {
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Vram && impl_->vram != nullptr) {
        if (impl_->vram_dev_view == nullptr) impl_->vram_dev_view = ple_dev_get(*this, impl_->consts, err);
        if (impl_->vram_dev_view == nullptr) return false;
        if (!ple_dev_gather_rows_host(*impl_->vram_dev_view, rows, n, out, err)) return false;
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    if (impl_->mode == PleIo::Direct) {
        // own ticket and own buffer: nothing here touches the decode path's ring or single-token slot
        std::vector<uint8_t> raw(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err, spin)) return false;
        for (size_t i = 0; i < n; ++i) impl_->decode(rows[i], raw.data() + i * impl_->rb, out + i * impl_->hd);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    if ((impl_->locked || impl_->ram.data() != nullptr) && impl_->data != nullptr && n >= 1024) {
        struct Ctx { const Impl* im; const uint32_t* rows; float* out; size_t n; } ctx{impl_, rows, out, n};
        constexpr size_t kChunk = 128;
        gather_pool().run([](const void* p, size_t c) {
            const Ctx& x = *static_cast<const Ctx*>(p);
            const size_t i1 = std::min(x.n, (c + 1) * kChunk);
            for (size_t i = c * kChunk; i < i1; ++i) {
                if (x.rows[i] >= x.im->n_rows) std::memset(x.out + i * x.im->hd, 0, (size_t) x.im->hd * sizeof(float));
                else x.im->decode(x.rows[i], x.im->data + (size_t) x.rows[i] * x.im->rb, x.out + i * x.im->hd);
            }
        }, &ctx, (n + kChunk - 1) / kChunk);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    constexpr size_t kStep = 256;
    for (size_t i0 = 0; i0 < n; i0 += kStep) {
        const size_t k = std::min(kStep, n - i0);
        if (!impl_->locked && impl_->ram.data() == nullptr)
            basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows + i0, k);
        for (size_t j = 0; j < k; ++j) {
            const size_t i = i0 + j;
            read_row(rows[i], out + i * impl_->hd);
        }
    }
    return true;
}

bool PleTable::gather_packed(const uint32_t* rows, size_t n_tokens, uint8_t* out, std::string& err) {
    const size_t n = n_tokens * (size_t) PLE_N_HEADS, rb = impl_->rb;
    impl_->bytes_read += (uint64_t) n * rb;
    if (impl_->mode == PleIo::Direct) return impl_->reader.collect(impl_->reader.issue(rows, n, out), err);
    if (impl_->mode == PleIo::Vram || impl_->data == nullptr) { err = "PleTable::gather_packed: no rows in host memory"; return false; }
    for (size_t i = 0; i < n; ++i) {
        if (i % 256 == 0 && !impl_->locked && impl_->ram.data() == nullptr)
            basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows + i, std::min<size_t>(256, n - i));
        if (rows[i] < impl_->n_rows) std::memcpy(out + i * rb, impl_->data + (size_t) rows[i] * rb, rb);
        else std::memset(out + i * rb, 0, rb);
    }
    return true;
}

bool PleTable::warm_rows(const uint32_t* rows, size_t n_tokens, std::string& err) {
    if (impl_->mode != PleIo::Direct) return true;
    std::vector<uint32_t> left;
    if (impl_->loan) {   // rows the card holds need no warming
        left.resize(n_tokens * (size_t) PLE_N_HEADS);
        if (!impl_->off_card(rows, left.size(), left.data())) return true;
        rows = left.data();
    }
    std::vector<uint8_t> raw(n_tokens * (size_t) PLE_N_HEADS * impl_->rb);
    return impl_->reader.collect(impl_->reader.issue(rows, n_tokens * (size_t) PLE_N_HEADS, raw.data()), err);
}

uint64_t PleTable::cache_rows() const {
    return impl_->mode == PleIo::Direct && impl_->reader.is_open() ? impl_->reader.cache_capacity() : 0;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err, bool spin) {
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode != PleIo::Direct) {
        if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
        return gather_rows(rows, n_tokens, out, err, spin);
    }
    // Fast path: the requested tokens are exactly the in-flight prefetches, so collect those instead of issuing
    // a second request. The tickets are claimed under the lock and collected outside it.
    basalt::ngram::PleReader::Ticket claimed[Impl::kMaxPrefetch];
    size_t n_claimed = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
        if (impl_->n_prefetch >= n_tokens &&
            std::memcmp(impl_->prefetch_keys, rows, n_tokens * PLE_N_HEADS * sizeof(uint32_t)) == 0) {
            n_claimed = impl_->n_tickets;
            std::memcpy(claimed, impl_->prefetch_tickets, n_claimed * sizeof(claimed[0]));
            impl_->n_prefetch = 0;
            impl_->n_tickets = 0;
        }
    }
    if (n_claimed > 0) {
        bool ok = true;
        for (size_t i = 0; i < n_claimed; ++i) ok = impl_->reader.collect(claimed[i], err, spin) && ok;
        if (!ok) return false;
        for (size_t i = 0; i < n; ++i)
            impl_->decode(impl_->prefetch_keys[i], impl_->prefetch_raw + i * impl_->rb, out + i * impl_->hd);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    wait_prefetches();
    return gather_rows(rows, n_tokens, out, err, spin);
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }
void PleTable::rearm_keepalive() { impl_->reader.rearm_keepalive(); }

std::string PleTable::io_report() const {
    if (impl_->mode == PleIo::Vram && impl_->vram != nullptr) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "ple io: VRAM resident on CUDA%d (%.2f GiB %s, zero SSD reads)",
                      impl_->vram_dev, (double) table_bytes() / 1073741824.0, format());
        return buf;
    }
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const basalt::ngram::ReaderStats s = impl_->reader.snapshot();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
        n += std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                           (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    if (!impl_->copy_path.empty() && n > 0 && n < (int) sizeof buf)
        n += std::snprintf(buf + n, sizeof buf - (size_t) n, ", from the table's copy");
    if (impl_->loan && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", %.2f GiB of it in GPU memory", (double) impl_->loan->held_bytes() / 1073741824.0);
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    if (impl_->mode == PleIo::Vram && impl_->vram != nullptr) {
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->gather_rows(rows16, 1, out2560, err)) {
            basalt::log::error("basalt", "PleTable::gather (VRAM): %s", err.c_str());
            std::memset(out2560, 0, (size_t) PLE_N_HEADS * impl_->hd * sizeof(float));
        }
        return;
    }
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            basalt::log::error("basalt", "PleTable::gather: %s", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) PLE_N_HEADS * impl_->hd * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS ================================
    //
    // **THIS COSTS MILLISECONDS PER TOKEN.**  The table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB
    // mapping, so the sixteen rows a token needs are 1,440 B.  That is not bandwidth, it is latency: sixteen reads
    // into sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and the table is not in
    // the OS cache when the expert arena competes for RAM.  Sixteen serial NVMe reads add up to milliseconds.
    //
    // A prefetch issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    if (!impl_->locked)
        basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * impl_->hd);
}

}  // namespace basalt::kernels
