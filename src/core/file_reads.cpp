// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/refused.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 1u << 20;    // one unbuffered read
constexpr int kDepth = 32;               // pieces in flight: dst-aligned pieces hold no staging buffer to wait behind
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;   // a piece and the alignment its ends round out to

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere) {
    fd_ = fd;
    std::string why;
    if (direct_.open(path, why, kReaders, mapped_elsewhere)) {
        stage_ = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
        if (stage_ == nullptr) {
            err = "cannot allocate the file read buffers";
            return false;
        }
        (void) direct_.reserve(kDepth);   // (what it cannot have now, a read asks for again)
    } else {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

bool FileReads::open_view(const uint8_t* view, uint64_t view_bytes, std::string& err) {
    if (view == nullptr || view_bytes == 0) {
        err = "the file read thread has no view to copy from";
        return false;
    }
    view_ = view;
    view_bytes_ = view_bytes;
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs, std::function<void()> fence) {
    {
        std::lock_guard<std::mutex> g(mu_);
        for (const Blob& blob : blobs)
            if (blob.state) blob.state->store(State::Pending, std::memory_order_relaxed);
        queue_.push_back({blobs, std::move(fence)});
    }
    cv_.notify_all();
    started_ = true;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return queue_.empty() && !working_; });
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

bool FileReads::wait_one(const ReadState& state, std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return (queue_.empty() && !working_) || state.load(std::memory_order_acquire) != State::Pending; });
    if (state.load(std::memory_order_acquire) == State::Ready) return true;
    err = "cannot read an expert from the pack";
    return false;
}

void FileReads::complete(const Blob& blob, bool ok) {
    if (!blob.state) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        blob.state->store(ok ? State::Ready : State::Failed, std::memory_order_release);
    }
    cv_.notify_all();
}

void FileReads::run() {
    constexpr uint64_t kPrefetchAheadBytes = 64ull << 20;
    platform::ready_for_refusals();
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || !queue_.empty(); });
        if (queue_.empty()) return;   // quit, and nothing left to read
        Batch b = std::move(queue_.front());
        queue_.pop_front();
        working_ = true;
        // Prefetch the immutable mapped pack ranges ahead of b.fence() (and bounded lookahead across queued layers) so
        // NVMe reads overlap with the running GPU window instead of stalling after the late layers' events land.
        // It is a hint: a batch the host has no memory to list is read without it.
        std::vector<const void*> pre_at;
        std::vector<uint64_t> pre_n;
        bool b_prefetched = b.prefetched;
        if (view_) {
            uint64_t total = 0;
            const auto add = [&](const std::vector<Blob>& blobs) {
                if (!platform::with_host_memory([&] {
                        pre_at.reserve(pre_at.size() + blobs.size());
                        pre_n.reserve(pre_n.size() + blobs.size());
                    }))
                    return false;
                for (const Blob& bl : blobs) {
                    if (bl.off > view_bytes_ || bl.bytes > view_bytes_ - bl.off) continue;
                    pre_at.push_back(view_ + bl.off);
                    pre_n.push_back(bl.bytes);
                    total += bl.bytes;
                }
                return true;
            };
            if (!b.prefetched) b_prefetched = add(b.blobs);
            for (Batch& q : queue_) {
                if (total >= kPrefetchAheadBytes) break;
                if (q.prefetched) continue;
                if (!add(q.blobs)) break;
                q.prefetched = true;
            }
        }
        lk.unlock();
        if (!pre_at.empty()) platform::advise_willneed(pre_at.data(), pre_n.data(), pre_at.size());
        if (b.fence) b.fence();
        bool ok = false;
        const bool ran = platform::with_host_memory([&] {
            ok = view_ ? read_view(b.blobs, b_prefetched) : direct_.is_open() ? read_direct(b.blobs) : read_buffered(b.blobs);
        });
        ok = ok && ran;   // (none of the three needs memory it cannot do without; one that did has lost its batch)
        lk.lock();
        ok_ = ok_ && ok;   // until wait reports it
        working_ = false;
        cv_.notify_all();
    }
}

// Every range of the batch asked for at once (one prefetch reads them side by side), then each blob copied and its pages
// given back in coalesced spans so contiguous blobs avoid repeated working-set locks and TLB shootdowns.
bool FileReads::read_view(const std::vector<Blob>& blobs, bool prefetched) {
    bool ok = true;
    if (!prefetched) {
        (void) platform::with_host_memory([&] {   // (a hint, as in run)
            std::vector<const void*> at;
            std::vector<uint64_t> n;
            at.reserve(blobs.size());
            n.reserve(blobs.size());
            for (const Blob& b : blobs) {
                if (b.off > view_bytes_ || b.bytes > view_bytes_ - b.off) continue;
                at.push_back(view_ + b.off);
                n.push_back(b.bytes);
            }
            if (!at.empty()) platform::advise_willneed(at.data(), n.data(), at.size());
        });
    }
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    // without memory for the list each blob's pages go back by themselves
    const bool listed = platform::with_host_memory([&] { spans.reserve(blobs.size()); });
    for (const Blob& b : blobs) {
        if (b.off > view_bytes_ || b.bytes > view_bytes_ - b.off) {
            complete(b, false);
            ok = false;
            continue;
        }
        std::memcpy(b.dst, view_ + b.off, b.bytes);
        complete(b, true);
        if (b.bytes > 0 && listed) spans.emplace_back(b.off, b.off + b.bytes);
        else if (b.bytes > 0) (void) platform::drop_mapped_view(view_, view_bytes_, b.off, b.bytes);
    }
    if (!spans.empty()) {
        std::sort(spans.begin(), spans.end());
        uint64_t lo = spans[0].first, hi = spans[0].second;
        constexpr uint64_t kCoalesceGap = 64ull << 10;
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].first <= hi + kCoalesceGap) {
                hi = std::max(hi, spans[i].second);
            } else {
                (void) platform::drop_mapped_view(view_, view_bytes_, lo, hi - lo);
                lo = spans[i].first;
                hi = spans[i].second;
            }
        }
        (void) platform::drop_mapped_view(view_, view_bytes_, lo, hi - lo);
    }
    return ok;
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (const Blob& b : blobs) {
        const bool landed = b.bytes == 0 || platform::pread_all(fd_, b.dst, b.bytes, b.off);
        complete(b, landed);
        ok = ok && landed;
    }
    return ok;
}

// Each blob in aligned pieces; a landed piece's wanted bytes are copied to their place and its buffer takes the next piece.
// A blob is ready only if all its pieces land.
// A piece the unbuffered read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    std::vector<Progress> progress;
    pieces_.clear();
    const bool cut = platform::with_host_memory([&] {
        progress.resize(blobs.size());
        for (size_t i = 0; i < blobs.size(); ++i) {
            const Blob& b = blobs[i];
            if (b.bytes == 0) { complete(b, true); continue; }
            const uint64_t end = b.off + b.bytes;
            for (uint64_t at = b.off / kAlign * kAlign; at < end; at += kPiece) {
                const uint64_t lo = std::max(at, b.off), hi = std::min(at + kPiece, end);
                const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
                uint8_t* dst = b.dst + (lo - b.off);
                // the O_DIRECT contract holds: land the piece in its slot, no staging copy
                const bool direct = at == lo && stop == hi && (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0;
                pieces_.push_back({at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, direct, i});
                ++progress[i].pending;
            }
        }
    });
    if (!cut) return read_buffered(blobs);   // no memory for the list of pieces: one blob after another, through the cache
    bool ok = true;
    const auto landed = [&](const Piece& p, bool success) {
        Progress& b = progress[p.blob];
        b.ok = b.ok && success;
        ok = ok && success;
        if (--b.pending == 0) complete(blobs[p.blob], b.ok);
    };
    const auto by_cache = [&](const Piece& p) { landed(p, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip)); };
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kDepth] = {};
    bool active[kDepth] = {};
    std::string err;
    const auto submit = [&](int buf) {
        while (next < pieces_.size()) {
            const size_t i = next++;
            const Piece& pc = pieces_[i];
            uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
            if (direct_.submit(pc.at, into, pc.length, (uint64_t) buf, err)) {
                piece_of[buf] = (int) i;
                active[buf] = true;
                ++in_flight;
                return;
            }
            by_cache(pieces_[i]);
        }
    };
    for (int buf = 0; buf < kDepth; ++buf) submit(buf);
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kDepth; ++buf) {
                if (active[buf]) {
                    by_cache(pieces_[(size_t) piece_of[buf]]);
                    active[buf] = false;
                }
            }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[buf]];
            active[buf] = false;
            --in_flight;
            if (done[c].ok && p.direct && done[c].bytes == p.length) landed(p, true);
            else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
                landed(p, true);
            }
            else by_cache(p);
            submit(buf);
        }
    }
    return ok;
}

}  // namespace basalt::core
