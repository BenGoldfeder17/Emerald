// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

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

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || !queue_.empty(); });
        if (queue_.empty()) return;   // quit, and nothing left to read
        Batch b = std::move(queue_.front());
        queue_.pop_front();
        working_ = true;
        lk.unlock();
        if (b.fence) b.fence();
        const bool ok = view_ ? read_view(b.blobs) : direct_.is_open() ? read_direct(b.blobs) : read_buffered(b.blobs);
        lk.lock();
        ok_ = ok_ && ok;   // until wait reports it
        working_ = false;
        cv_.notify_all();
    }
}

// Every range of the batch asked for at once (one prefetch reads them side by side), then each blob copied and its pages
// given back: a copy faults in only what the prefetch did not bring.
bool FileReads::read_view(const std::vector<Blob>& blobs) {
    std::vector<const void*> at;
    std::vector<uint64_t> n;
    bool ok = true;
    for (const Blob& b : blobs) {
        if (b.off > view_bytes_ || b.bytes > view_bytes_ - b.off) continue;
        at.push_back(view_ + b.off);
        n.push_back(b.bytes);
    }
    platform::advise_willneed(at.data(), n.data(), at.size());
    for (const Blob& b : blobs) {
        if (b.off > view_bytes_ || b.bytes > view_bytes_ - b.off) {
            ok = false;
            continue;
        }
        std::memcpy(b.dst, view_ + b.off, b.bytes);
        (void) platform::drop_mapped_view(view_, view_bytes_, b.off, b.bytes);
    }
    return ok;
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (const Blob& b : blobs) ok = platform::pread_all(fd_, b.dst, b.bytes, b.off) && ok;
    return ok;
}

// Each blob in aligned pieces; a landed piece's wanted bytes are copied to their place and its buffer takes the next piece.
// A piece the unbuffered read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    pieces_.clear();
    for (const Blob& b : blobs) {
        const uint64_t end = b.off + b.bytes;
        for (uint64_t at = b.off / kAlign * kAlign; at < end; at += kPiece) {
            const uint64_t lo = std::max(at, b.off), hi = std::min(at + kPiece, end);
            const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
            uint8_t* dst = b.dst + (lo - b.off);
            // the O_DIRECT contract holds: land the piece in its slot, no staging copy
            const bool direct = at == lo && stop == hi && (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0;
            pieces_.push_back({at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, direct});
        }
    }
    bool ok = true;
    const auto by_cache = [&](const Piece& p) { ok = platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip) && ok; };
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
            if (done[c].ok && p.direct && done[c].bytes == p.length) { /* landed in the slot */ }
            else if (done[c].ok && done[c].bytes >= p.skip + p.copy)
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
            else by_cache(p);
            submit(buf);
        }
    }
    return ok;
}

}  // namespace basalt::core
