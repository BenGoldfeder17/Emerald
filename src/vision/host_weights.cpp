// src/vision/host_weights.cpp - see basalt/vision/host_weights.hpp.
#include "basalt/vision/host_weights.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <new>
#include <system_error>
#include <thread>
#include <utility>

namespace basalt::vision {

namespace {

constexpr uint64_t kBlock = 4096;             // the alignment an unbuffered read needs
constexpr uint64_t kRead = 4ull << 20;        // one read
constexpr int kReaders = 4;                   // reads at the same time
constexpr uint64_t kAboveFloor = 256ull << 20;   // stays free above the RAM guard's floor beside the block

// A read's share: `bytes` of the file at `file` to `to`.
struct Share {
    uint64_t file, bytes;
    uint8_t* to;
    bool widen;
};

// (No allocation in here: it runs on threads of its own, where a refused one would end the process.)
bool read_share(int direct, int cached, const Share& s, uint8_t* tmp) {
    const uint64_t from = s.file / kBlock * kBlock, skip = s.file - from;
    const uint8_t* got = nullptr;
    if (direct >= 0) {   // whole blocks around it: the OS file cache would keep a second copy of the weights
        const uint64_t want = (skip + s.bytes + kBlock - 1) / kBlock * kBlock;
        uint64_t n = 0;
        while (n < skip + s.bytes) {
            const int64_t r = platform::pread(direct, tmp + n, (size_t) (want - n), from + n);
            if (r <= 0 || ((uint64_t) r % kBlock != 0 && n + (uint64_t) r < skip + s.bytes)) break;
            n += (uint64_t) r;
        }
        if (n >= skip + s.bytes) got = tmp + skip;
    }
    if (got == nullptr) {
        if (cached < 0 || !platform::pread_all(cached, tmp, s.bytes, s.file)) return false;
        got = tmp;
    }
    if (!s.widen) {
        std::memcpy(s.to, got, s.bytes);
        return true;
    }
    for (uint64_t i = 0; i < s.bytes / 2; ++i) {
        uint16_t v;
        std::memcpy(&v, got + 2 * i, 2);
        const uint32_t u = (uint32_t) v << 16;
        std::memcpy(s.to + 4 * i, &u, 4);
    }
    return true;
}

}  // namespace

HostWeights::~HostWeights() {
    close();
    release();
    platform::close_fd(fd_);
    platform::promise_ram(this, 0);
}

void HostWeights::plan(const std::string& path, std::string area, std::vector<uint64_t> part_bytes) {
    platform::close_fd(fd_);
    fd_ = platform::open_fd_utf8(path);
    area_ = std::move(area);
    parts_.clear();
    bytes_ = widest_ = 0;
    for (const uint64_t b : part_bytes) {
        Part p;
        p.at = bytes_;
        p.bytes = b;
        parts_.push_back(std::move(p));
        bytes_ += b;
        widest_ = std::max(widest_, b);
    }
    platform::promise_ram(this, bytes_);
}

void HostWeights::add(int part, Piece piece) { parts_[(size_t) part].pieces.push_back(std::move(piece)); }

bool HostWeights::read(const std::vector<int>& which, uint8_t* const* to, std::string& err) const {
    std::vector<Share> shares;
    for (size_t i = 0; i < which.size(); ++i)
        for (const Piece& q : parts_[(size_t) which[i]].pieces) {
            uint8_t* at = to[i] + q.at;
            if (!q.own.empty()) {
                std::memcpy(at, q.own.data(), q.own.size());
                continue;
            }
            for (uint64_t o = 0; o < q.bytes;) {   // cut where a read's blocks end
                const uint64_t n = std::min(q.bytes - o, kRead - (q.file + o) % kRead);
                shares.push_back({q.file + o, n, at + (q.widen ? 2 * o : o), q.widen});
                o += n;
            }
        }
    // (a BF16 value is never cut: tensors lie on even offsets)
    std::sort(shares.begin(), shares.end(), [](const Share& a, const Share& b) { return a.file < b.file; });
    std::vector<std::thread> pool;
    pool.reserve(kReaders - 1);
    const int direct = platform::open_unbuffered(fd_);   // the file of the start, whatever its name stands for now
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    const auto work = [&] {
        auto* tmp = static_cast<uint8_t*>(platform::alloc_aligned((size_t) (kRead + kBlock), kBlock));
        if (tmp == nullptr) return;   // (the other readers do its share; the caller's own failure is an error below)
        for (size_t i; !failed.load() && (i = next.fetch_add(1)) < shares.size();)
            if (!read_share(direct, fd_, shares[i], tmp)) failed = true;
        platform::free_aligned(tmp);
    };
    try {
        for (int t = 1; t < kReaders && (size_t) t < shares.size(); ++t) pool.emplace_back(work);
    } catch (const std::system_error&) {   // fewer readers
    } catch (const std::bad_alloc&) {
    }
    work();
    for (std::thread& t : pool) t.join();
    platform::close_fd(direct);
    if (failed.load()) err = "reading the image encoder's weights failed";
    else if (next.load() < shares.size()) err = "no memory to read the image encoder's weights";
    else return true;
    return false;
}

bool HostWeights::hold(std::string& err) {
    if (block_ != nullptr) return true;
    if (parts_.empty()) {
        err = "no image encoder";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> all(parts_.size());
    std::vector<uint8_t*> to(parts_.size());
    bool known = false;
    const uint64_t room = platform::ram_budget(&known);
    // The block becomes block_ once every part is in it: a read that fails, or an allocation the host refuses on the way, gives it back.
    struct Block {
        const HostMemorySource& mem;
        uint8_t* at = nullptr;
        ~Block() {
            if (at != nullptr) mem.give(at);
        }
    } block{mem_};
    if (!known || room >= bytes_ + kAboveFloor) block.at = static_cast<uint8_t*>(mem_.take((size_t) bytes_));
    if (block.at == nullptr) return true;
    for (size_t i = 0; i < parts_.size(); ++i) {
        all[i] = (int) i;
        to[i] = block.at + parts_[i].at;
    }
    if (!read(all, to.data(), err)) return false;
    block_ = std::exchange(block.at, nullptr);
    platform::promise_ram(this, 0);
    basalt::log::info(area_.c_str(), "image encoder: %.2f GiB read into page-locked RAM in %.2f s, for this picture and the next ones",
                      (double) bytes_ / 1073741824.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool HostWeights::open(std::string& err) {
    if (buffers_ != nullptr) return true;
    if (!hold(err)) return false;
    if (block_ != nullptr) return true;
    buffers_ = static_cast<uint8_t*>(mem_.take((size_t) (2 * widest_)));
    if (buffers_ == nullptr) {
        err = "no page-locked RAM for the image encoder's weights (" + std::to_string(2 * widest_ >> 20) + " MiB)";
        return false;
    }
    basalt::log::info(area_.c_str(), "image encoder: %.2f GiB of RAM for its weights are not free, so this picture reads them "
                      "from the model file as it goes", (double) bytes_ / 1073741824.0);
    return true;
}

const uint8_t* HostWeights::part(int p, int buf, std::string& err) {
    const Part& q = parts_[(size_t) p];
    if (block_ != nullptr) return block_ + q.at;
    uint8_t* to = buffers_ + (uint64_t) buf * widest_;
    return read({p}, &to, err) ? to : nullptr;
}

void HostWeights::close() {
    if (buffers_ != nullptr) mem_.give(buffers_);
    buffers_ = nullptr;
}

void HostWeights::release() {
    if (block_ == nullptr) return;
    mem_.give(block_);
    block_ = nullptr;
    platform::promise_ram(this, bytes_);
}

}  // namespace basalt::vision
