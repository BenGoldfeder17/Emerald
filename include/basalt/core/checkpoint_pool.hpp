// include/basalt/core/checkpoint_pool.hpp - the page-locked blocks that conversation checkpoints take their bytes from.
#pragma once

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace basalt::core {

/// Page-locks a block of host memory (and releases it); supplied by the code that owns the GPU runtime, so this header
/// stays free of it.  `pin` returns false when the block cannot be locked: it is then used as ordinary memory.
struct HostPin {
    bool (*pin)(void* p, size_t bytes);
    void (*unpin)(void* p);
};

/// The blocks a server makes at its start: two checkpoints and the one a save fills.  The pool grows from there.
inline constexpr size_t kCheckpointStart = 3;

/// Byte storage for a checkpoint's running state.  Large blocks go back to a small shared pool instead of the OS and
/// are handed out again without being zeroed: a fresh block of this size costs more in page faults and zero-fill
/// than the device copy into it, and a checkpoint is saved on the request path.  A server reserves a few blocks at its
/// start and gives the pool a `Growth`: further blocks are made as checkpoints need them, up to the most it names, while
/// the RAM is there.  The RAM of those not made yet is promised (platform::promise_ram), and blocks no checkpoint uses go
/// back to the OS when the RAM guard asks (release_free).
/// Reserved blocks are page-locked when a `HostPin` is given, so the copies between them and the device run at link
/// speed and can be asynchronous; they are handed out first.  A smaller buffer (a short conversation's state) takes the
/// front of the smallest reserved piece that holds it, the rest staying in the pool, and gives it back to be joined
/// with its free neighbours of the same block.
template <class T>
struct PooledAlloc {
    using value_type = T;
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    static constexpr size_t kAlign = 4096;                 // large blocks start on a page: a lock covers only them
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes < kMinBytes) return static_cast<T*>(::operator new(bytes));
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        void* r = place(p, bytes);
        if (r == nullptr && grow(p, bytes)) r = place(p, bytes);
        if (r == nullptr) r = ::operator new(bytes, std::align_val_t(kAlign));
        return static_cast<T*>(r);
    }
    void deallocate(T* ptr, size_t n) noexcept {
        size_t bytes = n * sizeof(T);
        if (bytes < kMinBytes) {
            ::operator delete(ptr);
            return;
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (auto it = p.out.find(ptr); it != p.out.end()) {   // a piece: its own bytes
            bytes = it->second;
            p.out.erase(it);
        }
        if (const auto* r = in(p.reserved, ptr)) {   // joined with the free pieces beside it in its block
            uint8_t* lo = static_cast<uint8_t*>((void*) ptr);
            uint8_t* hi = lo + bytes;
            for (size_t i = p.blocks.size(); i-- > 0;) {
                uint8_t* b = static_cast<uint8_t*>(p.blocks[i].ptr);
                if (in(p.reserved, b) != r) continue;
                if (b + p.blocks[i].bytes == lo) lo = b;
                else if (b == hi) hi = b + p.blocks[i].bytes;
                else continue;
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
            }
            p.blocks.push_back({lo, (size_t) (hi - lo)});
            return;
        }
        size_t kept = 0;   // the blocks kept beyond the reserved ones
        for (const Block& b : p.blocks) kept += in(p.reserved, b.ptr) == nullptr;
        if (kept < kMaxBlocks) {
            p.blocks.push_back({ptr, bytes});
            return;
        }
        drop(p, ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    // No construct(p, args...): with one, the standard library copies a vector of these element by element (a 112 MiB
    // checkpoint in ~31 ms on the N1X) instead of as one memmove (~4.4 ms); without, allocator_traits constructs from
    // arguments by placement new itself.
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).  With `pin`, each block is page-locked before its pages are written; one the
    /// driver refuses stays ordinary memory.
    static bool reserve(size_t bytes, size_t count, const HostPin* pin = nullptr) {
        if (bytes < kMinBytes || count == 0) return true;
        std::vector<std::pair<void*, bool>> got;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
            if (b == nullptr) {
                for (auto& x : got) {
                    if (x.second) pin->unpin(x.first);
                    ::operator delete(x.first, std::align_val_t(kAlign));
                }
                return false;
            }
            const bool locked = pin != nullptr && pin->pin(b, bytes);
            std::memset(b, 0, bytes);
            got.emplace_back(b, locked);
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (auto& x : got) {
            p.blocks.push_back({x.first, bytes});
            p.reserved.emplace(x.first, bytes);
            if (x.second) {
                p.locked.emplace(x.first, std::make_pair(pin, bytes));
                p.locked_total += bytes;
            }
        }
        return true;
    }
    /// How the pool makes reserved blocks beyond those of `reserve`: each of `bytes`, `most` in all with those reserved,
    /// page-locked by `pin`, while `admit` finds the RAM for one (null: always).  With `bytes` 0 it makes none.
    struct Growth {
        size_t bytes = 0, most = 0;
        const HostPin* pin = nullptr;
        bool (*admit)(uint64_t bytes) = nullptr;
    };
    static void set_growth(const Growth& g) {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        p.growth = g;
        promise(p);
    }
    /// Whether an allocation of `bytes` now comes from the pool, a block made for it when none has the room.  False only
    /// when the pool may still grow and the RAM for it is not there: dropping a checkpoint makes the room instead.
    static bool ready(size_t bytes) {
        if (bytes < kMinBytes) return true;
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (const Block& b : p.blocks)
            if (b.bytes == bytes || (b.bytes > bytes && in(p.reserved, b.ptr))) return true;
        return !may_grow(p, bytes) || grow(p, bytes);
    }
    /// Makes one block when fewer than `spare` reserved ones are wholly free, so that a later checkpoint finds it made.
    /// True when it made one.
    static bool grow_ahead(size_t spare) {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (const Block& b : p.blocks) n += whole(p, b);
        return n < spare && grow(p, p.growth.bytes);
    }
    /// Gives the reserved blocks no checkpoint uses back to the OS, all but `keep` of them; returns their bytes.  The
    /// growth makes them again when they are needed.  Without a growth they stay.
    static size_t release_free(size_t keep) {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.growth.bytes == 0) return 0;
        size_t n = 0;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            if (!whole(p, p.blocks[i])) continue;
            if (keep > 0) { --keep; continue; }
            n += p.blocks[i].bytes;
            p.reserved.erase(p.blocks[i].ptr);
            drop(p, p.blocks[i].ptr);
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        promise(p);
        return n;
    }
    /// Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.
    static size_t release_pooled() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            if (in(p.reserved, p.blocks[i].ptr)) continue;
            n += p.blocks[i].bytes;
            drop(p, p.blocks[i].ptr);
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        return n;
    }
    /// The bytes of the blocks reserved for checkpoints, in the pool or held by checkpoints.
    static size_t reserved_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return reserved_total(p);
    }
    /// The bytes of the blocks page-locked now, in the pool or held by checkpoints.
    static size_t locked_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.locked_total;
    }
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }

private:
    struct Block {
        void* ptr;
        size_t bytes;
    };
    struct Pool {
        Pool() { blocks.reserve(4096); }   // (giving a block back must not allocate)
        std::mutex mu;
        std::vector<Block> blocks;   // the free ones (reserved blocks and their pieces among them)
        std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
        size_t locked_total = 0;
        std::map<void*, size_t> reserved;   // the blocks reserved for checkpoints: only release_free gives one back
        std::map<void*, size_t> out;        // pieces handed out, by their bytes, where those differ from what was asked
        Growth growth;
    };
    static size_t reserved_total(const Pool& p) {
        size_t n = 0;
        for (const auto& r : p.reserved) n += r.second;
        return n;
    }
    /// Whether a free piece is a whole reserved block.
    static bool whole(const Pool& p, const Block& b) {
        const auto it = p.reserved.find(b.ptr);
        return it != p.reserved.end() && it->second == b.bytes;
    }
    static void promise(const Pool& p) {
        const uint64_t most = (uint64_t) p.growth.most * p.growth.bytes, held = reserved_total(p);
        platform::promise_ram(&p, most > held ? most - held : 0);
    }
    /// Whether the growth covers a block for `bytes`, RAM aside.
    static bool may_grow(const Pool& p, size_t bytes) {
        const Growth& g = p.growth;
        return g.bytes != 0 && bytes <= g.bytes && reserved_total(p) + g.bytes <= (uint64_t) g.most * g.bytes;
    }
    /// One more reserved block where the growth allows it and the RAM is there.
    static bool grow(Pool& p, size_t bytes) {
        const Growth& g = p.growth;
        if (!may_grow(p, bytes) || (g.admit != nullptr && !g.admit(g.bytes))) return false;
        void* b = ::operator new(g.bytes, std::align_val_t(kAlign), std::nothrow);
        if (b == nullptr) return false;
        const bool locked = g.pin != nullptr && g.pin->pin(b, g.bytes);
        try {
            p.blocks.reserve(p.blocks.size() + 1);
            p.reserved.emplace(b, g.bytes);
            if (locked) p.locked.emplace(b, std::make_pair(g.pin, g.bytes));
        } catch (const std::bad_alloc&) {   // no memory for the books: the block goes back
            p.reserved.erase(b);
            if (locked) g.pin->unpin(b);
            ::operator delete(b, std::align_val_t(kAlign));
            return false;
        }
        if (locked) p.locked_total += g.bytes;
        p.blocks.push_back({b, g.bytes});
        promise(p);
        return true;
    }
    /// A free place for `bytes`, taken out of the pool: a block of this size, a locked one first, else the front of the
    /// smallest reserved piece that holds it, a locked one first; null when there is none.
    static void* place(Pool& p, size_t bytes) {
        size_t at = p.blocks.size();
        for (size_t i = 0; i < p.blocks.size(); ++i) {
            if (p.blocks[i].bytes != bytes) continue;
            if (locked_at(p, p.blocks[i].ptr)) { at = i; break; }
            if (at == p.blocks.size()) at = i;
        }
        if (at < p.blocks.size()) {
            void* r = p.blocks[at].ptr;
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
            return r;
        }
        for (size_t i = 0; i < p.blocks.size(); ++i) {
            const Block& c = p.blocks[i];
            if (c.bytes < bytes || !in(p.reserved, c.ptr)) continue;
            if (at == p.blocks.size()) { at = i; continue; }
            const Block& o = p.blocks[at];
            const bool cl = locked_at(p, c.ptr), ol = locked_at(p, o.ptr);
            if (cl != ol ? cl : c.bytes < o.bytes) at = i;
        }
        if (at == p.blocks.size()) return nullptr;
        Block& c = p.blocks[at];
        void* r = c.ptr;
        const size_t take = (bytes + kAlign - 1) / kAlign * kAlign;
        if (c.bytes >= take && c.bytes - take >= kMinBytes) {   // the rest stays a piece of the pool
            p.out[r] = take;   // (first: it allocates)
            c.ptr = static_cast<uint8_t*>(c.ptr) + take;
            c.bytes -= take;
        } else {
            if (c.bytes != bytes) p.out[r] = c.bytes;
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
        }
        return r;
    }
    /// The entry of `m` (a block start -> its bytes) whose block holds `ptr`, else null.
    template <class V>
    static const std::pair<void* const, V>* in(const std::map<void*, V>& m, const void* ptr) {
        auto it = m.upper_bound(const_cast<void*>(ptr));
        if (it == m.begin()) return nullptr;
        --it;
        const size_t bytes = bytes_of(it->second);
        return static_cast<const uint8_t*>(ptr) < static_cast<const uint8_t*>(it->first) + bytes ? &*it : nullptr;
    }
    static size_t bytes_of(size_t b) { return b; }
    static size_t bytes_of(const std::pair<const HostPin*, size_t>& v) { return v.second; }
    static bool locked_at(const Pool& p, const void* ptr) { return in(p.locked, ptr) != nullptr; }
    static void drop(Pool& p, void* ptr) {
        if (auto it = p.locked.find(ptr); it != p.locked.end()) {
            it->second.first->unpin(ptr);
            p.locked_total -= it->second.second;
            p.locked.erase(it);
        }
        ::operator delete(ptr, std::align_val_t(kAlign));
    }
    static Pool& pool() {
        static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
        return *p;
    }
};
using CheckpointBytes = std::vector<uint8_t, PooledAlloc<uint8_t>>;

}  // namespace basalt::core
