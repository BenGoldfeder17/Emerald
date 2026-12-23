// include/basalt/vision/host_weights.hpp - an image encoder's weights in host memory from the first picture on.
//
// A start only notes where the weights lie in the model file and promises their RAM (platform::promise_ram). The first
// picture reads them into one page-locked block, which later pictures use. The block goes back to the OS when the serving
// core asks (the RAM guard, or no picture for a while), and the next picture reads it again. Where the RAM for the block
// is not there, or the driver locks no more, a picture reads the weights a part at a time through two small buffers: it is
// slower, and it does not fail for want of RAM.
//
// The file stays open from the start on, so every picture reads the file the offsets were noted in, also when it was
// deleted or another one took its name meanwhile.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::vision {

/// Where the blocks come from: page-locked memory of the GPU runtime (pinned_host_memory), or ordinary memory in a test.
struct HostMemorySource {
    void* (*take)(size_t bytes);   ///< null when it is refused
    void (*give)(void* p);
};
/// cudaHostAlloc and cudaFreeHost.
extern const HostMemorySource kPinnedHostMemory;

class HostWeights {
public:
    /// Some bytes of a part: read from the file (BF16 values widened to fp32 with `widen`), or `own` when it is not empty.
    struct Piece {
        uint64_t at = 0;       ///< in the part
        uint64_t file = 0;     ///< in the file
        uint64_t bytes = 0;    ///< as stored
        bool widen = false;    ///< takes 2 * bytes in the part
        std::vector<uint8_t> own;
    };

    explicit HostWeights(const HostMemorySource& memory = kPinnedHostMemory) : mem_(memory) {}
    ~HostWeights();
    HostWeights(const HostWeights&) = delete;
    HostWeights& operator=(const HostWeights&) = delete;

    /// The model file and the parts' bytes: the globals, then one per layer. `area` names the model in the log.
    void plan(const std::string& path, std::string area, std::vector<uint64_t> part_bytes);
    void add(int part, Piece piece);
    bool planned() const { return !parts_.empty(); }
    /// The bytes of every part together.
    uint64_t bytes() const { return bytes_; }

    /// Reads every part into the block when it is not held and the RAM for it is there. False with `err` when the file
    /// cannot be read; without the RAM it does nothing.
    bool hold(std::string& err);
    /// Before a use: the block (as `hold`), or else the two buffers for `part`. False with `err` when the file cannot be
    /// read or not even the buffers can be had.
    bool open(std::string& err);
    /// After a use: the two buffers go back; the block stays.
    void close();
    /// Part `p`'s bytes, between open and close: in the block, or read into buffer `buf` (0 or 1), whose last bytes the
    /// caller no longer needs. Null with `err` when they cannot be read.
    const uint8_t* part(int p, int buf, std::string& err);
    /// Whether every part is in the block: `part` then neither reads nor uses a buffer.
    bool held() const { return block_ != nullptr; }
    /// The block goes back to the OS, not between open and close.
    void release();

private:
    struct Part {
        uint64_t at = 0, bytes = 0;   ///< in the block
        std::vector<Piece> pieces;
    };
    bool read(const std::vector<int>& which, uint8_t* const* to, std::string& err) const;

    HostMemorySource mem_;
    int fd_ = -1;   // the model file, from plan() on
    std::string area_;
    std::vector<Part> parts_;
    uint64_t bytes_ = 0, widest_ = 0;
    uint8_t* block_ = nullptr;
    uint8_t* buffers_ = nullptr;
};

}  // namespace basalt::vision
