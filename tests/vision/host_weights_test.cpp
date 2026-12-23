// tests/vision/host_weights_test.cpp - an image encoder's weights read at the first picture (basalt/vision/host_weights.hpp):
// the bytes are the file's, whole or part by part, and they go back and come again (CPU only; ordinary memory stands in for
// the page-locked). A host that refuses an allocation on the way, and a file that is deleted or replaced, change none of that.
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/refused.hpp"
#include "basalt/vision/host_weights.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <string>
#include <vector>

using namespace basalt::vision;

namespace {
std::atomic<long> g_left{-1};   // small allocations until one is refused (-1: none is)
}

void* operator new(std::size_t n) {
    long left = g_left.load();
    while (left >= 0 && !g_left.compare_exchange_weak(left, left - 1)) {}
    void* const p = left == 0 ? nullptr : std::malloc(n ? n : 1);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

size_t g_refuse_from = SIZE_MAX;   // a block this large is refused
long g_refuse_after = -1;          // with the block taken: this many small allocations, and the next one is refused
int g_blocks = 0;
const HostMemorySource kMemory{[](size_t n) -> void* {
                                   if (n >= g_refuse_from) return nullptr;
                                   ++g_blocks;
                                   g_left = g_refuse_after;
                                   return std::malloc(n);
                               },
                               [](void* p) {
                                   --g_blocks;
                                   std::free(p);
                               }};

constexpr uint64_t kLayer = (9ull << 20) + 768, kGlobals = 40960;
constexpr int kLayers = 3;

uint8_t byte_at(uint64_t i) { return (uint8_t) ((i * 2654435761ull) >> 13); }

// the parts as a start plans them, from the odd places a pack has its tensors at, and the bytes they must hold
void plan(HostWeights& w, const std::string& path, std::vector<std::vector<uint8_t>>& want) {
    w.plan(path, "test", {kGlobals, kLayer, kLayer, kLayer});
    want.assign(1 + kLayers, {});
    want[0].assign(kGlobals, 0);
    w.add(0, {0, 34, 4000, true, {}});   // BF16 widened
    for (uint64_t i = 0; i < 2000; ++i) {
        const uint32_t u = (uint32_t) (byte_at(34 + 2 * i) | byte_at(35 + 2 * i) << 8) << 16;
        std::memcpy(want[0].data() + 4 * i, &u, 4);
    }
    w.add(0, {8192, 0, 0, false, std::vector<uint8_t>(100, 9)});   // made at the start, not read
    std::memset(want[0].data() + 8192, 9, 100);
    for (int l = 0; l < kLayers; ++l) {
        const uint64_t at = 5000 + 64 + (uint64_t) l * (kLayer + 96), cut = 8ull << 20;
        w.add(1 + l, {0, at, cut, false, {}});
        w.add(1 + l, {cut, at + cut, kLayer - cut, false, {}});
        for (uint64_t i = 0; i < kLayer; ++i) want[(size_t) (1 + l)].push_back(byte_at(at + i));
    }
}

bool same(const uint8_t* got, const std::vector<uint8_t>& want, bool globals) {
    if (got == nullptr) return false;
    if (!globals) return std::memcmp(got, want.data(), want.size()) == 0;
    return std::memcmp(got, want.data(), 8000) == 0 && std::memcmp(got + 8192, want.data() + 8192, 100) == 0;
}

}  // namespace

int main() {
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_host_weights_test.bin").string();
    const uint64_t bytes = 5000 + 64 + kLayers * (kLayer + 96);
    {
        std::vector<uint8_t> file(bytes);
        for (uint64_t i = 0; i < bytes; ++i) file[i] = byte_at(i);
        std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
        CHECK(f != nullptr && std::fwrite(file.data(), 1, file.size(), f) == file.size());
        if (f) std::fclose(f);
    }
    const uint64_t reserve = basalt::platform::ram_reserve();
    basalt::platform::set_ram_reserve(0);
    std::vector<std::vector<uint8_t>> want;
    std::string err;
    {
        HostWeights w(kMemory);
        CHECK(!w.planned() && !w.open(err));
        err.clear();
        plan(w, path, want);
        CHECK(w.planned() && !w.held() && g_blocks == 0 && w.bytes() == kGlobals + kLayers * kLayer);
        CHECK(basalt::platform::promised_ram() == w.bytes());   // not taken yet, and nobody else may count on it
        CHECK(w.open(err) && w.held() && g_blocks == 1 && basalt::platform::promised_ram() == 0);
        for (int p = 0; p <= kLayers; ++p) CHECK(same(w.part(p, p & 1, err), want[(size_t) p], p == 0));
        w.close();
        CHECK(w.held() && w.open(err) && g_blocks == 1);   // the second picture finds them
        w.close();
        w.release();
        CHECK(!w.held() && g_blocks == 0 && basalt::platform::promised_ram() == w.bytes());
        CHECK(w.hold(err) && w.held() && same(w.part(2, 0, err), want[2], false));   // and they come again
    }
    CHECK(g_blocks == 0 && basalt::platform::promised_ram() == 0);
    {   // the block is refused: two buffers
        HostWeights w(kMemory);
        plan(w, path, want);
        g_refuse_from = (size_t) w.bytes();
        CHECK(w.open(err) && !w.held() && g_blocks == 1);
        CHECK(same(w.part(0, 0, err), want[0], true));
        for (int p = 1; p <= kLayers; ++p) {
            const uint8_t* a = w.part(p, p & 1, err);
            CHECK(same(a, want[(size_t) p], false));
            if (p > 1) CHECK(same(p & 1 ? a - kLayer : a + kLayer, want[(size_t) p - 1], false));   // the other buffer is left alone
        }
        w.close();
        CHECK(g_blocks == 0);
        g_refuse_from = 1;   // not even those: this picture is refused, with the reason
        err.clear();
        CHECK(!w.open(err) && err.find("no page-locked RAM") != std::string::npos);
        g_refuse_from = SIZE_MAX;
        basalt::platform::set_ram_reserve(1ull << 50);   // the RAM guard's floor would be broken: the buffers again
        err.clear();
        CHECK(w.open(err) && !w.held());
        w.close();
        basalt::platform::set_ram_reserve(0);
    }
    // The commit charge runs out once the block is there: that picture is refused, and the next one gets the file's weights.
    bool through = false;
    int refused = 0;
    for (long at = 0; !through && at < 100; ++at) {
        HostWeights w(kMemory);
        plan(w, path, want);
        bool ok = false;
        err.clear();
        g_refuse_after = at;
        const bool ran = basalt::platform::with_host_memory([&] { ok = w.open(err); });
        g_refuse_after = -1;
        through = g_left.exchange(-1) >= 0;   // fewer allocations than that
        refused += !ran || !ok;
        CHECK(ran && ok ? w.held() : !w.held() && g_blocks == 0);
        err.clear();
        CHECK(w.open(err) && w.held() && g_blocks == 1);
        for (int p = 0; p <= kLayers; ++p) CHECK(same(w.part(p, 0, err), want[(size_t) p], p == 0));
    }
    CHECK(through && refused > 0 && g_blocks == 0);
    {   // the pack is deleted while the server runs, and another file takes its name: the pictures read the one of the start
        HostWeights w(kMemory);
        plan(w, path, want);
        CHECK(w.hold(err) && same(w.part(1, 0, err), want[1], false));
        w.release();
        const std::string kept = path + ".kept";
        CHECK(std::filesystem::copy_file(path, kept, std::filesystem::copy_options::overwrite_existing));
        CHECK(std::filesystem::remove(path));
        CHECK(w.hold(err) && same(w.part(2, 0, err), want[2], false));
        w.release();
        std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
        const std::vector<uint8_t> other(bytes, 0x22);
        CHECK(f != nullptr && std::fwrite(other.data(), 1, other.size(), f) == other.size());
        if (f) std::fclose(f);
        CHECK(w.hold(err) && same(w.part(3, 0, err), want[3], false));
        w.release();
        g_refuse_from = (size_t) w.bytes();   // and part by part
        CHECK(w.open(err) && !w.held() && same(w.part(2, 0, err), want[2], false));
        w.close();
        g_refuse_from = SIZE_MAX;
        std::filesystem::remove(path);
        std::filesystem::rename(kept, path);
    }
    std::filesystem::resize_file(path, 5000 + kLayer);   // a file cut short
    {
        HostWeights w(kMemory);
        plan(w, path, want);
        err.clear();
        CHECK(!w.open(err) && !err.empty() && !w.held() && g_blocks == 0);
    }
    basalt::platform::set_ram_reserve(reserve);
    std::filesystem::remove(path);
    std::printf("%s\n", g_fail == 0 ? "host_weights_test: PASS" : "host_weights_test: FAIL");
    return g_fail == 0 ? 0 : 1;
}
