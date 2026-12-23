// tests/core/bank_reads_test.cpp - BankReads lands every blob byte for byte, in order, and never reads into a bank that is in use
// (no GPU).
#include "basalt/core/bank_reads.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::BankReads;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/bank_reads_test.bin";
    constexpr size_t kBytes = (24u << 20) + 12345;   // not a multiple of the alignment: the last blob ends mid-page
    std::vector<uint8_t> data(kBytes);
    std::mt19937 rng(7);
    for (size_t i = 0; i + 4 <= kBytes; i += 4) {
        const uint32_t v = rng();
        std::memcpy(&data[i], &v, 4);
    }
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    std::string err;
    auto view = basalt::platform::MappedFile::open_ro(path, &err);   // as the engine holds its pack
    CHECK(view && view->data()[4096] == data[4096]);

    constexpr int kBanks = 4;
    constexpr uint64_t kBank = 1u << 20;
    uint8_t* mem = (uint8_t*) basalt::platform::alloc_aligned(kBanks * kBank, 4096);
    CHECK(mem != nullptr);
    BankReads reads;
    std::vector<BankReads::Landed> got;
    CHECK(reads.take(got, err) < 0 && !err.empty());   // nothing open, nothing queued
    CHECK(reads.open(path, fd, err));
    std::printf("bank_reads_test: %s\n", reads.unbuffered() ? "unbuffered" : "through the file cache");

    // the copies out of a bank: "under way" from release() until the test lets them end
    std::atomic<int> busy[kBanks] = {};
    std::atomic<int> asked{0};
    const auto idle = [&](int bank, bool wait) {
        ++asked;
        while (busy[bank].load() != 0) {
            if (!wait) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    };
    reads.set_banks(mem, kBanks, kBank, idle);

    const auto same = [&](const BankReads::Landed& l, uint64_t off, uint64_t bytes) {
        return l.bytes == bytes && std::memcmp(l.at, data.data() + off, bytes) == 0;
    };

    // blobs of a layer: neighbours, gaps, unaligned ones that share a block, one over the file's end, some from memory
    for (const uint64_t unit : {(uint64_t) 200704, (uint64_t) 70001}) {
        for (int round = 0; round < 3; ++round) {
            std::vector<BankReads::Blob> blobs;
            const int n = (int) (kBytes / unit);
            for (int i = 0; i < n; ++i)
                if (rng() % 10 < 6) blobs.push_back({(uint64_t) i * unit, unit, rng() % 8 == 0 ? data.data() + (size_t) i * unit : nullptr, i});
            blobs.push_back({kBytes - 777, 777, nullptr, n});
            const int waves = reads.push(blobs);
            CHECK(waves > kBanks);
            size_t at = 0;
            for (int w = 0; w < waves; ++w) {
                const int bank = reads.take(got, err);
                CHECK(bank == w % kBanks || round > 0 || unit != 200704);
                CHECK(bank >= 0 && !got.empty());
                if (bank < 0) return 1;
                for (const BankReads::Landed& l : got) {
                    CHECK(at < blobs.size() && l.id == blobs[at].id && same(l, blobs[at].off, blobs[at].bytes));
                    CHECK(l.at >= mem + (uint64_t) bank * kBank && l.at + l.bytes <= mem + (uint64_t) (bank + 1) * kBank);
                    ++at;
                }
                // the copies run on while the next waves are read: the bank keeps its bytes until they end
                busy[bank] = 1;
                std::thread([&, bank, copy = got, check = std::vector<uint8_t>(got[0].at, got[0].at + got[0].bytes)] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(3));
                    if (std::memcmp(copy[0].at, check.data(), check.size()) != 0) ++g_fail;
                    busy[bank] = 0;
                }).detach();
                reads.release(bank);
            }
            CHECK(at == blobs.size());
        }
    }
    CHECK(asked.load() > 0);
    CHECK(reads.bytes_read() > 6 * (uint64_t) kBytes / 3);
    for (auto& b : busy)
        while (b.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));

    // the waves nobody needs: those not started are taken back, the others are still handed out in order
    std::vector<BankReads::Blob> blobs;
    for (int i = 0; i < 20; ++i) blobs.push_back({(uint64_t) i * (1u << 20), 1u << 20, nullptr, i});
    CHECK(reads.push(blobs) == 20);
    const int kept = reads.drop_unread();
    CHECK(kept >= 0 && kept <= kBanks);
    for (int i = 0; i < kept; ++i) {
        const int bank = reads.take(got, err);
        CHECK(bank >= 0 && got.size() == 1 && got[0].id == i && same(got[0], blobs[(size_t) i].off, 1u << 20));
        reads.release(bank);
    }
    CHECK(reads.take(got, err) < 0);

    // a pass that ends early: cancel, then the same ring reads on
    CHECK(reads.push(blobs) == 20);
    CHECK(reads.take(got, err) >= 0);   // taken and never released
    reads.cancel();
    CHECK(reads.take(got, err) < 0);
    CHECK(reads.push({blobs[5]}) == 1);
    CHECK(reads.take(got, err) >= 0 && got.size() == 1 && same(got[0], blobs[5].off, 1u << 20));
    reads.cancel();

    // what cannot be read is said, and the ring goes on
    CHECK(reads.push({{0, kBank + 1, nullptr, 0}}) == 0);   // larger than a bank
    CHECK(reads.push({}) == 0);
    CHECK(reads.push({{kBytes + 8192, 4096, nullptr, 0}, {0, 4096, nullptr, 1}}) == 1);
    err.clear();
    CHECK(reads.take(got, err) < 0 && !err.empty());
    CHECK(reads.push({{4096, 8192, nullptr, 3}}) == 1);
    CHECK(reads.take(got, err) >= 0 && got.size() == 1 && same(got[0], 4096, 8192));

    // no ring: nothing is read, and a new one starts clean
    reads.cancel();
    reads.set_banks(nullptr, 0, 0, {});
    CHECK(reads.take(got, err) < 0);
    reads.set_banks(mem, 2, 2 * kBank, idle);
    CHECK(reads.push(blobs) == 10);
    for (int w = 0; w < 10; ++w) {
        const int bank = reads.take(got, err);
        CHECK(bank == w % 2 && got.size() == 2 && same(got[1], blobs[(size_t) (2 * w + 1)].off, 1u << 20));
        reads.release(bank);
    }
    CHECK(reads.push(blobs) == 10);   // and the thread ends with reads queued

    {   // the pack was replaced under its name since the descriptor was opened: the bytes are still those of the descriptor
        const std::string name = path + ".other";
        const auto write = [&](const std::vector<uint8_t>& b) {
            std::FILE* f = std::fopen(name.c_str(), "wb");
            CHECK(f && std::fwrite(b.data(), 1, b.size(), f) == b.size());
            if (f) std::fclose(f);
        };
        write(data);
        const int held = basalt::platform::open_fd_utf8(name);
        CHECK(held >= 0 && basalt::platform::remove_file(name));
        write(std::vector<uint8_t>(kBytes, 0x22));
        {
            BankReads late;
            CHECK(late.open(name, held, err) && !late.unbuffered());
            uint8_t* own = (uint8_t*) basalt::platform::alloc_aligned(kBank, 4096);
            late.set_banks(own, 1, kBank, {});
            CHECK(late.push({{70001, 65536, nullptr, 0}}) == 1);
            CHECK(late.take(got, err) == 0 && got.size() == 1 && same(got[0], 70001, 65536));
            late.cancel();
            basalt::platform::free_aligned(own);
        }
        basalt::platform::close_fd(held);
        basalt::platform::remove_file(name);
    }
    if (g_fail == 0) std::printf("bank_reads_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
