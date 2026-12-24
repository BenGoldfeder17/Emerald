// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment (no GPU).
#include "basalt/core/file_reads.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <optional>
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

using basalt::core::FileReads;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test.bin";
    constexpr size_t kBytes = (9u << 20) + 12345;   // not a multiple of the alignment: the last blob ends mid-page
    std::vector<uint8_t> data(kBytes);
    std::mt19937 rng(7);
    for (uint8_t& b : data) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    FileReads reads;
    std::string err;
    CHECK(reads.open(path, fd, err));
    std::printf("file_reads_test: %s\n", reads.unbuffered() ? "unbuffered" : "through the file cache");

    // blobs at aligned and unaligned offsets, shorter and longer than a piece, one ending at the end of the file
    const uint64_t offs[] = {0, 4096, 1, 4095, 123457, (3u << 20) - 7, kBytes - 2500000, kBytes - 777};
    const uint64_t lens[] = {4096, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777};
    for (int round = 0; round < 3; ++round) {
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        reads.start(blobs);
        CHECK(reads.busy());
        CHECK(reads.wait(err));
        CHECK(!reads.busy());
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }
    // a blob past the end of the file fails the batch, and the next batch works again
    std::vector<uint8_t> past(100);
    reads.start({{kBytes - 50, 100, past.data()}});
    CHECK(!reads.wait(err));
    std::vector<uint8_t> again(5000);
    reads.start({{10, 5000, again.data()}});
    CHECK(reads.wait(err));
    CHECK(std::memcmp(again.data(), data.data() + 10, 5000) == 0);
    CHECK(reads.wait(err));   // nothing out: returns at once

    // Each state belongs to one entire blob. A multi-piece short read fails without poisoning a successful sibling.
    FileReads::ReadState good_state{}, bad_state{}, empty_state{};
    std::vector<uint8_t> short_blob((2u << 20) + 1), good_blob((2u << 20) + 1);
    reads.start({{1, good_blob.size(), good_blob.data(), &good_state},
                 {kBytes - (2u << 20), short_blob.size(), short_blob.data(), &bad_state},
                 {0, 0, nullptr, &empty_state}});
    CHECK(reads.wait_one(empty_state, err));
    CHECK(reads.wait_one(good_state, err));
    CHECK(std::memcmp(good_blob.data(), data.data() + 1, good_blob.size()) == 0);
    CHECK(!reads.wait_one(bad_state, err));
    CHECK(bad_state.load() == FileReads::State::Failed);
    CHECK(!reads.wait(err));
    reads.start({{10, again.size(), again.data(), &bad_state}});
    CHECK(reads.wait_one(bad_state, err));
    CHECK(bad_state.load() == FileReads::State::Ready);
    CHECK(reads.wait(err));
    CHECK(std::memcmp(again.data(), data.data() + 10, again.size()) == 0);

    // the same blobs read around the file cache, as a split stage or a peer tier sized by itself refills them (on
    // Windows too): the misaligned pieces go through the staging buffer and the last one is a short read at the end of
    // the file
    {
        FileReads around;
        CHECK(around.open(path, fd, err, /*mapped_elsewhere=*/false));
        std::printf("file_reads_test: refills %s\n", around.unbuffered() ? "unbuffered" : "through the file cache");
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        around.start(blobs);
        CHECK(around.wait(err));
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }

    // the direct path: 4096-aligned offsets, lengths and destinations land in place, no staging copy
    const std::string apath = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_aligned.bin";
    constexpr size_t kABytes = 6u << 20;   // a whole number of pages: every blob can go direct
    std::vector<uint8_t> adata(kABytes);
    for (uint8_t& b : adata) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(apath.c_str(), "wb");
        CHECK(f && std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
        if (f) std::fclose(f);
    }
    const int afd = basalt::platform::open_fd_utf8(apath);
    CHECK(afd >= 0);
    FileReads areads;
    CHECK(areads.open(apath, afd, err, /*mapped_elsewhere=*/false));   // direct on Windows too
    const uint64_t aoffs[] = {0, 4096, 1u << 20, kABytes - (2u << 20)};
    const uint64_t alens[] = {4096, (1u << 20) + 4096, 2u << 20, 2u << 20};   // multiples of 4096; the last ends at EOF
    std::vector<uint8_t*> adst;
    for (size_t i = 0; i < sizeof(alens) / sizeof(alens[0]); ++i)
        adst.push_back((uint8_t*) basalt::platform::alloc_aligned(alens[i], 4096));
    std::vector<FileReads::Blob> ablobs;
    for (size_t i = 0; i < adst.size(); ++i) ablobs.push_back({aoffs[i], alens[i], adst[i]});
    areads.start(ablobs);
    CHECK(areads.wait(err));
    for (size_t i = 0; i < adst.size(); ++i) {
        CHECK(std::memcmp(adst[i], adata.data() + aoffs[i], alens[i]) == 0);
        basalt::platform::free_aligned(adst[i]);
    }
    // a direct candidate past the end of the file fails the batch, and the next batch works again
    uint8_t* past_al = (uint8_t*) basalt::platform::alloc_aligned(8192, 4096);
    areads.start({{kABytes - 4096, 8192, past_al, &bad_state}});
    CHECK(!areads.wait_one(bad_state, err));
    CHECK(!areads.wait(err));
    basalt::platform::free_aligned(past_al);
    uint8_t* again_al = (uint8_t*) basalt::platform::alloc_aligned(4096, 4096);
    areads.start({{0, 4096, again_al}});
    CHECK(areads.wait(err));
    CHECK(std::memcmp(again_al, adata.data(), 4096) == 0);
    basalt::platform::free_aligned(again_al);
    // an empty batch completes at once
    areads.start({});
    CHECK(areads.wait(err));

    // from a mapped view (ExpertTierSpec::refill_from_view): the same blobs byte for byte, the pages given back after each
    // copy read the same again; batches queue in order, each behind its fence, and wait covers every batch out
    {
        std::optional<basalt::platform::MappedFile> mf = basalt::platform::MappedFile::open_ro(path, &err);
        CHECK(mf.has_value());
        if (mf) {
            FileReads view;
            CHECK(view.open_view(mf->data(), mf->size(), err));
            CHECK(view.from_view());
            for (int round = 0; round < 2; ++round) {
                std::vector<std::vector<uint8_t>> dst;
                std::vector<FileReads::Blob> blobs;
                for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
                for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
                view.start(blobs);
                CHECK(view.wait(err));
                for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
            }
            std::vector<uint8_t> past_v(100);   // past the view: the batch fails, the next works
            view.start({{kBytes - 50, 100, past_v.data()}});
            CHECK(!view.wait(err));
            // two batches, the first behind a fence the test holds: nothing lands until it opens, then both, in order
            std::mutex m;
            std::condition_variable cv;
            bool open = false, fenced = false;
            std::vector<uint8_t> a(3000, 0), b(3000, 0);
            view.start({{100, 3000, a.data()}}, [&] {
                std::unique_lock<std::mutex> lk(m);
                fenced = true;
                cv.notify_all();
                cv.wait(lk, [&] { return open; });
            });
            view.start({{200, 3000, b.data()}, {300, 3000, a.data()}});   // overwrites a after the first batch
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return fenced; });
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            CHECK(std::all_of(a.begin(), a.end(), [](uint8_t x) { return x == 0; }));   // held by the fence
            CHECK(std::all_of(b.begin(), b.end(), [](uint8_t x) { return x == 0; }));   // queued behind it
            {
                std::lock_guard<std::mutex> lk(m);
                open = true;
            }
            cv.notify_all();
            CHECK(view.wait(err));
            CHECK(std::memcmp(a.data(), data.data() + 300, 3000) == 0);   // the second batch's, so it came last
            CHECK(std::memcmp(b.data(), data.data() + 200, 3000) == 0);
        }
    }
    {
        FileReads no_view;
        CHECK(!no_view.open_view(nullptr, 0, err));
    }

    basalt::platform::close_fd(afd);
    std::remove(apath.c_str());
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("file_reads_test: ok\n");
    return 0;
}
