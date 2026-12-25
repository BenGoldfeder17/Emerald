// src/platform/memory_commit.cpp - see include/basalt/platform/memory.hpp.
// This file: the commit limit of Windows (RAM plus page file): what the page file may still grow by, whether more memory
// is given, the blocks that go back to the OS when they are freed, and the messages about it.
#include "memory_internal.hpp"

#include <limits>
#include <new>

namespace basalt::platform {

uint64_t page_file_growth(const std::vector<std::string>& entries, uint64_t current, uint64_t ram, uint64_t disk_free,
                          uint64_t disk_total) {
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kMost = std::numeric_limits<uint64_t>::max() / 4;
    uint64_t most = 0;
    for (const std::string& entry : entries) {
        if (entry.empty()) continue;
        // "<path> <initial MiB> <maximum MiB>": the last word, when the one before it is a number too
        uint64_t numbers[2] = {0, 0};
        std::string_view rest = entry;
        int got = 0;
        for (; got < 2; ++got) {
            const size_t at = rest.find_last_of(' ');
            if (at == std::string_view::npos || at + 1 == rest.size() ||
                rest.find_first_not_of("0123456789", at + 1) != std::string_view::npos)
                break;
            numbers[got] = std::strtoull(rest.data() + at + 1, nullptr, 10);
            rest = rest.substr(0, at);
        }
        uint64_t file = numbers[0] < (kMost >> 20) ? numbers[0] << 20 : kMost;   // the maximum
        if (got < 2 || file == 0) {   // Windows manages the size
            file = std::max(ram < kMost / 3 ? 3 * ram : kMost, 4 * kGiB);
            if (disk_total > 0) file = std::min(file, disk_total / 8);
        }
        most = std::min(most + file, kMost);
    }
    const uint64_t room = most > current ? most - current : 0;
    return std::min(room, disk_free > kGiB ? disk_free - kGiB : 0);
}

#if defined(_WIN32)
namespace {
// The `PagingFiles` setting: one line per page file.  Read once, since a change needs a restart of Windows (a page file
// that was made larger at run time shows in the commit limit itself).
const std::vector<std::string>& page_file_entries() {
    static const std::vector<std::string> entries = [] {
        std::vector<std::string> out;
        const wchar_t* key = L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management";
        DWORD bytes = 0;
        constexpr DWORD kTypes = RRF_RT_REG_MULTI_SZ | RRF_RT_REG_SZ;
        if (RegGetValueW(HKEY_LOCAL_MACHINE, key, L"PagingFiles", kTypes, nullptr, nullptr, &bytes) != ERROR_SUCCESS)
            return out;
        std::vector<wchar_t> text(bytes / sizeof(wchar_t) + 2, L'\0');
        bytes = (DWORD) ((text.size() - 1) * sizeof(wchar_t));
        if (RegGetValueW(HKEY_LOCAL_MACHINE, key, L"PagingFiles", kTypes, nullptr, text.data(), &bytes) != ERROR_SUCCESS)
            return out;
        std::string line;
        for (const wchar_t c : text) {
            if (c != L'\0') {
                line += c < 128 ? (char) c : '?';   // only the drive letter and the sizes are read
                continue;
            }
            if (line.empty()) break;
            out.push_back(line);
            line.clear();
        }
        return out;
    }();
    return entries;
}

// The free bytes and the size of the drives the page files are on; "?:" is the drive of Windows.
void page_file_drives(uint64_t& free_bytes, uint64_t& total_bytes) {
    free_bytes = total_bytes = 0;
    std::string seen;
    for (const std::string& entry : page_file_entries()) {
        char letter = entry[0];
        if (letter == '?') {
            wchar_t windows[MAX_PATH] = {};
            const UINT n = GetSystemWindowsDirectoryW(windows, MAX_PATH);
            letter = n > 0 && n < MAX_PATH && windows[0] < 128 ? (char) windows[0] : 'C';
        }
        if (letter >= 'a' && letter <= 'z') letter = (char) (letter - 'a' + 'A');
        if (seen.find(letter) != std::string::npos) continue;
        seen += letter;
        const wchar_t root[] = {(wchar_t) letter, L':', L'\\', L'\0'};
        ULARGE_INTEGER free_here{}, total_here{};
        if (!GetDiskFreeSpaceExW(root, nullptr, &total_here, &free_here)) continue;
        free_bytes += free_here.QuadPart;
        total_bytes += total_here.QuadPart;
    }
}

// `bytes` of committed memory, nullptr when they are refused.  Windows makes a page file it manages larger when a commit
// needs it, and refuses commits until it has: a refusal for want of commit charge is asked again for up to half a second.
void* commit_memory(size_t bytes) {
    for (int attempt = 0;; ++attempt) {
        void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p != nullptr) return p;
        const DWORD e = GetLastError();
        if ((e != ERROR_COMMITMENT_LIMIT && e != ERROR_NOT_ENOUGH_MEMORY) || attempt >= 10) return nullptr;
        Sleep(50);
    }
}
}  // namespace

uint64_t memory_detail::page_file_room(uint64_t commit_limit, uint64_t ram) {
    uint64_t free_bytes = 0, total_bytes = 0;
    page_file_drives(free_bytes, total_bytes);
    return page_file_growth(page_file_entries(), commit_limit > ram ? commit_limit - ram : 0, ram, free_bytes, total_bytes);
}
#endif

bool can_commit(uint64_t bytes) {
#if defined(_WIN32)
    void* p = commit_memory((size_t) bytes);
    if (p == nullptr) return false;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    (void) bytes;
#endif
    return true;
}

uint64_t free_commit() {
#if defined(_WIN32)
    return available_commit().value_or(0);
#else
    return ~uint64_t{0};
#endif
}

uint64_t commit_with_growth() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return ~uint64_t{0};
    return ms.ullAvailPageFile + memory_detail::page_file_room(ms.ullTotalPageFile, ms.ullTotalPhys);
#else
    return ~uint64_t{0};
#endif
}

bool commit_ahead(uint64_t bytes, uint64_t keep) {
#if defined(_WIN32)
    if (free_commit() >= bytes + keep) return true;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return false;
    const uint64_t growth = memory_detail::page_file_room(ms.ullTotalPageFile, ms.ullTotalPhys);
    if (ms.ullAvailPageFile + growth < bytes + 2 * keep || !can_commit(bytes + keep)) return false;
    return free_commit() >= bytes + keep;
#else
    (void) bytes;
    (void) keep;
    return true;
#endif
}

void* alloc_reclaimable(size_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    if (bytes >= kReclaimableAllocThreshold) {
        void* p = commit_memory(bytes);
        if (p == nullptr) throw std::bad_alloc();
        return p;
    }
#endif
    return ::operator new(bytes);
}

void free_reclaimable(void* p, size_t bytes) noexcept {
    if (p == nullptr) return;
#if defined(_WIN32)
    if (bytes >= kReclaimableAllocThreshold) {
        (void) VirtualFree(p, 0, MEM_RELEASE);
        return;
    }
#else
    (void) bytes;
#endif
    ::operator delete(p);
}

namespace {
std::mutex g_promise_mu;
std::vector<std::pair<const void*, uint64_t>> g_promises;
}  // namespace

void promise_ram(const void* owner, uint64_t bytes) {
    const std::lock_guard<std::mutex> lk(g_promise_mu);
    for (auto& p : g_promises)
        if (p.first == owner) {
            p.second = bytes;
            return;
        }
    try {
        if (bytes > 0) g_promises.emplace_back(owner, bytes);
    } catch (const std::bad_alloc&) {   // not promised: the owner asks for its RAM as anything else does
    }
}

uint64_t promised_ram() {
    const std::lock_guard<std::mutex> lk(g_promise_mu);
    uint64_t n = 0;
    for (const auto& p : g_promises) n += p.second;
    return n;
}

std::string commit_exhausted_message(const std::string& doing) {
    return "commit charge used up" + doing + commit_headroom_note() + "; make the page file larger";
}

std::string ram_low_text(uint64_t avail, uint64_t floor, bool commit) {
    const std::string free = std::to_string(avail >> 20) + " MiB free";
    if (commit) return "commit charge used up (" + free + ", RAM plus page file)";
    return "RAM low (" + free + " < " + std::to_string(floor >> 20) + " MiB guard)";
}

}  // namespace basalt::platform
