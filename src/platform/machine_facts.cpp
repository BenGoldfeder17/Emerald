// src/platform/machine_facts.cpp - see include/basalt/platform/machine_facts.hpp.
#include "basalt/platform/machine_facts.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#endif

#include <cstdlib>

namespace basalt::platform {

namespace {

#if defined(_WIN32)
std::string variable(const wchar_t* name) {
    std::vector<wchar_t> text(32768);
    const DWORD n = GetEnvironmentVariableW(name, text.data(), (DWORD) text.size());
    return n > 0 && n < text.size() ? to_utf8(text.data()) : std::string();
}

std::string firmware_text(const wchar_t* name) {
    wchar_t text[256] = {};
    DWORD bytes = sizeof text - sizeof(wchar_t);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\BIOS", name, RRF_RT_REG_SZ, nullptr, text, &bytes) !=
        ERROR_SUCCESS)
        return {};
    return to_utf8(text);
}
#else
std::string variable(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? v : "";
}
#endif

}  // namespace

ComputerModel computer_model() {
#if defined(_WIN32)
    return {firmware_text(L"SystemManufacturer"), firmware_text(L"SystemProductName")};
#else
    return {};
#endif
}

std::optional<PageFile> page_file() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return std::nullopt;
    PageFile p;
    p.bytes = ms.ullTotalPageFile > ms.ullTotalPhys ? ms.ullTotalPageFile - ms.ullTotalPhys : 0;
    const uint64_t free = free_commit(), most = commit_with_growth();
    p.growth = most != ~uint64_t{0} && most > free ? most - free : 0;
    return p;
#else
    return std::nullopt;
#endif
}

std::string home_dir() {
#if defined(_WIN32)
    const std::string profile = variable(L"USERPROFILE");
    return profile.empty() ? variable(L"HOMEDRIVE") + variable(L"HOMEPATH") : profile;
#else
    return variable("HOME");
#endif
}

std::string home_leaf_name(std::string home) {
    while (!home.empty() && (home.back() == '\\' || home.back() == '/')) home.pop_back();
    const size_t at = home.find_last_of("/\\");
    return at != std::string::npos ? home.substr(at + 1) : std::string();
}

std::vector<std::string> personal_names() {
    std::vector<std::string> out;
    const auto add = [&](const std::string& s) {
        if (!s.empty()) out.push_back(s);
    };
#if defined(_WIN32)
    wchar_t text[512] = {};
    DWORD n = 512;
    if (GetUserNameW(text, &n)) add(to_utf8(text));
    for (const COMPUTER_NAME_FORMAT f : {ComputerNameNetBIOS, ComputerNameDnsHostname, ComputerNameDnsDomain}) {
        n = 512;
        if (GetComputerNameExW(f, text, &n)) add(to_utf8(text));
    }
    for (const wchar_t* v : {L"USERNAME", L"COMPUTERNAME", L"USERDOMAIN"}) add(variable(v));
#else
    for (const char* v : {"USER", "LOGNAME", "HOSTNAME"}) add(variable(v));
#endif
    add(home_leaf_name(home_dir()));
    return out;
}

}  // namespace basalt::platform
