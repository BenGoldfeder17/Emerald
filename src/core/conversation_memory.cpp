#include "basalt/core/conversation_memory.hpp"

#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <charconv>
#include <limits>
#include <sstream>
#include <string>


namespace basalt::core {

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo) {
    std::optional<uint64_t> result;
    std::string line;
    while (std::getline(meminfo, line)) {
        std::istringstream fields(line);
        std::string key, value, unit, extra;
        if (!(fields >> key) || key != "MemAvailable:") continue;
        if (result || !(fields >> value >> unit) || unit != "kB" || (fields >> extra)) return {};
        uint64_t kb = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), kb);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            kb > std::numeric_limits<uint64_t>::max() / 1024) return {};
        result = kb * 1024;
    }
    if (meminfo.bad() || (meminfo.fail() && !meminfo.eof())) return {};
    return result;
}

std::optional<basalt::platform::HostMemory> conversation_host_memory() {
    basalt::platform::HostMemory m;
    if (basalt::platform::host_available_memory(m)) return m;
    const std::string path = basalt::platform::meminfo_path();
    if (path.empty()) {
        // No memory accounting file here: take the platform probe's available-RAM reading, in bytes. It reports 0
        // when the query gives no reading, which stays unknown so admission fails closed.
        const uint64_t avail = basalt::platform::available_memory();
        if (avail == 0) return {};
        m = {};
        m.available = m.pinnable = m.host_available = m.host_pinnable = avail;
        return m;
    }
    return {};
}

std::optional<uint64_t> conversation_available_memory() {
    const auto m = conversation_host_memory();
    return m ? std::optional<uint64_t>(m->available) : std::nullopt;
}

std::optional<platform::RamGuardReading> conversation_memory_reading(ConversationFloor floor) {
    const auto m = conversation_host_memory();
    return m ? std::optional<platform::RamGuardReading>(conversation_memory_reading(*m, floor)) : std::nullopt;
}

Admission conversation_admission(bool guard_ok, uint64_t guard_floor, std::optional<uint64_t> available,
                                 uint64_t need, uint64_t floor) {
    Admission a;
    a.available = available.value_or(0);
    a.need = need;
    a.floor = floor;
    a.guard_floor = guard_floor;
    if (!available) a.check = AdmitCheck::NoTelemetry;
    else if (!guard_ok) a.check = AdmitCheck::BelowGuard;
    else if (!conversation_memory_admit(available, need, floor)) a.check = AdmitCheck::Short;
    return a;
}

Admission host_admission(bool guard_ok, uint64_t guard_floor, const std::optional<basalt::platform::HostMemory>& memory,
                         uint64_t need, ConversationFloor floor, uint64_t promised) {
    const auto beside = [&](uint64_t keep) { return keep > UINT64_MAX - promised ? UINT64_MAX : keep + promised; };
    if (!memory) return conversation_admission(guard_ok, guard_floor, std::nullopt, need, beside(floor.host));
    const platform::RamGuardReading r =
        conversation_memory_reading(memory->physical(), {beside(floor.host), beside(floor.cgroup)});
    const Admission ram = conversation_admission(guard_ok, guard_floor, r.available, need, r.floor);
    Admission commit = conversation_admission(true, 0, memory->commit_room, need,
                                              beside(basalt::platform::HostMemory::commit_floor(floor.host)));
    commit.commit = true;
    if ((bool) ram != (bool) commit) return ram ? commit : ram;
    // both refuse, or both admit: the one with more missing, or less to spare
    const auto wants = [](const Admission& a) {
        const uint64_t park = a.need > UINT64_MAX - a.floor ? UINT64_MAX : a.need + a.floor;
        return a.check == AdmitCheck::BelowGuard ? std::max(park, a.guard_floor) : park;
    };
    const uint64_t ram_wants = wants(ram), commit_wants = wants(commit);
    const uint64_t ram_missing = ram_wants > ram.available ? ram_wants - ram.available : 0;
    const uint64_t commit_missing = commit_wants > commit.available ? commit_wants - commit.available : 0;
    if (ram_missing != commit_missing) return ram_missing > commit_missing ? ram : commit;
    return ram_missing > 0 || ram.available - ram_wants <= commit.available - commit_wants ? ram : commit;
}

std::string conversation_refusal(const Admission& a) {
    const auto mib = [](uint64_t b) { return std::to_string(b >> 20); };
    const std::string free = (a.commit ? "commit charge (RAM plus page file) free " : "host free ") + mib(a.available) + " MiB";
    switch (a.check) {
    case AdmitCheck::NoTelemetry:
        return "host RAM telemetry unavailable";
    case AdmitCheck::BelowGuard:
        return free + " is below the RAM guard's " + mib(a.guard_floor) + " MiB floor";
    case AdmitCheck::Short:
        return free + " < required " + mib(a.need + a.floor) + " MiB (need " + mib(a.need) + " MiB + floor " + mib(a.floor) + " MiB)";
    case AdmitCheck::Admitted:
        break;
    }
    return "admitted";
}

} // namespace basalt::core
