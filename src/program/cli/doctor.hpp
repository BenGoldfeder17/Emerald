#pragma once

#include <string>
#include <vector>

namespace basalt::program::cli {

struct ServerArgs;

/// One finding of a check: a problem is an error line with its fix, the rest says what was found. `warn` marks a
/// finding that is no problem but worth a look; only the JSON report has any. `id` names the check in that report.
struct Finding {
    bool problem = false;
    std::string text;
    bool warn = false;
    std::string id = {};
};

/// The oldest NVIDIA driver release this build runs on: BASALT_MIN_DRIVER, which cmake/doctor.cmake sets for the platform
/// ("616.41" on Windows on Arm). `basalt doctor --json` gives it as driver.min. The installer, which has to know it
/// before basalt.exe has run, keeps a copy in installer/common.ps1; tools/test_driver_minimum.py holds the two equal.
constexpr const char* kNeedDriver = BASALT_MIN_DRIVER;

/// Whether driver release `installed` comes before `least`, part by part as numbers ("616.05" is before "616.41").
/// False when either is no release number: a driver that cannot be compared is not called old.
bool driver_older_than(const std::string& installed, const std::string& least);

/// The driver's CUDA version (cudaDriverGetVersion's 1000 * major + 10 * minor; 0 with no driver) against `need_major`,
/// the CUDA major this build's runtime is. `driver_name` is the driver's own version ("610.57.04"), empty when unknown.
/// `need_release` is the least driver release: a driver below it is a problem even when its CUDA would do, and every
/// problem names it.
Finding check_driver(int driver_cuda, const std::string& driver_name, int need_major,
                     const std::string& need_release = kNeedDriver);

/// The cards the process sees (`known` false when they could not be listed), against this build's compute capability.
struct DoctorCard {
    int number = -1;          ///< as nvidia-smi numbers it
    std::string name;
    int cc_major = 0, cc_minor = 0;
    unsigned long long vram_mib = 0;   ///< 0 when unknown
};
Finding check_gpus(const std::vector<DoctorCard>& cards, bool known, int build_cc);

/// What the machine has, for the JSON report (`basalt doctor --json`). Memory is in MiB; 0 is unknown.
struct MachineReport {
    bool queried = true;                ///< false when the checks skip the machine (the mock engine)
    int driver_cuda = 0;                ///< as check_driver reads it
    std::string driver_name;
    std::string driver_min = kNeedDriver;   ///< the release check_driver compares with
    bool cards_known = false;
    std::vector<DoctorCard> cards;
    bool cublas_loaded = false;
    std::string cublas_path, cublas_version;
    unsigned long long ram_total_mib = 0, ram_available_mib = 0;
    std::vector<Finding> findings;      ///< each with its id
};

/// A warning when the RAM this process can get is below `kRamWarnMib`; no problem either way. 0 available = unknown.
constexpr unsigned long long kRamWarnMib = 8192;
Finding check_ram(unsigned long long total_mib, unsigned long long available_mib);

/// The WSL2 advisory: its guest kernel limits CUDA page-locked host memory far below the guest's RAM. An empty
/// `Finding` (no line) on any other host.
Finding check_wsl(const std::string& os_name);

/// Video input's FFmpeg libraries: `version` ("FFmpeg 8 (libavformat 62.3.100)") and `path`, empty when they did
/// not load (`why` then says why). Missing FFmpeg is neither a problem nor a warning: most
/// installations read no video, and images and text work without it.
Finding check_video(const std::string& version, const std::string& path, const std::string& why);
/// The report as one JSON object: {"driver", "gpus", "cuda", "ram", "checks"}; see docs/configuration/doctor-json.md.
std::string machine_json(const MachineReport& r);

/// The machine's report: what machine_findings() judges, with the facts behind it.
MachineReport machine_report();

/// What the machine-side checks find: the driver, the GPUs, cuBLAS. Device queries only; no context is made.
std::vector<Finding> machine_findings();

/// The checks of `basalt doctor`, as `basalt serve` also runs them: the machine's (unless the server runs its mock
/// engine), the paths `sa` could not resolve, then the Python half (serve/doctor.py) run by `sa.python` in `root`. Each
/// problem is one error line under `tag`; with `quiet` false each passing check says what it found. True when there
/// is no problem.
bool run_checks(const char* tag, const std::string& exe, const std::string& root, const ServerArgs& sa, bool quiet);

/// Parsed command-line options for `basalt doctor`. Pure parser (no OS or GPU calls) so CPU tests cover it directly.
struct DoctorCli {
    bool help = false;
    bool report = false;
    bool json = false;
    std::vector<std::string> server_argv;   ///< argv[0], argv[1], and cleaned args for read_server_args()
    std::string error;                      ///< non-empty on malformed or conflicting options
};
DoctorCli parse_doctor_args(int argc, const char* const* argv);
const char* doctor_usage();

/// `basalt doctor [--config FILE | MODEL.basalt] [--python PY] [--json] [--models-dir DIR] [server args...]`: the checks,
/// every line printed; 1 when there is a problem, else 0. With --json nothing is logged and one JSON object is written to
/// standard output instead (docs/configuration/doctor-json.md); the exit code is the same. With --report: doctor_report.
int doctor_subcommand(int argc, char** argv);

/// `basalt doctor --report [--config FILE | MODEL.basalt]`: a short text about the computer, the memory settings and the
/// engine's plans, without private data, for the owner to post (doctor_report.hpp, docs/configuration/doctor-report.md).
/// It goes to standard output; nothing is checked, no model is loaded and no Python runs. Without a config or a model on
/// the command line it reads basalt_config.json in `root`. Always 0.
int doctor_report(const std::string& exe, const std::string& root, const ServerArgs& sa);

/// `basalt config check FILE [--json] [--python PY]`: reads the --config file as the server does and names every setting it
/// would refuse (serve/config_check.py); 0 when the file is fine, 1 when it has errors, 2 when it could not be checked.
int config_subcommand(int argc, char** argv);

}  // namespace basalt::program::cli
