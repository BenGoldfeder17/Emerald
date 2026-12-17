<p align="center"><img src="assets/emerald.png" alt="Emerald" width="128"></p>

# Emerald: local AI for the RTX Spark N1X, built on Basalt

Emerald is a local AI inference platform for RTX Spark laptops with the N1X chip, running Windows on Arm. It is built on the
architecture of [Basalt](https://github.com/jesdga95/basalt), Jesús Gulfo's inference engine for NVIDIA Blackwell GPUs, and
serves **Qwen4-35B-A3B** (MoE, NVFP4) and **Qwen3.8-27B** (dense, NVFP4) on the laptop's GPU through OpenAI- and
Anthropic-compatible APIs.

Basalt now supports Windows on Arm and compute capability 12.1 itself. This source is Basalt main with, on top of it: two
engine options for the N1X (`--gpu-wait` and `--embedding-gpu`), engine work on the Qwen4-35B-A3B part that was measured on
the laptop ([what Emerald adds](#what-emerald-adds-to-basalt)), and configurations measured on the laptop for both packs.
The engine, its kernels, the server and the model packs are Basalt's work; see [Credits](#credits). Emerald is an
independent project by [BenGoldfeder17](https://github.com/BenGoldfeder17): it is not part of Basalt, and Basalt's author
does not support it. The program and its commands keep Basalt's name (`basalt.exe`).

Based on Basalt `v0.8.0` ([`bb70ebec`](https://github.com/jesdga95/basalt/commit/bb70ebecd1eb7615221bd458f9b0357fb923d13e)) of 2026-12-15. Basalt's own
documentation is kept in [`docs/`](docs/) and applies here except where this page says otherwise.

**Emerald 1.0.0** (December 2026) is the current [prebuilt download](#quick-start-prebuilt-100) for both models. It rebases onto **Basalt `v0.8.0`** (`bb70ebec`) plus selected post-`v0.8.0` Windows and Blackwell kernel updates: integrated-GPU `StayAwake` (keeps display and system awake while serving on Windows iGPUs), Windows working-set conversation-switch fix, `mid_chain` timeout fix, wide-window `k8` warp split, zero-spill Blackwell prefill kernels (`i8_gemm`, `gdn_prompt` streaming + low-SM stripe scheduling, `moe_fp4_tma`, thin BF16 GEMM), `--embedding-gpu` for Qwen4-35B-A3B from [PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5) by [@StefanoMarchesi](https://github.com/StefanoMarchesi), unified-memory elastic-KV RAM trim (**-22.7% cold start** and **-5.52 GiB** locked host RAM on `4×262K int8`), and opt-in default-off `--route-coprune` and `--drift-guard` for optional +12% decode throughput. Against Emerald `v0.8.0` baseline on N1X, 1.0.0 lifts 16K prefill **+4.2%** on Qwen3.8-27B (`2,870 → 2,989 tok/s`) and **+2.5%** on Qwen4-35B-A3B (`7,601 → 7,793 tok/s`) with 6/6 bit-exact greedy parity across both models. Earlier 0.5.67/0.5.68 introduced Emerald's RTX Spark N1X (`sm_121a`, 48 SMs) kernel and runtime stack (~19% faster decode and +22.8% faster 16K prefill over 0.4.1; [#7](https://github.com/BenGoldfeder17/Emerald/discussions/7) measured +17% in real agent sessions). The [November releases](#the-november-releases-qwen38-27b-prebuilt), 0.1.0 and 0.2.0, were an older engine that runs Qwen3.8-27B only; their section is kept below.

## Recent benchmarks

Recent runs on RTX Spark N1X hardware (the 8 newest runs; all runs and measurement commands are in [`BENCHMARKS.md`](BENCHMARKS.md)). Post your own runs and hardware notes in [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) ([submit a benchmark](https://github.com/BenGoldfeder17/Emerald/discussions/new?category=benchmarks)).

<!-- BENCHMARKS:START -->
| Date | By | Hardware | Model | Speed (tok/s) | Run |
|---|---|---|---|---|---|
| 2026-12-15 | [@Neg-Rey](https://github.com/Neg-Rey) | Asus ProArt P16, RTX Spark N1X, 128 GB (96 GB GPU carve-out)… | Qwen4-35B-A3B NVFP4 (0.5.68, Basalt 0.7.2) | 152.6 conv, 314.4 struct, 121.0 prose; 7,964 prefill at 16K, 7,606 at 64K | [#9](https://github.com/BenGoldfeder17/Emerald/discussions/9) |
| 2026-12-11 | [@codex22](https://github.com/codex22) | MSI Prestige N16 Flip AI+ 128GB | Qwen4-35B-A3B (0.5.68) | 164 conv, 318 struct, 117 prose, 7660-7960 prefill | [#8](https://github.com/BenGoldfeder17/Emerald/discussions/8) |
| 2026-12-10 | [@Neg-Rey](https://github.com/Neg-Rey) | Asus ProArt P16 N1X - 96 GB carve-out for GPU | Qwen4-35B-A3B NVFP4 + MXFP8 (0.5.67) | NVFP4: 181 code / 147 prose / 134 3D render (+17% vs 0.4.1); MXFP8: 130 / 114 / 94 | [#7](https://github.com/BenGoldfeder17/Emerald/discussions/7) |
| 2026-12-10 | [@JHaerting](https://github.com/JHaerting) | ASUS ProArt P16, 64GB GPU | Qwen4-35B-A3B (0.5.67) | 143.1 conversation, 304.9 structured, 111.2 prose; 7,573 16K prefill; 7,277 64K prefill | [#6](https://github.com/BenGoldfeder17/Emerald/discussions/6) |
| 2026-12-09 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14, 36.5 GiB GPU | Qwen4-35B-A3B (0.5.67) | 146 conv, 304–306 struct, 110–111 prose, 7,110–7,346 prefill | [0.5.67](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.5.67) |
| 2026-12-08 | [@StefanoMarchesi](https://github.com/StefanoMarchesi) | RTX Spark N1X, 44 GiB GPU | Qwen4-35B-A3B (0.4.1) | 88–91 prose, 263–278 struct, 318 (4×), 5,338 prefill | [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) |
| 2026-12-08 | [@StefanoMarchesi](https://github.com/StefanoMarchesi) | RTX Spark N1X, 44 GiB GPU | Qwen4-35B-A3B (0.4.1, 2× loop) | 71 prose, 214 struct, 246 (4×), 3,875 prefill | [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) |
| 2026-12-06 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14, 37.4 GiB GPU | Qwen4-35B-A3B (0.4.1) | 87–92 essay, 190–204 code, 368 (4×), 6,321 prefill | [#3](https://github.com/BenGoldfeder17/Emerald/discussions/3) |
<!-- BENCHMARKS:END -->

## Qwen4-35B-A3B and Qwen3.8-27B on the N1X

Measured with this source on an HP OmniBook X 14 (RTX Spark N1X, 64 GB of unified memory, GPU share 37,376 MiB / Windows
26.2 GB), on AC power, thinking off, `"kv": "int8"`, `"gpu-wait": "lazy"`, four conversations at once (`"max-running": 4`),
one request at a time except where a row says otherwise:

| | Qwen4-35B-A3B (262,144 context, 34.38 GB Basalt 0.7.1 pack) | Qwen3.8-27B (131,072 context) |
|---|---|---|
| Pack size on disk | 34.38 GB (calibrated NVFP4 + `dense_i8` + `head_i8` + FP8 HC + `IQ4_NL` PLE) | 21.1 GB |
| Start to ready (cold) | 15.7 to 18.3 s | 8.6 s |
| Essay, temperature 0.4 | 87 to 92 tok/s (temperature 0: 95 to 102 tok/s) | 34.1 tok/s |
| Code, temperature 0 | 190 to 204 tok/s | 88.9 tok/s |
| Cold read of an 8,843-token prompt | 2.1 s first read (4,387 tok/s), 1.24 s warmed (7,140 tok/s) | 2.73 s |
| 70,400-token cold prompt: first read, then follow-up | 11.1 s (6,321 tok/s), then 0.17 s | not run |
| 193,500-token cold prompt | 29.6 to 31.0 s (6,247 to 6,545 tok/s) | not run |
| Three 193,000-token conversations answering at once + code | 6.0 s (**217 tok/s**, 0 experts evicted, peak 29,614 MiB) | not run |
| GPU memory after load | 22,589 MiB (22.1 GiB) | 20,502 MiB (20.0 GiB) |
| Host CPU while generating | 0.38 to 0.56 of a core | 0.41 to 0.48 of a core |
| GPU power while generating | 38 to 47 W | 49 to 50 W |
| Four requests at once, all tokens together | **191 to 194 tok/s** (4 different), **368 tok/s** (4 code) | 74 to 77 tok/s (4 different), **167 tok/s** (4 code) |
| Text at temperature 0, requests at once against each alone | the same (12/12 + `batch_identity.py` at 2 & 4 slots) | the same (12/12) |

- **Emerald 0.5.67 vs 0.4.1 (ABBA on the same laptop, same 37,376 MiB GPU share, `basalt-bench -t conv,struct,prose -p 16384 --seed 42`, `--kv int8 --gpu-wait lazy --max-running 4 --vram-reserve-mib 1024`):**
  - Default `0.5.67` (auto `--ple-io vram` when >=12.5 GiB VRAM remains): **`conv` 146.1 tok/s (+24.8%)**, **`struct` 303.6–305.9 tok/s (+11.3%–12.1%)**, **`prose` 110.5–110.8 tok/s (+32.3%–32.7%)**, **weighted decode 227.3–228.5 tok/s (+19.0%–19.6%)**, **`pp16384` 7,110–7,346 tok/s (+22.8%–26.9%)** over 0.4.1 (`117.1 / 272.8 / 83.5 / 191.0 / 5,788 tok/s`). Each range runs from the two-run average to the better run; the lower runs were 301.2 `struct`, 110.1 `prose` and 6,874 `pp16384`.
  - Opt-in `--exp dflash2_nvfp4=1`: **`147.8 conv (+26.3%)`**, **`306.5 struct (+12.4%)`**, **`113.2 prose (+35.6%)`**, **`230.4` weighted (+20.7%)**, **`7,349.5` pp16384 (+27.0%)** — `GREEDY IDENTICAL` vs 0.4.1.
  - With `--ple-io direct` (zero extra VRAM for the n-gram table): **`123.7 conv (+5.7%)`**, **`290.7 struct (+6.6%)`**, **`90.9 prose (+8.9%)`**, **`204.5` weighted (+7.1%)**, **`6,066` pp16384 (+4.8%)**.
  - The ABBA's candidate was Emerald's N1X performance stack on the 0.4.1 base, before the rebase onto Basalt `v0.7.2` +
    `main` (PR #4). One run of the 0.5.67/0.5.68 engine (`c42588fe`) with the same
    command and default options gave `conv` 142.4, `struct` 301.1, `prose` 110.6 and `pp16384` 7,415 tok/s.
  - In community use: +17% writing speed over 0.4.1 across three OpenCode sessions on a 128 GB ProArt P16
    ([#7](https://github.com/BenGoldfeder17/Emerald/discussions/7)). Unseeded runs of the community preset across
    N1X laptops ([#6](https://github.com/BenGoldfeder17/Emerald/discussions/6),
    [#8](https://github.com/BenGoldfeder17/Emerald/discussions/8),
    [#9](https://github.com/BenGoldfeder17/Emerald/discussions/9)) span roughly 136 to 164 `conv`, 304 to 319 `struct`
    and 111 to 127 `prose`, so a single unseeded `conv` or `prose` figure moves by about 10%.
- **Against Emerald 0.4.0 and 0.3.0 (same laptop, same 37,376 MiB GPU share):** 0.4.1 rebases onto finalized Basalt `v0.7.1`,
  supporting the official **34.38 GB** HF pack (`FP8` hyper-connections + exact `head_i8` with PDL top-k + rebuilt `IQ4_NL`
  PLE, 1.83 GB smaller than 0.4.0's pre-0.7.0 local `hc8` pack and 11.8 GB smaller than 0.3.0's 46.2 GB pack). Compared to
  0.4.0, multi-slot workloads are faster: `batch_identity.py` reaches **182.5 tok/s** at 2 slots (+8%) and **226.2 tok/s**
  at 4 slots (+6%), 4 mixed requests reach **191–194 tok/s** (+3.5%), and 3×193k + code finishes in **6.0 s / 217 tok/s**
  (+8%, 0 experts evicted). Solo essay/code is ~5–8% below 0.4.0 (87–92 / 190–204 vs 98–103 / 209–213 tok/s) because 0.4.1
  runs Basalt 0.7.1's exact full-vocab int8 head (`head_i8`, exact even with unrestricted sampling) rather than 0.4.0's 2-bit
  screened `Q8_0` head.
- **When and how.** Measured 2026-12-06 against the official HF pack (`--revision 8d5b2768`, SHA-256 `82d6bdee...`): two
  `bench_q4.py` passes for Qwen4 essay/code/CPU/power, one salted cold prefill pass each at 70.4k and 193.5k (`long_test.py`),
  one `held_test.py` (3×193k + code), one `concurrent_test.py` (4 mixed × 2 + 4 code), `exact_test.py` (4/4) and
  `sampling_test.py` (9/9) vs `--spec 0`, `batch_identity.py` (2 & 4 slots), and one full pass for Qwen3.8-27B.
- Answer quality was not measured independently here. For Qwen4-35B-A3B's calibrated NVFP4 + `dense_i8` + `head_i8` + `IQ4_NL`
  rounding against BF16 see Basalt's [precision page](docs/precision/qwen4-35b-a3b.md).

## Status

| | |
|---|---|
| Works | **Qwen4-35B-A3B** (official 34.38 GB Basalt 0.7.0/0.7.1 `Qwen4-35B-A3B-NVFP4.basalt`, `--revision 8d5b2768`, SHA-256 `82d6bdee...`, DFlash 2 drafter, 262,144 context, four conversations at once) and **Qwen3.8-27B** (`Qwen3.8-27B-QUASAR-NVFP4.basalt`, DFlash 2 drafter, up to 131,072 context): `basalt serve` with the OpenAI and Anthropic APIs, tool calls, JSON schemas, the conversation cache. |
| Tested on ARM64 | Basalt's CPU test suite (`ctest -L cpu -LE avx512`: 102 of 102 pass; six x86-only tests disabled by Basalt on Arm64). End-to-end exactness on Qwen4 (34.38 GB pack): `exact_test.py` (4/4) and `sampling_test.py` (9/9, top-k 20/40/100, JSON schemas, multi-tool) identical against `--spec 0`; `batch_identity.py` **BATCH IDENTICAL** at 2 slots (182.5 tok/s) and 4 slots (226.2 tok/s); `concurrent_test.py` 12/12 identical on both Qwen4 and 27B; 70.4k and 193.5k cold reads and three 193k conversations answering at once (0 experts evicted). |
| Changed in 0.5.67 | Rebased on Basalt `v0.7.2` / `main` (`fcc315e7`, 2026-12-09, via [PR #4](https://github.com/BenGoldfeder17/Emerald/pull/4) by [@StefanoMarchesi](https://github.com/StefanoMarchesi), carrying over the experimental looped adapter and `jesdga95/basalt#1795` tool-call fix), plus Emerald's 48-SM N1X performance stack (`head_i8` exact 6-bit bit-plane screening, single-graph DFlash 2 + opt-in `dflash2_nvfp4=1`, 48-SM `mid_chain` QKV-first split, fused `hc_fp8_mix` Q8_1 up kernel, 32-row 3-stage NVFP4 `moe_tile` + `.L2::256B` prefetch + early PDL, auto VRAM-resident PLE GPU gather, all-resident DFlash 2 `0.65x` parallel-block threshold, and `dmtp` `--gpu-wait lazy`). |
| Changed in 1.0.0 | Rebased on Basalt `v0.8.0` (`bb70ebec`, 2026-12-15) plus post-`v0.8.0` Windows and Blackwell updates: `basalt doctor`, `basalt config check`, `--kv-pool`, `--gpu-plan`, static CUDA runtime with lazy cuBLAS loading, `pyproject.toml`/`uv.lock`, upstream compact integrated-GPU NVFP4 bulk MoE tiles (`#2324`), exact int8 LM head screening (`#2417`), fused `hc_fp8_mix` Q8_1 up kernel (`#2225`), exact `:turn` slot continuation, Windows iGPU `StayAwake` (`#2320`), Windows working-set conversation-switch fix (`#2906`), `mid_chain` plain-load fix (`#2230`), wide-window `k8` warp split (`#2760`), zero-spill Blackwell prefill kernels (`#2646`, `#2649`, `#2650`, `#2653`), sparse MoE L2 fix (`+2.5%` Q4 / `+4.2%` Q3.8 16K prefill), unified-memory elastic-KV RAM skip (`-4.9 s` cold start, `-5.52 GiB` locked RAM on `4×262K int8`), `--embedding-gpu` for Qwen4-35B-A3B ([PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5)), and opt-in default-off `--route-coprune` (`#2246`) and `--drift-guard` (`#2262`). |
| Changed in 0.5.68 | `basalt-bench --community` writes its row on the N1X under Windows: the bench takes the runtime's word for an integrated GPU, records its carve-out as the GPU's memory and asks for `--power-label W` before it starts. `basalt-device` ships in `bin\`, so `--hardware` and `--community` measure the host-to-device copy speed from the download. The engine is 0.5.67's. |
| Not tested | Qwen3.8-Flash-Next (the same model part as Qwen4-35B-A3B, never loaded here), Basalt's other models (not built here), image and video input, more than one GPU, and the upstream BF16 perplexity gate. |

The release figures above were measured on one laptop; community runs on other N1X configurations live in [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions) and [`BENCHMARKS.md`](BENCHMARKS.md). Please report problems with Emerald in this repository, not to Basalt.

## Quick start (prebuilt 1.0.0)

No compiler is needed. You need an RTX Spark laptop with the N1X chip running Windows 11 on Arm, a current NVIDIA driver, an
ARM64 Python 3.12 or newer (or `uv`), and about 38 GB of free disk for the Qwen4-35B-A3B pack.

1. Download `emerald-v1.0.0-windows-arm64.zip` from [Releases](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.0.0)
   and unzip it. The executables are not code-signed.
2. Add NVIDIA's cuBLAS library, which the engine loads at start. Download the `libcublas` archive from
   <https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-arm64/> and copy `cublas64_13.dll` and
   `cublasLt64_13.dll` from its `bin\arm64` folder into the unzipped folder's `bin`, beside `basalt.exe`.
3. In a command prompt in the unzipped folder, set up the server's Python environment and download the **34.38 GB** Basalt
   model pack from the Basalt author's Hugging Face repository (pinned to revision `8d5b2768`):

   ```bat
   uv sync
   .venv\Scripts\pip install huggingface_hub
   .venv\Scripts\hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 8d5b2768 --local-dir models
   ```

   Expected file: `34,384,266,513` bytes, SHA-256 `82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371`.

4. Check your setup and start:

   ```bat
   bin\basalt.exe doctor
   bin\basalt.exe config check basalt_config.json
   bin\basalt.exe serve --config basalt_config.json
   ```

The model loads in about 16 to 17 seconds. The API is then at `http://127.0.0.1:8080/v1` and the web UI at
`http://127.0.0.1:8080/`. If Windows reports that `MSVCP140.dll` or `VCRUNTIME140.dll` is missing, install Microsoft's
[Visual C++ Redistributable for ARM64](https://aka.ms/vc14/vc_redist.arm64.exe). The download's `basalt_config.json` is the
one in this repository ([Configuration](#configuration)); for Qwen3.8-27B see the note there.

**Coming from 0.5.68, 0.5.67, 0.4.1, 0.4.0 or 0.3.0:**
- If you already have the **34.38 GB** `Qwen4-35B-A3B-NVFP4.basalt` from `jesdga/Qwen4-35B-A3B-Basalt` (SHA-256
  `82d6bdee...`), from 0.5.68, 0.5.67, 0.4.1 or from hitting `v0.4.0`'s missing `hc8` error, **keep that file** — just upgrade to
  `emerald-v1.0.0-windows-arm64.zip`.
- If you still have the older 46.2 GB (0.3.0) or 36.2 GB pre-0.7.0 (`hc8`) pack, re-download using the pinned `--revision 8d5b2768`
  command above.
- Coming from 0.2.0: `parallel` is now `max-running`, `max-context` is per conversation, and unknown config keys stop the start.

## Build from source

You need an RTX Spark laptop with the N1X chip running Windows 11 on Arm, a current NVIDIA driver, an ARM64 Python 3.12 or
newer (or `uv`), and:

- Visual Studio 2026 Build Tools with the MSVC ARM64 toolset (19.51 was used) and a Windows SDK, CMake 3.24 or newer and Ninja.
- The CUDA 13 toolkit for `windows-arm64`. NVIDIA publishes it as archives at
  <https://developer.download.nvidia.com/compute/cuda/redist/>; no installer is needed. Release 13.4.2 was used, with these
  packages unpacked into one folder so that their `bin`, `include` and `lib` directories merge: `cuda_nvcc`, `cuda_cudart`,
  `cuda_crt`, `libnvvm`, `libnvptxcompiler`, `cccl`, `libcublas`, `libnvjitlink`, `cuda_nvrtc`, `cuda_nvml_dev`, `cuda_nvtx`
  and `cuda_profiler_api`.

From a command prompt, with the CUDA folder at `C:\cuda-13.4.2` (change both paths to match your machine):

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" arm64
set "CUDA_PATH=C:\cuda-13.4.2"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\arm64;%PATH%"

git clone https://github.com/BenGoldfeder17/Emerald emerald
cd emerald
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DBASALT_MODELS=qwen35;qwen4exp" -DCMAKE_CUDA_ARCHITECTURES=121 ^
  "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%/bin/nvcc.exe" "-DCUDAToolkit_ROOT=%CUDA_PATH%" ^
  "-DCUDAToolkit_LIBRARY_DIR=%CUDA_PATH%/lib/arm64"
cmake --build build -j 6
```

The build takes 15 to 20 minutes and the executables land in `bin\`. Two settings make it an N1X build:

- `-DCMAKE_CUDA_ARCHITECTURES=121` builds for compute capability 12.1 (the default, 120, is Basalt's desktop RTX 50 target).
- `-DBASALT_MODELS=qwen35;qwen4exp` builds the two model parts measured here: Qwen3.8-27B and Qwen4-35B-A3B.

Then, in the same command prompt (it has the CUDA libraries on its path), set up the server's Python environment (`pyproject.toml` / `uv.lock`, created automatically if `uv` is installed during CMake builds), download a
pack from the Basalt author's Hugging Face repositories and start:

```bat
uv sync
.venv\Scripts\pip install huggingface_hub
.venv\Scripts\hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 8d5b2768 --local-dir models
bin\basalt.exe config check basalt_config.json
bin\basalt.exe serve --config basalt_config.json
```

The Qwen4-35B-A3B pack is a **34.38 GB** download (`34,384,266,513` bytes, SHA-256 `82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371`), most of it an `IQ4_NL` n-gram table that stays on the SSD. The model loads in
about 16 to 18 seconds. The API is then at `http://127.0.0.1:8080/v1` and the web UI at `http://127.0.0.1:8080/`.

## Configuration

The repository's `basalt_config.json` is the Qwen4-35B-A3B configuration measured above:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "gpu": "0",
      "max-context": 262144,
      "kv": "int8",
      "fit-max-tokens": true,
      "max-running": 4
    }
  ],
  "engine": {
    "vram-reserve-mib": 1024,
    "ram-reserve-mib": 4096,
    "resident-budget-gib": 6,
    "conversation-cache-mib": 2048,
    "conversation-cache-disk-mib": 8192,
    "gpu-wait": "lazy"
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

- **Context and conversations:** `max-context` is the context of one conversation and `max-running` the number of
  conversations served at once. The memory for them grows as they are used: about 700 MiB of GPU memory per 70,000 tokens
  held.
- **Windows RAM:** this source keeps no copy of the model's experts in RAM when all of them fit in GPU memory, which they
  do on the N1X at both GPU shares tried (28,672 and 37,376 MiB). Windows then keeps 17.3 to 17.5 GB of 34.7 free after
  the load. Before this change the engine's defaults page-locked 10 to 13 GiB of experts in RAM here and left Windows
  3 GB. `resident-budget-gib` caps that copy where one is still made (a GPU share too small for all the experts) and does
  nothing otherwise. Do not raise `ram-reserve-mib` towards the free RAM: the engine also uses it as a floor while serving
  and holds requests back when free RAM is below it.
- **Qwen3.8-27B:** set `model` to `models/Qwen3.8-27B-QUASAR-NVFP4.basalt` (`hf download jesdga/Qwen3.8-27B-Basalt
  Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models`, 21 GB), `max-context` to 131072 and leave `resident-budget-gib`
  out. On a 28,672 MiB GPU share the engine does not start this model at 262,144.
- **A key the engine does not know stops the start.** `bin\basalt.exe --list-flags` prints the options a build accepts,
  `bin\basalt.exe config check basalt_config.json` validates a config file offline, and `bin\basalt.exe doctor` checks the
  driver, GPU, Python environment, and cuBLAS libraries.
- **Everything else:** Basalt's [configuration](docs/configuration/index.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md)
  and [Qwen3.8-27B](docs/models/qwen38-27b.md) pages.

## What Emerald adds to Basalt

### Options for the N1X

Each is a command-line flag and, without the dashes, a key in the config's `engine` section. Both are off unless set.

| Option | What it does | Measured on the N1X |
|---|---|---|
| `--gpu-wait lazy` | The CPU thread that waits for the GPU sleeps through most of each wait and spins only at the end. Other modes: `auto` (default), `spin`, `yield`, `block`. | Qwen4-35B-A3B: the engine's processes use 0.55 of a core while generating instead of 1.06, with the same text at temperature 0; code is 2% slower (194 against 198 tok/s, before the work below). Qwen3.8-27B: 0.38 to 0.48 of a core instead of 1.03, and about 5% slower in one run each (essay 32.4 against 34.1 tok/s, code 74.6 against 78.8). |
| `--embedding-gpu` | Qwen3.8-27B and Qwen4-35B-A3B (one GPU; Qwen4-35B-A3B added on `main` in [PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5), not in the 0.5.68 zip): keeps the token embedding (2.4 GiB BF16; 515 MiB Q8_0) in GPU memory instead of page-locked system RAM, which leaves that much more RAM to Windows. | Qwen3.8-27B: at 65,536 context the model takes 22,709 MiB of GPU memory with it, and the text at temperature 0 is the same. At 131,072 with four conversations on a 28,672 MiB GPU share the start stops, 212 MiB short: leave it off above 65,536 there. Qwen4-35B-A3B on a 32 GiB GPU share (4 slots, 262,144 context, `--kv nvfp4`, `--ple-io direct`): GPU memory after start 23,066 to 23,578 MiB, decode 193 tok/s (1 request) and 250–253 (2 requests) vs 193–194 and 255 without it (within run-to-run spread), identical text at temperature 0. On borderline GPU shares (~34–37 GiB) using auto `--ple-io vram`, check that the extra 515 MiB does not push the n-gram table back to SSD. |

### Experimental options

Off by default (zero overhead and identical output unless passed on the command line or in `basalt_config.json`):

| Option | What it does | Notes |
|---|---|---|
| `--loop-adapter PATH` (`--loop-passes N`) | Qwen4-35B-A3B only (experimental, from [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) / Basalt `#1845`): loads a looped-adapter `.safetensors` + `.json` checkpoint (such as [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)) and repeats core layers 12–27 `N` times per token (`2` = 56 visits, `3` = 72 visits) using the resident weights. | Can be passed directly to `basalt.exe serve --config basalt_config.json --loop-adapter PATH --loop-passes 2` or under `"engine"` / `"models"` in `basalt_config.json`. See [`docs/precision/looped-adapter.md`](docs/precision/looped-adapter.md). |
| `--route-coprune [safe\|K:W[:P]]` | Qwen4-35B-A3B only (**opt-in lossy**, default off; from Basalt `#2246`): core-anchored window-coherent MoE expert pruning in multi-token verify windows. Keeps each token's top `K` core experts plus experts already activated by other tokens in the window for free, dropping low-mass single-token orphans and L1-renormalizing. | Measured on N1X (`safe` = `4:0.16:2`): **`conv` 150.2 (+12.4%)**, **`struct` 334.4 (+12.0%, exact 7,230-token stop)**, `prose` 108.6 (-5.0%). Best on wide verify windows (`T=5..8`) and structured/code generation. |
| `--drift-guard [d30\|d55\|D_max]` | All served models (**opt-in lossy**, default off; from Basalt `#2262`): bounded-deficit greedy speculative verifier with a bidirectional Red-Zone shield protecting digits, operators, indentation, negations, and `<tool_call>` spans. | Sampled requests, JSON/tool calls, grammar, and `logit_bias` stay strictly exact. Composes with `--route-coprune` on greedy workloads. |

### Engine work on top of Basalt 0.8.0 (1.0.0)

In **1.0.0**, Emerald rebases onto **Basalt `v0.8.0`** (`bb70ebec`, 2026-12-15) — adopting upstream's 808 commits since `v0.7.2` including `basalt doctor`, `basalt config check`, `--kv-pool` (`on|full|N`), `--gpu-plan` memory planning, static CUDA runtime with lazy cuBLAS loading, single-source `data/flags.toml`, `pyproject.toml`/`uv.lock`, upstream's compact integrated-GPU NVFP4 bulk MoE tiles (`#2324`), exact int8 LM head screening (`#2417`), and fused `hc_fp8_mix` Q8_1 up kernel (`#2225`) — and adds verified post-`v0.8.0` Windows & Blackwell improvements alongside Emerald's N1X stack:
- **Windows iGPU stability & UX:** Windows integrated-GPU `StayAwake` (`#2320`, keeps system and display awake while serving), Windows working-set soft-max fix (`#2906`, avoids trimming resident pages on first conversation-cache lock), `mid_chain` plain-load staging (`#2230`), and wide-window BF16/Q8 `window_gemm k8` 4-column warp split (`#2760`).
- **Unified-memory elastic-KV RAM trim:** skips pinning a duplicate page-locked elastic-KV RAM expert complement upfront on Windows paging iGPUs when all experts and prompt buffers already live in VRAM (cuts `4×262K int8` cold start from **21.50 s → 16.62 s (-22.7%)** and returns **5.52 GiB** of locked RAM to Windows; disableable via `--exp trim_elastic_ram=0`).
- **Blackwell prefill wins (`sm_121a`, 48 SMs):** warpgroup `setmaxnreg` zero-spill `i8_gemm` (`#2646`), `gdn_prompt` streaming loads & low-SM stripe scheduling (`#2649`), `moe_fp4_tma` 16-byte streaming epilogue (`#2650`), thin BF16 GEMM dispatch (`#2653`), and removing sparse MoE `.L2::256B` prefetch in `src/prefill/moe_fp4_common.cuh` while preserving dense `.L2::256B` in `fp8_tma/common.cuh` (**+4.2%** Qwen3.8-27B and **+2.5%** Qwen4-35B-A3B 16K prefill).
- **`--gpu-wait` (`auto|spin|yield|block|lazy`):** registered in `data/flags.toml` and wired across Qwen3.8-27B dense decode/draft, Qwen4-35B-A3B solo/batch verify, DFlash 2, and DMTP.
- **`--embedding-gpu` (Qwen3.8-27B & Qwen4-35B-A3B via [PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5)):** keeps the token embedding in VRAM instead of pinned RAM, with `--gpu-plan` VRAM/RAM accounting for both architectures.
- **Auto VRAM-resident PLE n-gram table (`--ple-io auto|vram`) & all-resident RAM skip:** places the 10.73 GiB `IQ4_NL` PLE table in VRAM when >=12.5 GiB remains after loading experts, skips redundant RAM expert copies when every expert fits in VRAM, accounts for VRAM PLE in `--gpu-plan`, and pads bucketed batch-graph PLE indices safely on `v0.8.0`.
- **48-SM N1X tuning & opt-in bandwidth flags:** `<80`-SM 4,096-token startup warm-up cap, 48-SM `mid_chain` QKV-first split, `N=2048` QSA early PDL, DFlash 2 solo graph capture, Windows NTSTATUS child exit codes, Windows integrated-GPU `basalt-bench --community` + `basalt-device` packaging, experimental `--loop-adapter` / `--loop-passes`, and opt-in default-off `--route-coprune` (`#2246`) and `--drift-guard` (`#2262`).

### Engine work on top of Basalt 0.7.2 (0.5.67)

In 0.5.67 Emerald rebases onto Basalt `v0.7.2` / `main` (`fcc315e7`, incorporating [PR #4](https://github.com/BenGoldfeder17/Emerald/pull/4) by [@StefanoMarchesi](https://github.com/StefanoMarchesi) with follow-up fixes for looped-adapter `cache_size` VRAM accounting, `model_loop_kernels` stack-limit scanning, and `dmtp` `--gpu-wait lazy`), bringing:
- **Basalt `v0.7.2` + `main` (`fcc315e7`):** DMTP block drafter support, `--thinking-max-codeblocks`, `--script-filter`, long-context top-k cluster kernel, page-locked conversation cache parking, and the repeated tool-call fix (`jesdga95/basalt#1795`).
- **Exact 6-bit bit-plane `head_i8` two-stage screening:** packs a 365 MiB 6-bit proxy of the int8 LM head (`dense_w8a8.cu`) to screen all 248,805 rows and compute exact int8 logits on every survivor, with PDL overlap and removal of redundant `q8_1` work — 100% bit-exact (`GREEDY IDENTICAL`).
- **48-SM N1X kernel tuning (`sm_121a`):**
  - `moe_tile`: 32-row 3-stage NVFP4 tiles (`46 KB` SMEM → 2 CTAs/SM + `shared_expert` overlap) with `.L2::256B` prefetch and `route_plan` early PDL.
  - `mid_chain` & QSA: 48-SM QKV-first tile split and `N=2048` QSA early PDL.
  - `hc_fp8_mix`: fused `native_quantize_q8_1` inside the double-buffered 4-subtile up kernel plus `down_small` `token < m` store guard and `.L2::256B` weight streaming.
  - Prefill `moe_fp4` & `window_gemm`: `.L2::256B` streaming weight prefetch.
- **DFlash 2 single-graph capture, early PDL & all-VRAM-resident window sizing:** captures solo, commit, and batch DFlash 2 passes as single CUDA graphs, keeps 1-stage 4–5 CTA/SM occupancy with `.L2::256B` + `pdl_launch_dependents()` (`head_topk`, `q8_mma`, `candidate_pairs`), extends Basalt's lossless `0.65x` parallel-block draft threshold to solo all-VRAM-resident DFlash 2, and adds opt-in `--exp dflash2_nvfp4=1`.
- **Auto VRAM-resident PLE n-gram table (`--ple-io vram` / `auto`):** when >=12.5 GiB free VRAM remains after loading experts, stages the 10.73 GiB `IQ4_NL` PLE table directly in VRAM with GPU gather for solo decode, batched decode, and prefill (falls back cleanly to `--ple-io direct` on smaller GPU carve-outs).
- **Carried forward from 0.4.1 / PR #1:** `--gpu-wait lazy` across every wait path (including `dmtp`), `--embedding-gpu` (Qwen3.8-27B; extended to Qwen4-35B-A3B on `main` in [PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5)), `<80 SM` 4,096-token startup prompt warm-up cap, all-resident RAM expert skip & slot reuse, Windows NTSTATUS exit-code handling, and experimental `--loop-adapter` / `--loop-passes`.

### Engine work on top of Basalt 0.7.1 (0.4.1)

In 0.4.1 Emerald rebases onto finalized Basalt `v0.7.1` / `main` (`d1e70565`), which natively brings:
- **Finalized 34.38 GB pack format:** FP8 (E4M3 + BF16 scale) hyper-connections (replacing the pre-0.7.0 `hc8` section),
  `dense_i8` int8-row prefill/decode projections, exact int8 LM head (`head_i8` with PDL top-k, replacing 0.4.0's 2-bit
  screened `Q8_0` head), calibrated NVFP4 experts, signed-least-squares `IQ4_NL` n-gram table, and pre-rounded NVFP4 DFlash 2.
- **Upstream 0.7.1 decode & batching improvements:** single-launch split attention and PDL tails in DFlash 2, solo early
  commit overlap, lazy per-slot DFlash 2 context rings, and 64-byte aligned TMA descriptors for MSVC.

On top of Basalt `v0.7.1`, Emerald 0.4.1 carries its N1X-specific stack cleanly:

- **`--gpu-wait lazy` across every wait path:** solo verify, batch verify, DFlash 2 solo & batch draft syncs, and Qwen3.8-27B
  dense decode & drafting (keeping host CPU at **0.38–0.56 cores** while generating on laptop AC power).
- **`--embedding-gpu` (Qwen3.8-27B):** optional VRAM placement of the 2.4 GiB token embedding table.
- **Fast startup on compact GPUs (`<80` SMs):** caps startup `warm_prompt_path` chunking to 4,096 tokens (via `cudaGetDevice`),
  keeping cold start at **15.7–18.3 s** (`warm_prompt_path`: 1.7 s).
- **All-resident RAM skip & slot reuse:** skips the redundant RAM expert copy and swap spares when all 10,240 experts fit in
  VRAM (`0.00 GiB` RAM copy; 3×193k + code `held_test` at **6.0 s / 217 tok/s** with **0 experts evicted**), and keeps
  returning conversations in their own slot when a checkpoint covers >=50% of held context.
- **Windows / build fixes:** Windows NTSTATUS / Ctrl+C child exit-code handling in `src/platform/process.cpp` (`child_wait` and
  `exec_replacing`), temporary-file close ordering in `tools/convert/dflash2_attach.py`, and missing generated
  `basalt_version.h` include in `community_row_test`.

### Earlier 0.3.0 engine work (archived reference)

Ten commits on Basalt's Qwen4 code and its server, measured together on the laptop. "Before" is Basalt `f16feaf7` with the two
options above, which was this repository's source until 0.3.0. Both columns: 2026-12-04, GPU share 28,672 MiB, Windows
34.7 GB, four conversations at once, one run each unless a range is given.

| Qwen4-35B-A3B | Before | With the ten commits |
|---|---|---|
| Essay, temperature 0.4 | 88 to 93 tok/s | 113 tok/s |
| Code, temperature 0 | 194 to 198 tok/s | 243 tok/s |
| Windows RAM free after load | 11.0 to 12.2 GB | 17.3 to 17.5 GB |
| GPU memory after load | 22,062 to 22,110 MiB | 21,574 MiB |
| Four code requests at once, all tokens together | 169 to 180 tok/s | 228 tok/s |
| Four different requests at once, all tokens together | 136 to 153 tok/s | 166 to 177 tok/s |
| Three 193,000-token conversations answering at once, plus a code request | 63 s; one conversation dropped for lack of RAM and read again | 9.3 s; none dropped |
| Read of a 193,000-token prompt | 50.2 to 51.8 s | 48.3 to 50.3 s |
| Text at temperature 0, seeded sampling, schema- and tool-constrained requests | reference | identical |

What they change:

- **Memory.** No copy of the experts in RAM when all of them are in GPU memory, and prompt reads keep their buffers in free
  GPU memory instead of borrowing room from the expert cache. This is what frees the 5 to 6 GB of Windows RAM and lets
  long conversations be kept instead of dropped.
- **Conversations and slots.** The server continues a conversation in its own slot when a checkpoint covers at least half
  of what the slot holds, instead of reading it again from the start in another slot.
- **Drafting.** The DFlash 2 drafter's projections are held as NVFP4, its passes are captured as CUDA graphs, and several
  conversations draft in one pass.
- **Output head.** A 2-bit copy of the head scores every token first, and the likeliest ones (at least the top 64, with a
  safety margin) are then computed exactly. Greedy output, and sampled output with top-k 20, 40 and 100, were identical to
  the unscreened head in the 9 cases above. Tokens outside the exactly computed set keep approximate scores, so sampling
  with no top-k limit may differ from the unscreened head (Qwen4-35B-A3B's own default is top-k 20).
- **Kernels.** The expert router and the experts' input quantization run as one kernel, as do the `k8v5` attention append
  and read (`--kv k8v5` is experimental and was not measured here). The last commit, grouped expert kernels for the
  2,048 by 512 shape, showed no gain beyond the spread between runs.
- **New flags, not measured here.** `--prefill-mmq` forces the 4-bit-weight, 8-bit-activation path for prompt reads; the
  converter takes `--experts-mxfp8`, `--no-mtp` and `--dense-q8-0` on its own for Qwen4 checkpoints.

Basalt's fix `9c51e137` came on top of the ten; the figures in the first table of this page are with it. Basalt has since
done some of the same things on its own main branch (the NVFP4 drafter, `k8v5` in batch windows); this source is based on
`f16feaf7` and does not have Basalt's versions.

## The November releases: Qwen3.8-27B, prebuilt

Emerald 0.1.0 and 0.2.0 were a port of an earlier Basalt to Windows on Arm, with changes of their own to its dense-model
engine. Basalt has since added Windows on Arm support and a new server for the dense model, and the source above follows
Basalt instead. The 0.2.0 engine's own batching, its periodic checkpoints and its relaxed-drafting option for the dense model
are therefore not in this source or in 0.5.68. **Everything from here to
[Other N1X projects](#other-n1x-projects-built-on-basalt) describes the 0.2.0 download** (tag
[`v0.2.0`](https://github.com/BenGoldfeder17/Emerald/tree/v0.2.0)), not the source above or the 0.5.68 download.

### Quick start with the prebuilt download

No compiler is needed. You need an RTX Spark laptop with the N1X chip running Windows 11 on Arm, a current NVIDIA driver
(621.24 was used), an ARM64 Python 3.10 or newer, and about 25 GB of free disk for the model.

1. Download `emerald-v0.2.0-windows-arm64.zip` from [Releases](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.2.0) and
   unzip it. The executables are not code-signed.
2. Add NVIDIA's cuBLAS library, which the engine loads at start. Download the `libcublas` archive from
   <https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-arm64/> (13.8.0.4 was used) and copy
   `cublas64_13.dll` and `cublasLt64_13.dll` from its `bin\arm64` folder into the unzipped folder's `bin`, beside `basalt.exe`.
3. In a command prompt in the unzipped folder, set up the server's Python environment and download the model pack (21 GB)
   from the Basalt author's Hugging Face repository:

   ```bat
   py -3 -m venv .venv
   .venv\Scripts\pip install -r requirements.txt huggingface_hub
   .venv\Scripts\hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models
   ```

4. Start it:

   ```bat
   bin\basalt.exe serve --config basalt_config.json
   ```

The model loads in about 12 seconds. The API is then at `http://127.0.0.1:8080/v1` and the web UI at `http://127.0.0.1:8080/`.
If Windows reports that `MSVCP140.dll` or `VCRUNTIME140.dll` is missing, install Microsoft's
[Visual C++ Redistributable for ARM64](https://aka.ms/vc14/vc_redist.arm64.exe).

The 0.2.0 download carries its own `basalt_config.json`, the configuration used on the test laptop. The one in this
repository is for the source above and 0.5.68: do not use it with the 0.2.0 download.

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-27B-QUASAR-NVFP4.basalt", "gpu": "0", "max-context": 32768, "kv": "int8" }],
  "engine": {
    "vram-reserve-mib": 1024,
    "conversation-cache-mib": 2048,
    "conversation-cache-disk-mib": 8192,
    "embedding-gpu": true,
    "gpu-wait": "lazy",
    "relaxed-drafting": 0.2
  },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

- **GPU memory:** the N1X divides its unified memory between Windows and the GPU. On the test machine (64 GB) the GPU memory
  in use while generating, with the Windows desktop and other running apps included, was about 25 GiB at this 32,768-token
  context and about 32 GiB at the model's full 262,144 (`"max-context": 262144`), both with `"kv": "int8"`.
- **Conversation cache:** the two `conversation-cache` entries keep earlier conversations in RAM and on disk, so returning
  to one does not read it again.

### Speed against LM Studio

The same RTX Spark N1X laptop, the same prompts, Qwen3.8-27B in both:

| | Emerald 0.2.0 | LM Studio |
|---|---|---|
| Essay, temperature 0.6 | 39.1 tok/s | 24.1 tok/s |
| Code, temperature 0 | 70.3 tok/s | 38.4 tok/s |
| First read of an 8,800-token prompt | 2.9 s | 11.3 s |
| Time to first token of a tool call | 0.4 s | 0.7 to 1.4 s |

This compares speed, not answer quality: the two run different 4-bit forms of the model. Emerald ran the NVFP4 pack with
Basalt's drafting and the config above; LM Studio ran the Q4_K_S GGUF on its llama.cpp CUDA runtime. Both had a 32,768-token
context and thinking off, and each figure is the mean of two runs.

### Options in 0.2.0

`--prompt-cache-every` and `--relaxed-drafting` were Basalt options for Flash-Next only at the time; 0.2.0 extended them to
the dense model. `gpu-wait`, `embedding-gpu` and `relaxed-drafting` are off unless set. The periodic checkpoints are on;
`--prompt-cache-every 0` turns them off.

| Option | What it does | Measured on the N1X with 0.2.0 |
|---|---|---|
| `--gpu-wait lazy` | The CPU thread that waits for the GPU sleeps through most of each wait and spins only at the end. Other modes: `auto` (default), `spin`, `yield`, `block`. | CPU use while generating falls from about 100% of one core to about 30%, at the same speed. `block` reaches 10% but is about 3.5% slower. |
| `--embedding-gpu` | Keeps the token embedding (2.4 GiB) in GPU memory instead of page-locked system RAM. The N1X's GPU memory is a pool of its own, so this frees RAM for Windows. | Windows available RAM 14.8 to 17.3 GB; same speed, identical greedy output. |
| `--prompt-cache-every N` | The dense model also checkpoints every N fresh prompt tokens (default 8192), so a prompt that shares only part of a turn with an earlier one resumes from the last checkpoint. | A new question about an 8,800-token document already read: 2.7 s to 0.3 s. |
| `--relaxed-drafting P` | For sampled requests, keeps a drafted token when the model gives it a probability of at least P. Greedy requests, added tokens and tool calls stay exact. | An essay with P 0.2 is about 15% faster at temperature 0.6 and 5% at 0.4. This is no longer exact sampling, and its effect on quality has not been measured. |

### Measured on the N1X with 0.2.0

One RTX Spark N1X laptop with 64 GB of unified memory, 32,768-token context, `"kv": "int8"`, thinking off, two runs each.
The first column is the engine with none of 0.2.0's additions switched on, which behaved like the Basalt of the time. The
second adds the periodic checkpoints and `relaxed-drafting 0.2` for the dense model. The third is LM Studio with the Q4_K_S
GGUF of the same model.

| | Basalt's behaviour | With checkpoints and relaxed drafting | LM Studio |
|---|---|---|---|
| Essay, temperature 0.6 | 34.2 tok/s | 39.1 tok/s | 24.1 tok/s |
| Code, temperature 0 | 68.8 tok/s | 70.3 tok/s | 38.4 tok/s |
| First read of an 8,800-token prompt | 2.65 s | 2.88 s | 11.3 s |
| New question about that prompt while it is cached | 2.66 s | 0.33 s | 0.5 to 0.9 s |
| Time to first token of a tool call | 0.39 s | 0.41 s | 0.7 to 1.4 s |

- `embedding-gpu` and `gpu-wait lazy` were added afterwards and did not change these speeds: with all four on, the essay ran
  at 38 to 41 tok/s.
- The GPU has no software power limit on this chip. It drew about 51 W while generating, at 94% utilization.
- Speeds fall by about 5% as the laptop warms up over back-to-back runs.
- At the full 262,144-token context a 212,000-token prompt was read cold in 171 s and answered correctly; generation speed
  was the same as at 32,768.

#### Multi-slot concurrency and memory (v0.2.0 vs v0.1.0)

v0.2.0 expands dense batching from 16 to 32 rows (`window_gemm`, `gdn_window`, `gqa_attn`, batched `attn_qk_prepare_segs`),
CUDA-graphs the DFlash 2 drafter, fuses drafter glue ops and top-k `row_logprobs`, adds direct GPU-to-GPU slot prefix sharing
and chunked prefill/decode interleaving, and cuts DRAM/VRAM overhead (shared batch logits, pooled GDN commit buffers with
dead-write removal, tighter BF16 prompt scratch, in-place NVFP4 drafter `fc`/`k`/`v`, INT8 drafter context ring, and lazy
checkpoint pooling with an async pinned bounce buffer). All 140 temperature-0 checks match v0.1.0 bit-for-bit.

| Workload (4-slot 131K ctx, `kv=int8`, `relaxed-drafting=0.2`, `gpu-wait=lazy`) | v0.1.0 | v0.2.0 | Change |
|---|---:|---:|---|
| 4× concurrent code (`--parallel 4`) | 124 tok/s (`37–42` each, peak 140) | **164–168 tok/s** (`48–71` each, peak **225**) | **+32% to +35%** |
| 4× concurrent prose (`temp 0.6`) | 92 tok/s (`24–26` each, peak 100) | **98–100 tok/s** (`25–30` each, peak **112**) | **+7% to +9%** |
| 4× agents sharing a 9k-token prefix (TTFT) | 3.0 – 10.0 s | **0.3 – 2.3 s** | **5–7× faster** |
| Active decode during a 23k cold prompt read | Froze 8 – 10.5 s | **Live (11–13 pieces/s, <0.6 s max pause)** | No stall |
| GPU VRAM under 4-slot workload | ~27.1 – 27.4 GiB | **~25.8 – 25.9 GiB** | **-1.25 to -1.56 GiB** |
| Free Windows RAM (27B loaded) | 9.7 GB | **14.0 GB** | **+4.3 GB** |
| Energy per token (4× concurrent code) | ~0.62 J/tok | **~0.31 J/tok** (~52 W / 166 tok/s) | **-50%** |

*Upgrading from v0.1.0:* `kConversationFormat` was bumped from 2 to 3 for the INT8 drafter ring layout, so old disk-cache
files are automatically dropped and rebuilt cleanly on first start.

#### Hardware roofline on the N1X (279 GB/s LPDDR5X, 48 SMs `sm_121a`, ~75 W)

| Stage / Kernel | Measured | % of Hardware Ceiling |
|---|---:|---:|
| `F8` LM head (`248320×5120`) | 271 – 280 GB/s | **97 – 100%** of LPDDR5X peak |
| `F8` GDN `qkv`/`z`, Attn `q`/`o` | 257 – 275 GB/s | **92 – 99%** |
| `FP4` MLP `gate+up` SwiGLU / `down` (`T=1..16`) | 240 – 264 GB/s | **86 – 95%** |
| End-to-end solo decode | ~74 ms/round (~17.2 GB bus traffic) | **~82 – 85%** of DRAM peak |
| Cold prefill (`1.9k – 8.8k` tok, ~54 GFLOP/tok) | 3,434 – 3,746 tok/s (~185 – 200 TFLOPS) | **~93 – 100%** of 75 W compute wall |

#### Long-context KV scaling and why Emerald stays on `--kv int8`

Live scaling on `Qwen3.8-27B` (131K context, `--kv fp16` vs `--kv int8`):

| Context | `--kv fp16` Prefill / Decode | `--kv int8` Prefill / Decode | Speedup | Peak VRAM (`fp16` → `int8`) |
|---|---:|---:|---|---:|
| 37.0k solo | 2,254 t/s / 22.4 t/s | **2,837 t/s / 29.8 t/s** | +25.9% pp / +33.0% dec | 26.3 → **22.6 GiB** |
| 74.9k solo | 1,540 t/s / 20.2 t/s | **2,253 t/s / 26.5 t/s** | +46.3% pp / +31.2% dec | 26.3 → **22.6 GiB** |
| 4× 32.2k (128.8k total) | 1,481 t/s / 8.11 t/s agg | **2,093 t/s / 11.60 t/s agg** | +41.3% pp / +43.0% dec | 27.0 → **23.3 GiB** |

Intrinsic KV accuracy across 4,096 decode-path tokens (2k docs + 2k C++/CUDA, full 248,320-vocab FP64 KL vs `--kv fp16`) and
a 10-depth 14.5k needle-in-a-haystack benchmark:

| KV Mode | Bytes/tok (16 attn layers) | Agg PPL | ΔPPL % | Mean KL | P99 KL | Top-1 Agree | 14.5k NIAH |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp16` (ref) | 64.0 KiB | 4.1621 | +0.000% | 0.00000 | 0.0000 | 100.00% | 10/10 |
| **`int8` (shipped)** | **33.0 KiB** | **4.1621** | **+0.001%** | **0.00028** | **0.0024** | **99.46%** | **10/10** |
| `k8v4_asym32` (u4+min/32 V) | 26.5 KiB | 4.1638 | +0.043% | 0.00183 (6.5×) | 0.0152 | 98.39% | 10/10 |
| `k8v4_sym64` (q4_0-style V) | 25.0 KiB | 4.1579 | -0.100% | 0.00367 (13.1×) | 0.0282 | 98.19% | 10/10 |
| `k4v4_asym32` (u4+min/32 K+V) | 20.0 KiB | 4.1784 | +0.393% | 0.00383 (13.7×) | 0.0383 | 98.05% | 10/10 |
| `k4v4_sym64` (q4_0-style K+V) | 17.0 KiB | 4.1760 | +0.335% | 0.00934 (33.4×) | 0.0978 | 96.56% | 10/10 |

`--kv int8` already cuts KV memory by 48.4% (fitting 262K solo in ~26.5 GiB out of 38.4 GiB VRAM) and lifts 75K–128K speed
by 31%–46% at `0.00028` KL. Dropping further to 4-bit V or K+V multiplies KL divergence 6.5×–33× for <1 GiB saved at 128K
and ~1%–5% projected decode speed (while losing native INT8 tensor-core `P·V` in prefill), so Emerald stays on `--kv int8`.

## Other N1X projects built on Basalt

Emerald is not the only one. Two others were offered to Basalt as pull requests before Basalt had Windows on Arm support of
its own:

- [SolettaSolaris/basalt](https://github.com/SolettaSolaris/basalt/tree/arm64-n1x)
  ([pull request 230](https://github.com/jesdga95/basalt/pull/230)): Windows on Arm64 with NEON CPU kernels, so it also runs
  Qwen3.8-Flash-Next.
- [yanmindi/basalt-arm-sm121](https://github.com/yanmindi/basalt-arm-sm121)
  ([pull request 450](https://github.com/jesdga95/basalt/pull/450)): Windows and Linux on Arm64 with NEON CPU kernels,
  Flash-Next and the 27B, measured on a 128 GB N1X.

For Flash-Next or Linux, use Basalt itself or one of them. Emerald has been run only with Qwen4-35B-A3B and Qwen3.8-27B on
Windows; what it adds is the two options and the Qwen4 engine work above, configurations measured on a 64 GB laptop and
the prebuilt downloads. It shares no code with either project.

## Credits

- **Basalt** is the work of [Jesús Gulfo](https://github.com/jesdga95) and the
  [Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors): <https://github.com/jesdga95/basalt>,
  [basalt.jgulfo.com](https://basalt.jgulfo.com). The architecture, the CUDA kernels, the drafting, the server, the Windows
  on Arm support and the model packs used here are all theirs. If Emerald is useful to you, consider
  [sponsoring Basalt](https://github.com/sponsors/jesdga95).
- Basalt in turn builds on [Strata](https://github.com/Niko1221/Strata), [Infernix](https://github.com/Wallawalla47/Infernix),
  [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) and ideas from [NInfer](https://github.com/Neroued/ninfer);
  their licences are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- The models are [Qwen](https://huggingface.co/Qwen)'s. Qwen4-35B-A3B runs from the Basalt author's
  [pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), with
  [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)'s DFlash 2 drafter. Qwen3.8-27B is in
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 form, with
  [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter. All are under the licences on their cards.
- Emerald itself (the two options and the Qwen4 engine work above, the measured configurations, the November port and the
  prebuilt downloads) is by [BenGoldfeder17](https://github.com/BenGoldfeder17).

## License

MIT, the same as Basalt. See [LICENSE](LICENSE), which carries Basalt's copyright notice unchanged.
