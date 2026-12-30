# Arm64 and the integrated Blackwell GPU

Basalt builds for Arm64 with an integrated Blackwell GPU of compute capability 12.1: on Linux, the GB10 of the DGX Spark and the
machines built on it; on Windows on Arm, the N1X of the RTX Spark laptops. A build is for one CPU architecture and one compute
capability. x86-64 with 12.0 is the default and is described in [platforms](platforms.md).

## Building

Each release carries a `linux-arm64` and a `windows-arm64` archive, both built for 12.1
([release archives](platforms.md#release-archives)); to build from source:

Linux needs CUDA 13, GCC 13+, CMake 3.24+ and Ninja, as on x86.

```sh
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -LE avx512 -j 8 --output-on-failure
```

`-DBASALT_MODELS="inkling2;qwen4exp"` builds only the models named, which is much quicker for a first build; `all` builds every model.

`CUDACXX` names the toolkit's own `nvcc`: the `nvcc` of a distribution's CUDA package can stop on an SVE declaration in
`math-vector.h` from the system's glibc. CMake picks Arm64 from the machine and defaults the architecture to 121 there, so
`-DCMAKE_CUDA_ARCHITECTURES=121` only says it. `-DCMAKE_CUDA_ARCHITECTURES=120` on an Arm64 host builds for a discrete card.
A binary holds the code of one capability and refuses a card of another at start.

The tests that need a GPU run on the machine as they do on x86. The AVX tests and benches of the x86 kernels are not built on Arm64.

### Windows on Arm

Needs CUDA 13.4 or newer (CUDA's support for Windows on Arm begins with 13.4, its `windows-arm64` packages with 13.4.1; 13.5 and
MSVC 19.52 are tested) and an MSVC toolchain with the Arm64 compilers. From an Arm64 developer prompt, or after
`vcvarsarm64.bat`, as in [building on Windows](platforms.md#building-on-windows):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -LE avx512 -j 8 --output-on-failure
```

The prompt is what chooses the architecture on Windows: an x64 prompt builds an x86-64 binary, which then refuses this GPU at
start. The NEON kernels are the same sources under MSVC as under GCC, and CMake finds the toolkit's `lib/arm64` import libraries
itself. Serve it with an Arm64 Python.

## What an Arm64 build changes

- **CPU kernels are NEON.** The dot products and activation quantizers of every format a pack uses are generated from llama.cpp's
  Arm code (`tools/port/extract_ggml_neon.py`), NVFP4, MXFP4, MXFP8 and Q2_0 rows are Basalt's own, and the vision encoder's CPU product folds its
  lanes in the AVX2 file's order. They need the Armv8.2 dot product: GCC and Clang are passed `-march=armv8.2-a+dotprod`, MSVC has
  no such switch, so its gate is the run-time probe (`cpu_has_arm_dotprod`) the dispatch already consults.
- **No fused multiply-add the source did not ask for.** The build sets `-ffp-contract=off`, so a scalar reference rounds as it does
  on x86; the kernels ask for the FMAs they want. MSVC contracts nothing on its own and needs no switch.
- **Memory ordering.** x86 keeps loads and stores in order; Arm64 does not. The platform layer (`compiler.hpp`) has `store_fence`,
  `load_fence`, `prefetch` and `cpu_relax` (`isb`); a host thread that polls a word the GPU or another thread wrote takes a load
  fence before it reads what the word covers, and one that publishes takes a store fence first.
- **Synchronous copies.** On an integrated GPU a `cudaMemcpy` from pageable memory can return before the bytes reach the device, so
  the engine's plain copies go through `core/device_copy.hpp`, which synchronizes the default stream after them. One that does not
  is `core::cells_copy`, which writes a conversation's cells back with `cudaMemcpy2D`: it synchronizes the default stream itself,
  since without that the next window read the cells its slot held before (`cells_copy_test`). Qwen4's 2-D copies wait for the whole
  card instead (`cards_idle`). Copies of weights and tables while a model starts have no such wait everywhere.

## Memory

The CPU and the GPU share one pool of memory. The GB10's driver reports the system's free memory (MemFree) as the GPU's free
memory, so the page cache counts as used: right after a large download or file read it can report a small fraction of what the
system has available. Its allocations take the page cache back on demand, so where NVML gives the card no size the planners read an
integrated GPU's free memory as the host's available RAM (`core/gpu_mem_info.hpp`), at most the pool's total: `MemAvailable` on
Linux, and on Windows `GlobalMemoryStatusEx`, which holds the file cache out of what it calls available and so gives the room the OS
counts rather than the room an allocation could win back by eviction. Where NVML also reports a carve-out size, see
below. At start Basalt logs one line per integrated card with the driver's own figure beside the host's:

```
basalt: gpu 0 is integrated: cudaMemGetInfo <free> MiB free of <total> MiB; host RAM <avail> MiB available of <total> MiB; --vram-reserve-mib <n>
```

The planner sizes the weights and caches from what is available and keeps the reserve clear of it. Anything the RAM tiers hold
comes out of the same pool, so `--vram-reserve-mib` and `--ram-reserve-mib` together are the room left for the rest of the system.
Under Windows a start chooses three settings itself when they are not given, and logs them (`integrated GPU on Windows: ...`):
`ram-reserve-mib` 4096, `gpu-wait` `lazy`, and `spec` 64 when it serves a model with 64-token copy windows (Qwen4-35B-A3B with its
DFlash 2 drafter, Muse Glimmer 1.5). A value you give is kept. On Linux the reserve has no integrated-GPU default: set it to what the OS and anything
else on the machine need (a few GiB).

Under Windows the GPU has memory of its own: a carve-out sized in the NVIDIA Control Panel, which Windows does not see; a larger
one holds more experts on the GPU and leaves Windows less RAM. `cudaMemGetInfo` adds a shared segment of Windows' RAM to the
carve-out, but the planners do not spend it (`kPlanPastCarveout`, off): the carve-out alone is the device's memory, and Windows'
RAM stays for the RAM guard, the expert copies and the parked conversations. The GPU has no DXGI non-local budget: host
registrations take what the driver grants, as on Linux.

Where an integrated GPU has one pool with the host's RAM instead, holds every routed expert in device memory and has no explicit
`--resident-budget-gib`, the planner does not copy the experts into host RAM as well: evicted or lent slots refill from the mapped
expert file. Without `--ple-io` the n-gram table is never locked in RAM: it goes to free GPU memory or stays on the SSD;
`--ple-io ram` locks it.

The GPU's kernels read page-locked RAM of Windows in place. Measured on the N1X with Mistral 5's expert kernel (10 to 160 experts of
3.2 MiB): 245 to 270 GB/s from the carve-out, 215 to 267 from `cudaHostAlloc`, 140 to 159 from host VMM (what the expert tier's RAM
places are). What the CPU writes there between two kernels of one queued window is what the second kernel reads
(`mistral5_ram_experts_parity`). [Mistral 5](models/mistral5.md) computes the experts outside the carve-out this way.

### The share on an N1X laptop

The installer compares the GPU's share with what each model needs. The figures were measured with 1.2.0 on a laptop with 64 GB and a
share of 36.5 GB, while another program held the rest of the GPU's memory. About 1.2 GB of the share were in use by Windows.

| Model | Starts from | Nothing missing from | Between the two |
| --- | --- | --- | --- |
| Qwen4-35B-A3B, both variants | 12 GB | 28 GB | A part of the experts runs from RAM or the SSD. A short answer was written at 48 tokens/s with 12 GB, 117 with 16 GB, 191 with 24 GB and 206 with 32 GB |
| Muse Glimmer 1.5 | 23.5 GB | 24.5 GB | The installer sets 131,072 tokens of context instead of 262,144 |
| Mistral 5 Nano | 16 GB | 32 GB, an estimate: its published speeds are from 36.5 GB, where about half of its experts are on the GPU | More experts come from the SSD: 5 tokens/s with 16 GB, 14 with 24 GB |
| Cascade-3 | 12 GB by the engine's own plan; started here with 16 GB and more | 24 GB | A part of the experts runs from RAM: 67 tokens/s with 16 GB, 76 with 20 GB, 81 with 24 GB |

These are single runs beside other work, not benchmarks. The engine's own plan of a start is `--gpu-plan`, which says 8.5 GB for
Cascade-3. For Mistral 5, 16 GB is the least that was tried.

From a share of 48 GB on, or with more than 40 GB of RAM beside it, the installer writes other settings than on a 64 GB laptop. They are
worked out from the sizes in the engine's plan and were not tried on such a laptop:

| Setting | 64 GB laptop | Larger |
| --- | --- | --- |
| `max-running` | 4 | 8 where eight conversations of 262,144 tokens fit beside the whole model: Muse and Cascade-3 from 48 GB and Qwen4 from 60 GB, each with 24 GB of RAM or more. It takes 0.7 to 1.6 GB of RAM. Mistral 5 stays at 4 |
| `conversation-cache-mib` | 2048 | 4096 from 40 GB of RAM, 8192 from 56 GB, and then `conversation-cache-disk-queue-mib` is 8192 as well |
| `resident-budget-gib` (experts in RAM) | 6 | 12 from 40 GB of RAM, 24 from 56 GB |
| `-Context 1m` for Qwen4 | `nvfp4` K/V, table on the SSD, a write queue of 12288 MiB | `int8` K/V, a queue of 16384 MiB, and the engine places the table, from 60 GB |

The context stays at 262,144 tokens unless you ask for 1M. Settings you changed yourself stay. `basalt_config.128gb.json` has the 1M settings
for Qwen4 as a file of its own.

### The page file

Windows counts the GPU's memory and page-locked RAM against RAM plus page file, and refuses new memory when that is used up,
although RAM still looks free. The installer's step 1 checks the page file against what the largest of the chosen models needs, and
warns when it is off, set to a size that is too small, or on a drive too full for it to grow (the installation goes on). What a
server charged after a start with 1.2.0 on the 64 GB laptop (36.5 GB GPU share), with its conversations not yet counted:

| Model | RAM plus page file |
| --- | --- |
| Muse Glimmer 1.5 | 22.2 GiB |
| Cascade-3 | 21.4 GiB |
| Qwen4-35B-A3B | 26.8 GiB |
| Mistral 5 Nano | 33.8 GiB |

The installer adds the conversation cache in RAM (`conversation-cache-mib`, 2048 on this laptop) and 8 GiB for Windows and other
programs, which is an allowance and not a measurement. The abliterated Qwen4 is counted as Qwen4. On other shares these figures were
not measured. A page file that Windows manages is the simplest answer.

Qwen4 takes up to 10.7 GiB more for its n-gram table [while nobody else uses that GPU memory](models/qwen4-35b-a3b.md#reads-the-n-gram-table-and-tail-checkpoints).
It leaves the 8 GiB for the other programs free and gives its part back when less is left, so the page file need not be larger for it.
Where a page file cannot grow, a program that asks for more than 8 GiB at once can be refused while the model is loaded:
`"ple-io": "direct"` in the model's entry keeps the table on the SSD.

With several GPUs the installer takes the one of compute capability 12.1, else the one named N1X, and writes its number into `gpu`.

## Benchmarks

NVML reads little of an integrated GPU: no power limit or real PCIe link, and on Linux no memory size (on Windows it reports the
carve-out alone). `basalt-bench` detects an integrated GPU from CUDA's `cudaDevAttrIntegrated` via `basalt-device`, falling back
to the missing NVML memory size when `basalt-device` is absent. `basalt-bench --hardware` shows such a card as `integrated`, and
an Arm CPU is named by its core types from `/proc/cpuinfo` (`10x Cortex-A725 + 10x Cortex-X925`); Windows names it from the
registry instead (`NVIDIA RTX Spark N1X, 20 cores`). Under Windows a `--community` row records the GPU's carve-out as its `vram_gib`
and the RAM left to Windows as `ram_gib`; the two add up to about the installed memory. On Linux, where the GPU has no memory of
its own, both hold the memory they share. (Emerald 1.2.0 wrote the sum in both fields under Windows.) The row takes its power
from `--power-label W`, which it requires on an integrated GPU (the SoC's limit is the system's, not the GPU's) and refuses
beside a discrete card. Give the
number alone. It must round to a positive whole number of watts.

## Quality

The GPU kernels are the discrete card's, compiled for 12.1, and give the same output as on that card. The NEON expert kernels sum in a different order from the AVX-512 ones, so CPU
experts are not bit-identical to an x86 build. EXL3's NEON path follows the scalar EXL3 row accumulation order.

## Limits

- Emerald's accuracy on Windows on Arm was measured on the RTX Spark N1X: [accuracy of each version](precision/emerald-releases.md).
- Windows on Arm: with the display off (Modern Standby) the driver moves the GPU's memory out to RAM and the page file, and a
  running engine stalls. While serving on an integrated GPU under Windows, Basalt holds a system and display wake request to
  prevent idle display sleep; closing the lid or sleeping the machine manually still interrupts serving. The request lasts as long
  as a model is loaded, so the screen can only turn off after [`idle-unload`](running.md#the-screen-and-an-idle-model-windows-on-arm).
- The GPU kernels are the ones of the discrete card, compiled for 12.1; nothing is tuned for the integrated GPU's memory.
- Output of the NEON kernels is not bit-identical to the x86 kernels: greedy tokens can differ from an x86 build of the same pack
  when experts run on the CPU.
