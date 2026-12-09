# Emerald Benchmarks

Community and release benchmarks measured on **RTX Spark N1X** (`sm_121`, Windows on Arm) and other Blackwell hardware running [Emerald](README.md).

Share your own benchmark run, BIOS unified-memory split, custom pack, or adapter experiment in **[GitHub Discussions](https://github.com/BenGoldfeder17/Emerald/discussions)**:

- **[Submit a benchmark in Benchmarks](https://github.com/BenGoldfeder17/Emerald/discussions/new?category=benchmarks)** — pre-filled with the `[Benchmark]` template.
- **[Discussions overview & guide](https://github.com/BenGoldfeder17/Emerald/discussions/2)** — hardware notes, memory splits, and tuning discussions.

Threads posted in **Benchmarks** (or with `[Benchmark]` at the start of their title / labeled `benchmark`) are collected into this file and the **Recent benchmarks** table on the [main page](README.md#recent-benchmarks) via `tools/sync_benchmarks.py`, crediting the GitHub author who ran each benchmark.

## All recorded benchmarks

<!-- BENCHMARKS:START -->
| Date | By | Hardware & GPU share | Build | Model & pack | Headline results | Source |
|---|---|---|---|---|---|---|
| 2026-12-08 | [@StefanoMarchesi](https://github.com/StefanoMarchesi) | RTX Spark N1X (Win11 Arm, 44 GiB GPU, CUDA 13.5.1) | v0.4.1 (`e9bd45e`) + Looped Adapter | `Qwen4-35B-A3B` (34.38 GB NVFP4, `--kv int8`, `ckpt_best_alesha_v3`) | Base `basalt-bench`: `pp16384` **5,287–5,388**, `tg struct` **263–278**, `tg conv` **110–115**, `tg prose` **88–91 tok/s** (API 64K 4-slot code: **165.7** solo / **317.8 tok/s** 4×, AIME25 27/30); 2-pass loop: `tg struct` **214** / API **126.5** solo, **245.6 tok/s** 4× (AIME25 27/30) | [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) |
| 2026-12-06 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14 (RTX Spark N1X, 64 GB unified / 37,376 MiB GPU, Win11 Arm) | v0.4.1 (`e9bd45e`) | `Qwen4-35B-A3B` (34.38 GB Basalt 0.7.1 pack, rev `8d5b2768`, 262K ctx, `--kv int8`) | Essay **87–92 tok/s** (temp 0: 95–102), code **190–204 tok/s**, 4-mixed **191–194** / 4× code **368 tok/s**, 193.5K cold read **6,247–6,545 tok/s**, 3×193K+code **217 tok/s** | [Discussion #3](https://github.com/BenGoldfeder17/Emerald/discussions/3) · [v0.4.1](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.4.1) |
| 2026-12-06 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14 (RTX Spark N1X, 64 GB / 37,376 MiB GPU) | v0.4.1 (`e9bd45e`) | `Qwen3.8-27B` (21.1 GB QUASAR NVFP4, 131K ctx, `--kv int8`) | Essay **34.1 tok/s**, code **88.9 tok/s**, 4-mixed **74–77** / 4× code **167 tok/s**, 8.8K cold read **2.73 s** (20.0 GiB VRAM) | [v0.4.1](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.4.1) |
| 2026-12-05 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14 (RTX Spark N1X, 64 GB / 37,376 MiB GPU) | v0.4.0 (`483270a`) | `Qwen4-35B-A3B` (36.21 GB `hc8` + screened `Q8_0` head, 262K ctx, `--kv int8`) | Essay **98–103 tok/s**, code **209–213 tok/s**, 4-mixed **191–193** / 4× code **369–386 tok/s**, 70.4K cold read **7,117 tok/s** | [v0.4.0](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.4.0) |
| 2026-12-05 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14 (RTX Spark N1X, 64 GB / 28,672 & 37,376 MiB GPU) | v0.3.0 (`cc78ab9`) | `Qwen4-35B-A3B` (46.2 GB pack, 262K ctx, `--kv int8`) | Essay **111–113 tok/s**, code **229–243 tok/s**, 4-mixed **178–184** / 4× code **243 tok/s**, 3×193K+code **9.3 s** | [v0.3.0](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.3.0) |
| 2026-11-23 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14 (RTX Spark N1X, 64 GB / 38,400 MiB GPU) | v0.2.0 (`0a3d670`) | `Qwen3.8-27B` (21.1 GB QUASAR NVFP4, 32K–131K ctx, `--kv int8`) | Essay **39.1 tok/s**, code **70.3 tok/s**, 4× code **164–168 tok/s** (0.31 J/tok), 1.9K–8.8K prefill **3,434–3,746 tok/s** | [v0.2.0](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.2.0) |
<!-- BENCHMARKS:END -->

## How to measure and share a run

Before measuring on an RTX Spark N1X laptop:

1. Plug into **AC power** and set the Windows power mode to **Best performance** (several OEM utilities throttle N1X sustained clocks on balanced/battery profiles).
2. Stop other GPU workloads or local LLM servers so the model pack fits cleanly in your BIOS GPU carve-out without spilling experts to system RAM.
3. Note your **total unified memory** (64 GB or 128 GB) and **GPU share** (`nvidia-smi` total MiB or Windows Task Manager dedicated GPU memory), since N1X firmware splits vary by machine and BIOS setting.

### Option 1: Built-in `basalt-bench.exe` fixtures

`bin\basalt-bench.exe` ships in every prebuilt release archive and source build, running deterministic prefill (`-p 16384`) and conversation, structured/code, and prose generation fixtures:

```bat
bin\basalt-bench.exe --model models\Qwen4-35B-A3B-NVFP4.basalt -t conv,struct,prose -p 16384 --seed 1 -- --kv int8 --ram-reserve-mib 4096
```

You can paste the summary table into the **Benchmarks** form, or run `bin\basalt-bench.exe --community --submitter YOUR_GITHUB_HANDLE --model models\Qwen4-35B-A3B-NVFP4.basalt` and paste the printed JSON block directly into a benchmark discussion body (the sync script extracts `decode_tps`, `decode_struct_tps`, `decode_conv_tps`, `decode_prose_tps`, and `prefill_16k_tps` from that JSON automatically).

### Option 2: `basalt.exe serve` end-to-end API throughput

To measure single-request and multi-slot (`"max-running": 4`) serving throughput with `--gpu-wait lazy` and conversation caching:

```bat
bin\basalt.exe serve --config basalt_config.json
```

When reporting HTTP API numbers, note whether thinking was turned off (`enable_thinking: false`), the context size (`max-context`), concurrency (solo vs 4 concurrent requests), and whether figures come from the API response `timings` (which measure the answer phase after thinking) or `engine.log`.
