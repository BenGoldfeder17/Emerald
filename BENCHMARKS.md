# Benchmarks

Recent runs on RTX Spark N1X (`sm_121`, Windows on Arm) and other Blackwell hardware. Post new runs in the [Benchmarks](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) category of Discussions ([submit a run](https://github.com/BenGoldfeder17/Emerald/discussions/new?category=benchmarks)).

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
| 2026-12-06 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14, 36.5 GiB GPU | Qwen3.8-27B (0.4.1) | 34.1 essay, 88.9 code, 167 (4×), 3,239 prefill | [0.4.1](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.4.1) |
<!-- BENCHMARKS:END -->

## Measuring on the N1X

Plug into AC power with the Windows power mode set to **Best performance**, stop any other local model server so the pack fits in GPU memory without spilling to system RAM, and note the BIOS GPU carve-out (`nvidia-smi` total MiB or Windows Task Manager dedicated GPU memory).

**Built-in `basalt-bench.exe` fixtures** (16K prefill plus `conv`, `struct`, and `prose` decode):

```bat
bin\basalt-bench.exe --model models\Qwen4-35B-A3B-NVFP4.basalt -t conv,struct,prose -p 16384 --seed 1 -- --kv int8 --ram-reserve-mib 4096
```

**The community preset** (the same three decode fixtures plus a 16K and a 64K prefill on every machine, each measured cold; about two minutes):

```bat
bin\basalt-bench.exe --community --model models\Qwen4-35B-A3B-NVFP4.basalt --submitter YourName --power-label W
```

`W` is your system's power limit in watts (NVIDIA rates laptop N1X at 45–80 W, desktop N1X at 140 W; note your OEM power profile and driver version in the notes box). Because the N1X is an integrated GPU whose driver reports no power limit, the bench asks for `--power-label` before it starts. It prints a table and a `COMMUNITY ROW`; paste that row into a new Benchmarks discussion (fenced as `json`) — typed form fields take precedence over the JSON, so leave **Headline results** empty if you want the table populated directly from the JSON row (or fill both). On Windows N1X rows, `ram_gib` is the OS share left after the BIOS GPU carve-out (`vram_gib + ram_gib ≈ installed RAM`), and `h2d_gbps` is a pinned memory-to-memory copy inside LPDDR5X rather than a PCIe link rate. This needs 0.5.68 or newer: the 0.5.67 download stops at the end with `NVML could not read the GPU`.

**`basalt.exe serve` HTTP API** (solo and 4-slot concurrent throughput):

```bat
bin\basalt.exe serve --config basalt_config.json
```

When sharing HTTP endpoint numbers, note whether thinking was off, the context size (`max-context`), and the concurrency (`max-running`).
