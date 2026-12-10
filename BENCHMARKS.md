# Benchmarks

Recent runs on RTX Spark N1X (`sm_121`, Windows on Arm) and other Blackwell hardware. Post new runs in the [Benchmarks](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) category of Discussions ([submit a run](https://github.com/BenGoldfeder17/Emerald/discussions/new?category=benchmarks)).

<!-- BENCHMARKS:START -->
| Date | By | Hardware | Model | Speed (tok/s) | Run |
|---|---|---|---|---|---|
| 2026-12-09 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14, 37.4 GiB GPU | Qwen4-35B-A3B (0.5.67) | 146 conv, 304–306 struct, 110–111 prose, 7,110–7,346 prefill | [0.5.67](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.5.67) |
| 2026-12-08 | [@StefanoMarchesi](https://github.com/StefanoMarchesi) | RTX Spark N1X, 44 GiB GPU | Qwen4-35B-A3B (0.4.1) | 88–91 prose, 263–278 struct, 318 (4×), 5,338 prefill | [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) |
| 2026-12-08 | [@StefanoMarchesi](https://github.com/StefanoMarchesi) | RTX Spark N1X, 44 GiB GPU | Qwen4-35B-A3B (0.4.1, 2× loop) | 71 prose, 214 struct, 246 (4×), 3,875 prefill | [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) |
| 2026-12-06 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14, 37.4 GiB GPU | Qwen4-35B-A3B (0.4.1) | 87–92 essay, 190–204 code, 368 (4×), 6,321 prefill | [#3](https://github.com/BenGoldfeder17/Emerald/discussions/3) |
| 2026-12-06 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14, 37.4 GiB GPU | Qwen3.8-27B (0.4.1) | 34.1 essay, 88.9 code, 167 (4×), 3,239 prefill | [0.4.1](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.4.1) |
<!-- BENCHMARKS:END -->

## Measuring on the N1X

Plug into AC power with the Windows power mode set to **Best performance**, stop any other local model server so the pack fits in GPU memory without spilling to system RAM, and note the BIOS GPU carve-out (`nvidia-smi` total MiB or Windows Task Manager dedicated GPU memory).

**Built-in `basalt-bench.exe` fixtures** (16K prefill plus `conv`, `struct`, and `prose` decode):

```bat
bin\basalt-bench.exe --model models\Qwen4-35B-A3B-NVFP4.basalt -t conv,struct,prose -p 16384 --seed 1 -- --kv int8 --ram-reserve-mib 4096
```

**`basalt.exe serve` HTTP API** (solo and 4-slot concurrent throughput):

```bat
bin\basalt.exe serve --config basalt_config.json
```

When sharing HTTP endpoint numbers, note whether thinking was off, the context size (`max-context`), and the concurrency (`max-running`).
