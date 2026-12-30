# Benchmarks

Recent runs on RTX Spark N1X (`sm_121`, Windows on Arm) and other Blackwell hardware. Post new runs in the [Benchmarks](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) category of Discussions ([submit a run](https://github.com/BenGoldfeder17/Emerald/discussions/new?category=benchmarks)). New runs are added to the table below by the maintainer, so it can take some days.

<!-- BENCHMARKS:START -->
| Date | By | Hardware | Model | Speed (tok/s) | Run |
|---|---|---|---|---|---|
| 2026-12-15 | [@Neg-Rey](https://github.com/Neg-Rey) | Asus ProArt P16, RTX Spark N1X, 128 GB (96 GB GPU carve-out), Windows… | Qwen4-35B-A3B NVFP4 (0.5.68, Basalt 0.7.2) | 152.6 conv, 314.4 struct, 121.0 prose, 7,964 prefill at 16K, 7,606 at 64K | [#9](https://github.com/BenGoldfeder17/Emerald/discussions/9) |
| 2026-12-11 | [@codex22](https://github.com/codex22) | MSI Prestige N16 Flip AI+ 128GB | Qwen4-35B-A3B (0.5.68) | 164.1 conv, 318.5 struct, 117.2 prose, 7,960 prefill at 16K, 7,660 at 64K | [#8](https://github.com/BenGoldfeder17/Emerald/discussions/8) |
| 2026-12-10 | [@Neg-Rey](https://github.com/Neg-Rey) | Asus ProArt P16 N1X - 96 GB carve-out for GPU | Qwen4-35B-A3B NVFP4 + MXFP8 (0.5.67) | NVFP4: 181 code / 147 prose / 134 3D render (+17% vs 0.4.1); MXFP8: 130 / 114 / 94 | [#7](https://github.com/BenGoldfeder17/Emerald/discussions/7) |
| 2026-12-10 | [@JHaerting](https://github.com/JHaerting) | ASUS ProArt P16, 64GB GPU | Qwen4-35B-A3B (0.5.67) | 143.1 conversation, 304.9 structured, 111.2 prose; 7,573 16K prefill; 7,277 64K prefill | [#6](https://github.com/BenGoldfeder17/Emerald/discussions/6) |
| 2026-12-09 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14, 36.5 GiB GPU | Qwen4-35B-A3B (0.5.67) | 146 conv, 304–306 struct, 110–111 prose, 7,110–7,346 prefill | [0.5.67](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.5.67) |
| 2026-12-08 | [@StefanoMarchesi](https://github.com/StefanoMarchesi) | RTX Spark N1X, 44 GiB GPU | Qwen4-35B-A3B (0.4.1) | 88–91 prose, 263–278 struct, 318 (4×), 5,338 prefill | [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) |
| 2026-12-08 | [@StefanoMarchesi](https://github.com/StefanoMarchesi) | RTX Spark N1X, 44 GiB GPU | Qwen4-35B-A3B (0.4.1, 2× loop) | 71 prose, 214 struct, 246 (4×), 3,875 prefill | [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) |
| 2026-12-06 | [@BenGoldfeder17](https://github.com/BenGoldfeder17) | HP OmniBook X 14, 37.4 GiB GPU | Qwen4-35B-A3B (0.4.1) | 87–92 essay, 190–204 code, 368 (4×), 6,321 prefill | [#3](https://github.com/BenGoldfeder17/Emerald/discussions/3) |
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

`W` is your system's power limit in watts (NVIDIA rates laptop N1X at 45–80 W, desktop N1X at 140 W; note your OEM power profile and driver version in the notes box). Because the N1X is an integrated GPU whose driver reports no power limit, the bench asks for `--power-label` before it starts.

It prints a table and a `COMMUNITY ROW`. Paste that row, fenced as `json`, into a new Benchmarks discussion, or into a reply of a discussion that exists: each reply with a row gets a line of its own in the table. A post gives one line for each model it holds a row of. If it holds several rows of one model, the newest counts, and its speeds come before typed ones.

What gets a line:

- **The place:** only discussions in the Benchmarks category count, or ones a maintainer gave the label `benchmark`.
- **The figures:** a row, or in a new discussion a filled model field with typed speeds or the table `basalt-bench` prints. Questions and forms without figures get none. A row with a model name the bench does not print, or with speeds no machine reaches, is left out.
- **The limits:** a discussion holds at most 20 lines from replies, and one person at most five of a discussion's lines, the newest. The table in the README shows at most two lines from one person's posts. A later copy of somebody else's row gives no line, and an opening post whose rows are all such copies gives none at all. To paste somebody's row for comparison, put `> ` in front of each of its lines.
- **Corrections:** edit your post and the table follows the next time the benchmark sync runs. A reply that a maintainer hides disappears on that run too.

On Windows N1X rows, `vram_gib` is the GPU's share, `ram_gib` is the memory left to Windows, and the two add up to about the installed memory. `emerald_version` is the Emerald release, `engine_version` the Basalt version it is built on. `h2d_gbps` is a pinned memory-to-memory copy inside LPDDR5X, not a PCIe link rate. Rows from 1.2.0 hold the sum in both memory fields and name no Emerald release: with 1.2.0, fill in the hardware and build fields of the form.

`struct` is a long JSON list with rows of one form. Since 1.3.0 Emerald proposes such rows by their pattern, so its `struct` figures are several times as high and do not compare with rows of older versions; `conv` and `prose` do.

With Cascade-3 the bench needs 1.3.0 or newer, with Qwen4 0.5.68 or newer. Mistral 5 Nano gets no row on a 64 GB laptop, because part of its experts stay on the SSD. Measure it without `--community` and paste the table it prints into the notes box of a new discussion, with your hardware. Give it a discussion of its own: in a post that also holds a `COMMUNITY ROW` the table gets no line, and neither does a table in a reply. You can leave the results field empty: the speeds are read from that table. Of several tables only one counts, the one for the model and the build in your form. So write above each table which model and which Emerald version it shows, for example `Qwen4-35B-A3B abliterated, 1.3.2`. If the tables differ and the lines above them do not tell which one is meant, the post gets no line from them.

```bat
bin\basalt-bench.exe --model models\Mistral-5-Nano-Preview-MXFP4.basalt -t conv,struct,prose -p 16384 --ram-reserve-mib 4096 --gpu-wait lazy
```

**`basalt.exe serve` HTTP API** (solo and 4-slot concurrent throughput):

```bat
bin\basalt.exe serve --config basalt_config.qwen4.json
```

This is the preset as it comes with the download, so everybody measures the same settings. Change none on Emerald's page in such a run: they would be saved into the preset. For another model take its preset, for example `basalt_config.muse.json`.

When sharing HTTP endpoint numbers, note whether thinking was off, the context size (`max-context`), and the concurrency (`max-running`).
