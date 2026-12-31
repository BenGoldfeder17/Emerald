<p align="center"><img src="assets/emerald.png" alt="Emerald" width="128"></p>

# Emerald: local AI for the RTX Spark N1X, built on Basalt

**[Website](https://bengoldfeder17.github.io/Emerald/)** · [Download 1.4.0](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.4.0) · [Install guide](https://bengoldfeder17.github.io/Emerald/install/) · [Choose a model](https://bengoldfeder17.github.io/Emerald/models/) · [Known issues](docs/known-issues.md)

Emerald is a local AI inference platform for RTX Spark laptops with the N1X chip, running Windows on Arm. It is built on the
architecture of [Basalt](https://github.com/jesdga95/basalt), Jesús Gulfo's inference engine for NVIDIA Blackwell GPUs, and
ships **five tested models across four engines** (`qwen4exp`, `museglimmer`, `mistral5`, `nemotronh`) on the laptop's GPU
through OpenAI- and Anthropic-compatible APIs, with a **single interactive installer** and optional bundled **DeskDive**
desktop controller (`bin\deskdive.exe`, Rust, `v0.4.1`).

Basalt now supports Windows on Arm and compute capability 12.1 itself. This source is Basalt's `main` as of 2026-12-24
([`a90835ed4`](https://github.com/jesdga95/basalt/commit/a90835ed4), 362 commits after its release `0.11.0`), with some later fixes of Basalt's and, on top of it: Emerald's N1X engine
options (`--gpu-wait`, `--embedding-gpu`, `--ple-file`, `--prompt-a16`, `--route-prior`, `--route-tail-skip`), engine work
for Qwen4-35B-A3B, Muse Glimmer 1.5, Mistral 5 Nano and Nemotron-Labs Cascade-3 measured on the laptop
([what Emerald adds](#what-emerald-adds-to-basalt)), presets measured on the laptop, a multi-model installer, and an optional
bundled DeskDive binary. The engine, its kernels, the server and the upstream model packs are Basalt's work; see
[Credits](#credits). Emerald is an independent project by [BenGoldfeder17](https://github.com/BenGoldfeder17): it is not part
of Basalt, and Basalt's author does not support it. The program and its commands keep Basalt's name (`basalt.exe`).

Basalt's own documentation is kept in [`docs/`](docs/) and applies here except where this page says otherwise.

**Emerald 1.4.0** is the current [prebuilt download](#quick-start-prebuilt-140), built with all four tested
engines (`-DBASALT_MODELS=qwen4exp;museglimmer;mistral5;nemotronh`) on **Basalt `main` of 24 December 2026** (`a90835ed4`,
after `0.11.0`), with single later commits of Basalt's. What is new ([details](#what-is-new-140)):

- **Other chats go on while Emerald reads a video or scanned pages.** In our comparison, the longest pause of another reply beside a
  clip of one minute with Muse was 0.8 seconds; with 1.3.2 it was 26 to 32. In exchange the video takes longer while others write. A new request still
  [waits for the video](docs/known-issues.md#video-holds-others), and gets a sign of life every ten seconds.
- **Muse reads long clips,** up to 10 minutes and [1 GiB](docs/known-issues.md#video), also in 4K. Until 1.3.2 it refused 4K from about 65 seconds on, and full HD from about
  4 minutes 20 seconds.
- **Scanned PDF pages that could not be read are drawn and shown to the model:** the JBIG2 format of many office scanners, pages stored in
  strips or layers, and pages that hold only drawn lines. We tested this with files made for the test, not with files from a scanner.
- **Long chats start sooner.** A coding agent that shortens old tool output in every request no longer waits for nearly the whole chat to be
  read again: in a chat of 30,000 tokens Muse reads about 10,000 a turn instead of 26,000, and the first word comes after about 4 seconds
  instead of 9. The agent has to leave its last message as it was. And Qwen4 finds a long document again in a new chat after a first question of up to about 8,000 tokens, not only 2,000,
  when document and question together have 32,768 tokens or more.
- **A chat can be saved as a file,** and the page says when a reply was cut off.
- **Tools:** Qwen4's tool calls with an empty value arrive whole. Before, also in 1.3.0, the next field could end up in that value, so that a file was not created or
  tag lines could be written into it. Muse no longer takes one tool's result for that of another, and Mistral 5 loses fewer calls in agent programs.
- **Cascade-3** no longer mixes up the details of a short question that is sent again while another reply is running.
- **Answers held to a format,** at a temperature above 0, come as often as the model's own odds say. Until 1.3.2 some values were favored; we saw
  it in requests with a fixed seed.
- **Counts and prices** go along when you add a second model, or keep only one of several.

**If you come from 1.3.0,** you also get what 1.3.2 and 1.3.1 brought. The most important points of 1.3.2 ([details](#what-is-new-132)):

- **Updates keep your settings.** Put the new version into a new folder or over the old one, and run its installer. What you changed in the
  settings stays, and what you never changed gets the new values. Into a new folder, the installer asks once and brings the models along
  as well. This works from 1.2.0 on.
- **Cascade-3 reads long documents faster.** The first word about a new document of 68,000 tokens comes after 14 seconds instead of 21,
  and about one of 248,000 after 79 instead of 141. The answers are the same.
- **Other chats go on while Muse reads a long text.** Beside one of 31,000 tokens the longest pause of two replies was 0.34 seconds instead
  of 0.77 to 0.94. In exchange a long text takes 12 to 18% longer while others write.
- **Office files saved as "Strict Open XML" are read.** Before, they arrived empty without a message.
- **More tool calls of Cascade-3 arrive.** When a reply closed a code block and then made several calls, only the first one was sent.
- **`basalt.exe doctor --report`** prints a short text about your laptop, without private data, that you can post. It helps us to
  find settings for laptops [other than ours](docs/known-issues.md#other-laptops).

The most important repairs of 1.3.1 ([details](#repairs-131)):

- **Chats no longer get stuck.** One message that was too long, half an emoji or thousands of brackets made every later message of a chat
  fail. A chat that is stuck already goes on after you reload the page.
- **More tool calls arrive whole.** When a model leaves out a tag, stray lines end up in a written file [in fewer cases](docs/known-issues.md#tool-tags-in-files).
  When Qwen4 writes the first tag of a call twice, a streamed reply no longer shows the call as text. A broken call no longer ends in an empty reply.
- **A refusal of memory costs less.** When Windows or the GPU refuses memory once, in more cases than before only one request fails or writing
  gets slower. When nothing at all is left, the engine [usually still ends](docs/known-issues.md#memory-limit), and all running replies with it.
- **Very long Muse chats are saved while [enough RAM is free](docs/known-issues.md#long-chat-save),** and an idle laptop no longer writes
  long chats to its SSD again and again.

**What can break when you come from 1.3.0:**

- **Remote access without an API key:** `/api/logs`, `/api/monitor`, `/status`, and the web Logs, Requests and settings pages are now locked to `localhost` / `127.0.0.1` (using this computer's network name or IP address counts as another device). Remote server controls (pausing, loading/unloading, sleeping/waking, clearing requests or saved chats, prices and totals) now return HTTP `403` unless you set an [API key](docs/known-issues.md#open-network) or set `"network-control": true` under `"server"`. Using the models stays open.
- **Scripts calling `/v1/cache/clear`:** now returns HTTP `202` (`"status": "queued"`) while a read or reply is running, instead of `504`. With several models loaded it now returns an error when it worked for none of them.
- **`seed: -1`:** now picks a random seed instead of a fixed one.
- **Transparent PNGs on Qwen4:** now composited on white paper (black writing on a transparent background becomes readable; white writing on a transparent background can no longer be read).

**Some replies change** with 1.4.0, 1.3.2 and 1.3.1: for example about scanned pages, Office files, long documents on Qwen4 and chats with tools, and
seeded answers in a format ([which ones](docs/known-issues.md#changed-replies)). Saved chats that hold such a place are [read again once](docs/known-issues.md#pictures-read-again).

What 1.3.0 brought, against 1.2.0 on Basalt `0.10.0` ([details](#known-issues-worked-off-130)):

- **27 of the 55 known issues of 1.2.0 are gone**, and most of the others got smaller.
- **Mistral 5 Nano answers sooner and writes faster:** the first word about new text of 600 to 1,000 tokens comes after about 3.9 seconds instead of 11.6, an essay
  at 69 tok/s instead of 44, and writing keeps 2 to 3 CPU cores busy instead of about 14.
- **Lists and tables come faster.** Where a reply follows a regular pattern, such as the rows of a long JSON list, Emerald proposes the
  next rows and the model checks many tokens in one pass: 1,011 tok/s on Qwen4 instead of 323, on a test made for this.
- **New text comes faster on all five models:** new code at 251 tok/s on Qwen4 (1.2.0: 221), 127 on Cascade-3 (88), which now has a small helper
  model, 93 on Muse (87) and 59 on Mistral 5 (40).
- **Settings can be changed on Emerald's web page**, by hand or by asking its assistant.
- **Qwen4 finds a document again** when a new chat asks about it (after a first question of up to about 2,000 tokens), and it leaves
  Windows more memory after a start.
- **Qwen3.8-27B is not part of Emerald any more.** Version 0.5.68 was the last one that ran it.
- **The installer checks before it downloads:** driver, GPU, whether a model fits your GPU's share of memory, page file, port and
  folder. "Emerald is installed." in green now means that every check passed.

What does not work yet, or not well, is in [Known issues](docs/known-issues.md), with what you can do until it is fixed.

## Recent benchmarks

Recent runs on RTX Spark N1X hardware (the 8 newest, at most two from one person's posts; all runs and measurement commands are in [`BENCHMARKS.md`](BENCHMARKS.md)). Post your own runs and hardware notes in [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions/categories/benchmarks) ([submit a benchmark](https://github.com/BenGoldfeder17/Emerald/discussions/new?category=benchmarks)).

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

## Speed on the N1X

Measured with Emerald 1.3.0 on 25 December 2026, apart from the figure marked (\*), on an HP OmniBook X 14 (RTX Spark N1X, 64 GB of unified memory, GPU share 37,376 MiB / Windows 26.2 GB), on AC
power, each model with the configuration the installer writes for it. The mean of two runs.
Temperature 0. Thinking was turned off in the request, on Muse set to `low`; Mistral 5 has no off switch and still thinks briefly.

| | Ready | GPU memory | Essay | New code | File rewrite (Python / C++) | New document of about 8,500 tokens, first word | Four code requests at once |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | 11.9 s | 23,446 MiB | 125 tok/s | 251 tok/s | 915 / 937 tok/s | 1.5 s | 618 tok/s |
| **Qwen4-35B-A3B abliterated** | 10.8 s | 23,478 MiB | 125 tok/s | 270 tok/s | 920 / 940 tok/s | 1.5 s | 619 tok/s |
| **Muse Glimmer 1.5 30B** | 8.5 s | 19,158 MiB | 40 tok/s | 93 tok/s | 526 / 530 tok/s | 2.6 s | 180 tok/s |
| **Mistral 5 Nano Preview** | 15.9 s | 35,186 MiB | 69 tok/s | 59 tok/s | 151 / 179 tok/s | 6.3 s | 171 tok/s |
| **Cascade-3 30B A3B** | 7.8 s | 21,142 MiB | 86 tok/s | 127 tok/s | 548 / 639 tok/s | 1.4 s (\*) | 220 tok/s |

- **(\*)** Measured on 27 December 2026 with the engine of 1.3.2 on the same document of about 8,500 tokens, the mean of four starts (1.43 s;
  1.3.0 took 1.9 s). [Longer documents](#what-is-new-132) gain more.
- **Ready:** from the start to the first request, from the second start on. The first start after the installation took 20 s with Qwen4.
- **GPU memory** is what the model needs after the start. The two Qwen4 also keep their lookup table in GPU memory that is free,
  so `nvidia-smi` shows up to 10.7 GiB more. Mistral 5 uses up to 35,700 MiB while it writes; a minute after the last request it is
  back at 32,579.
- **File rewrite:** a file of about 200 lines returned with three one-line edits. All but Cascade-3 returned exactly that file.
  **Cascade-3 did not:** in the Python file it also changed a line nobody asked about, and in the C++ file it left out two of the three
  edits and changed a comment. It does the same without prompt lookup, and NVIDIA's original model goes wrong at the same places.
  That was with thinking off. With thinking on it made all requested edits in four test tasks, but in two of them it still changed a
  comment or a help text: check what it edits.

Against 1.2.0, on the same laptop, the mean of two runs each where nothing else is said, the runs of 1.2.0 between those of 1.3.0. Where a day is
named, the figure of 1.2.0 is from that day:

| | 1.2.0 | 1.3.0 |
|---|---:|---:|
| Qwen4, essay / new code | 104 / 221 tok/s | 125 / 251 tok/s |
| Qwen4, file rewrite (Python / C++) | 793 / 848 tok/s | 915 / 937 tok/s |
| Qwen4 abliterated, essay / new code | 113 / 248 tok/s | 125 / 270 tok/s |
| Qwen4 abliterated, file rewrite (Python / C++) | 806 / 855 tok/s | 920 / 940 tok/s |
| Muse, essay / new code | 34 / 87 tok/s | 40 / 93 tok/s |
| Muse, file rewrite (Python / C++) | 423 / 433 tok/s | 526 / 530 tok/s |
| Mistral 5, essay / new code | 44 / 40 tok/s | 69 / 59 tok/s |
| Mistral 5, file rewrite (Python / C++) | 100 / 121 tok/s | 151 / 179 tok/s |
| Cascade-3, essay / new code | 79 / 88 tok/s | 86 / 127 tok/s |
| Cascade-3, file rewrite (Python / C++) | 580 / 654 tok/s | 548 / 639 tok/s |
| Mistral 5, first word about new text of about 650 tokens | 11.6 s | 3.9 s |
| Mistral 5, first word about a new document of about 8,500 tokens | 14.0 s | 6.3 s |
| Mistral 5, first word about a new picture of 1,024 x 640 | 15.8 to 16.3 s (22 December) | 3.5 s |
| Mistral 5, second question about a document of about 8,400 tokens, in a new chat | 3.5 s | 0.8 s |
| Mistral 5, CPU cores while it writes | about 14 | 2 to 3 |
| Qwen4, second question about a document of about 8,400 tokens, in a new chat | 1.2 s | 0.3 s |
| Qwen4, first word about a new document of 8,843 tokens | 1.6 s | 1.5 s |
| Qwen4, first word about a new document of about 71,000 tokens | 10.5 s | 10.3 s |
| Qwen4, first word of a prompt of 70,415 tokens made of copies of one text (slower) | 9.6 s | 10.0 s |
| Qwen4, from the start to ready | 15 to 23 s | 11 to 13 s |
| Qwen4, free RAM of Windows after the start | 13.1 GiB | 15.4 GiB |
| Muse, first word about a new document of 190,372 tokens (one run each) | 146.6 s (23 December) | 102.2 s |

The two runs of 1.2.0 lay apart on Qwen4: the essay came at 95 and at 114 tok/s, new code at 208 and at 235. Those of 1.3.0 were within 4%.

Slower than with 1.2.0 are, on Qwen4, the first read of a prompt of 70,415 tokens made of copies of one text (10.0 s instead of 9.6; new documents of that
length took about the same time with both versions), and on Cascade-3 returned files (Python 5%, C++ 2%), mostly because of its helper
model, which also takes about 0.7 GiB more GPU memory. Mistral 5 holds about 2.5 GiB more GPU memory than with 1.2.0.

Regular text, tok/s: the test `struct` of `basalt-bench`, a long JSON list with rows of one form, at temperature 0 and alone on the machine:

| | Qwen4 | Qwen4 abliterated | Muse | Mistral 5 | Cascade-3 |
|---|---:|---:|---:|---:|---:|
| 1.2.0 | 323 | 308 | 181 | 93 | 116 (*) |
| 1.3.0 | 1,011 | 1,001 | 523 | 222 | 640 |

(*) 1.2.0's engine under the `basalt-bench` of 1.3.0, because the one of 1.2.0 cannot run this model.

This is the best case. A table returned with one column changed, or a document in regular sections, gained 3 to 4% on Qwen4 during development, and
essays gain nothing from it.

Long conversations on Qwen4 (one run). The long texts here, and those of the other models below, are copies of one document of about 8,700 tokens. A new
document of about 71,000 tokens took Qwen4 10.3 s; longer new texts were not measured:

| | |
|---|---|
| A new prompt of 70,415 tokens, then a follow-up | 10.0 s, then 0.11 s |
| A new prompt of 193,475 tokens | 29.2 s |
| Three conversations of 193,000 tokens answering at once, and a code request | 5.5 s |
| 949,417 tokens with `basalt_config.long-context.json` (1M context, `nvfp4` K/V) | 193.8 s |
| A second conversation of 949,417 tokens beside it, then a question to each and a code request, all at once | 208.5 s, then 4.3 and 4.3 s to the first word |

The other models, one run each: Cascade-3 read 247,879 tokens in 79 s (measured with the engine of 1.3.2; 1.3.0 took 143), Mistral 5 234,642 in 96 s, and Muse, with `basalt_config.muse.long-context.json`,
840,905 in 21 minutes. Cascade-3 and Muse then named the code hidden in the text. Mistral 5 refused to repeat it, because the text calls it a vault code,
and answered the next question about its text right.

Runs of earlier versions on other laptops are in [`BENCHMARKS.md`](BENCHMARKS.md). In the community preset, unseeded runs of 0.5.67 and 0.5.68
on N1X laptops span roughly 136 to 164 `conv`, 304 to 319 `struct` and 111 to 127 `prose` tok/s, so a single unseeded `conv` or `prose`
figure moves by about 10%. `struct` does not compare across 1.3.0: it now measures mostly the regular rows above.

Accuracy was measured on this laptop too, with 1.3.0: how far each model's word probabilities lie from those of the original, unrounded model
(mean KLD, lower is better) is 0.026 on program code, 0.058 on Wikipedia text and on chats for Qwen4, and 0.051 on chats for Muse. Mistral 5
was published with 4-bit experts and has no unrounded original: against the model as released it is 0.005 on chats. Each has its own
reference, so the figures do not rank the models. [How it was measured](docs/precision/emerald-releases.md).

## Status

| | |
|---|---|
| Works | Five tested models on four engines (`-DBASALT_MODELS=qwen4exp;museglimmer;mistral5;nemotronh`): **Qwen4-35B-A3B** and **Qwen4-35B-A3B abliterated (`SC117`)** (34.4 GB each), **Muse Glimmer 1.5 30B** (19.3 GB), **Mistral 5 Nano Preview** (59.2 GB) and **Nemotron-Labs Cascade-3 30B A3B** (20.4 GB, converted from 63.2 GB of BF16), one or several behind `basalt serve` with the OpenAI and Anthropic APIs, tool calls, JSON schemas, the conversation cache, image input on all but Cascade-3, video input on the two Qwen4 and Muse, and optional **DeskDive `v0.4.1`** desktop control with the two Qwen4, Muse and Mistral 5. |
| Changed in 1.4.0 | **Videos and pictures:** running replies go on while they are read, Stop works meanwhile, and Muse reads clips of up to 10 minutes and 1 GiB, also in 4K. **PDF:** scanned pages that could not be read are drawn (new Python package `pypdfium2` 5.16.1). **Long chats:** an agent that shortens old tool output no longer has nearly the whole chat read again, and Qwen4 finds long documents again after a longer first question. **Answers:** a format and `thinking_temperature` no longer distort what is drawn. **Tools:** Qwen4's calls with an empty value arrive whole, each result goes to its own call, also on Muse, and Mistral 5 is asked when it writes a call as text. **Cascade-3** no longer mixes up a short question that is sent again while another reply is running. **Waiting:** a reply at its thinking limit waits less for other prompts, a dead link is waited for once, and Emerald says when the GPU's clock is probably stuck. **Web page:** saving a chat, a line under a reply that was cut off. **Counts and prices** go along between one model and several. [Details](#what-is-new-140). |
| Changed in 1.3.2 | **Updates:** the settings you changed stay, in a new folder as well as over the old one, from 1.2.0 on; the download holds no `basalt_config.json` any more, and Qwen4's preset is `basalt_config.qwen4.json`. **Cascade-3:** long documents are read faster, and all tool calls behind a closed code block arrive. **Muse:** other replies go on more evenly while a long text is read, a repeated reply is written as fast as the first, videos are ready sooner and take less memory, and repeated 1M-context questions at temperature 0 stay deterministic. **Mistral 5:** 286 MiB of GPU memory that was lost to rounding now holds experts. **Files:** Word, Excel and PowerPoint files saved as "Strict Open XML" are read. **Installer:** free space on the drive behind a linked `models` folder, no sleep during a download. **New command:** `basalt.exe doctor --report`. [Details](#what-is-new-132). |
| Changed in 1.3.1 | Repairs, no new functions apart from one setting (all included in 1.3.2 and 1.4.0). **Chats:** a message the server cannot read or that is too long no longer blocks the chat. **Tools:** calls have the same arguments streamed and in one piece, a call whose first tag was written twice is read, broken calls no longer end in an empty reply, up to six required fields in any order. **Thinking:** Muse no longer ends without an answer after a second round of thinking, and one request's `thinking_temperature` no longer reaches the others on Qwen4. **Memory:** a full Windows or GPU ends the engine in fewer cases, Mistral 5's replies go on beside a program that takes GPU memory, and Muse saves very long chats too while [enough RAM is free](docs/known-issues.md#long-chat-save). **Access:** without an API key other devices no longer read the log, the last requests or the settings, and no longer control the server unless the new setting `"network-control"` allows it. **Files:** dates in Excel, turned, very large and very long scans, transparent pictures. **Installer:** updates into a new folder, uninstalling, sign-in pages of a network, company proxies. [Details](#repairs-131). |
| Changed in 1.3.0 | **Known issues:** 27 of the 55 entries of 1.2.0 are gone. **Mistral 5:** new text, pictures and long system prompts are read much faster, the GPU computes every expert, and other replies go on while a prompt is read. **Qwen4:** a new chat goes on from a point near the end of a document it has read, the lookup table uses GPU memory that is free, replies no longer stand still for more than a second while a prompt is read, and the two variants share one table copy. **Basalt:** its state of 24 December 2026, with faster regular text, saved memory where chats share a start, readers for more of a PDF, Word or Excel file, and a configuration editor. **New text** is faster on all five models. **Muse:** "thinking off" is off, server and command line give the same text, long documents are read faster. **All models:** a limit on thinking falls on the same token each time, the schema of a JSON format is shown to the model, a system message in the middle of a chat keeps its role. **Memory:** RAM for restart points and pictures is taken when it is needed. **Installer:** checks before the download, proxies, certificates, video, port, idle time. [Details](#known-issues-worked-off-130). |
| Tested on ARM64, 1.4.0 | On a 64 GB HP OmniBook X 14 (end of December 2026). **The archive:** installed with all five models, once from an empty folder with every download (Muse), and updated from 1.3.2, 1.3.1, 1.3.0 and 1.2.0 with three models. The settings changed by hand, the models and the saved chats came along, also on the way back. **Text** at temperature 0 and with fixed seeds, 13 requests on each of the five models: all 65 replies are those of 1.3.2. **Tools:** 58 requests on each model, with thinking and without: about 565 of 580 right (Muse is told the day's date, so its count moves by one or two from day to day), every call valid, all replies word for word those of 1.3.2 on the same day. **[Accuracy](docs/precision/emerald-releases.md):** unchanged, byte for byte. **Speed** against 1.3.2, measured in turns with one request at a time: writing, rewriting and the first word about a new text of 8,500 tokens differ by a few percent at most on all five models ([figures](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.4.0)). Server tests: 4,148 passed, 0 failed; tests of the tools: 1,080 passed, 0 failed; C++ tests: 490 passed, 0 failed; installer: 1,458 checks. Skipped were 65, 8 and 22 tests: they need another system, a second graphics card, more rights in Windows, or files that are not part of Emerald. During development: Muse named every word shown in clips of 70 seconds in 4K, 5 minutes in full HD and 10 minutes in 4K, in the right order; adapters (LoRA and control vectors) were run for the first time, small random ones made for the test, on Qwen4, Muse and Mistral 5: the model's own name gives the same text as without them, and four requests at once under different names each give the text they give alone. The notice about the GPU's clock was tested with made-up times only. |
| Tested on ARM64, 1.3.2 | On a 64 GB HP OmniBook X 14 (28 December 2026): installed from the archive with all five models, and updated from 1.3.1, 1.3.0 and 1.2.0 with three models. The settings changed by hand, the models and the saved chats came along. Text at temperature 0 and with fixed seeds, 13 requests on each of the five models: all 65 replies are those of 1.3.0. 58 requests with tools on each model, with thinking and without: 565 of 580 right, every call valid. [Accuracy](docs/precision/emerald-releases.md): unchanged, byte for byte. With one request at a time, writing and rewriting files is as fast as before on all five models. Cascade-3 gave the first word about a new document of 8,500 tokens after 1.4 seconds instead of 1.9, and four new texts of 18,000 tokens sent at once were answered after 18 seconds instead of 22. Server tests: 3,795 passed, 0 failed; tests of the tools: 1,057 passed, 0 failed; C++ tests: 484 passed, 0 failed; installer: 1,409 checks. Skipped were 65, 8 and 22 tests: they need another system, a second graphics card, more rights in Windows, or files that are not part of Emerald. The settings of 1.2.0, 1.3.0 and 1.3.1, written by their own installers, came along in four ways of updating each; small files stood in for the models there. Tested with stand-ins only: a second drive, a drive formatted as FAT32, and running on battery. |
| Tested on ARM64, 1.3.1 | On a 64 GB HP OmniBook X 14 (26 December 2026): One first installation from an empty folder with every download, Muse and Cascade-3 with its 63 GB and their conversion included: 27 minutes on a fast line. Each of the five models was installed from the archive and started with the configuration the installer writes; each wrote an essay and code, read a long document, called a tool, answered four requests at once, and returned two files with edits. Three models ran behind one server. Updates from 1.3.0 and from 1.2.0 with Qwen4, Muse and Cascade-3: into a new folder, back to the old version, and over the old folder; chats that either version had saved went on. Text against 1.3.0, at temperature 0 and with fixed seeds, 13 requests on each of the five models: the same, also with the CPU kept busy. 58 requests with tools: 55 to 58 right on each model, and every call valid. [Accuracy](docs/precision/emerald-releases.md): the same as 1.3.0. Speed, measured in turns with 1.3.0, is the same: 60 writing speeds on the five models lie on average within 0.1% of it, 58 of them within 3%. Server tests: 3,731 passed, 0 failed; tests of the tools: 1,026 passed, 0 failed; C++ tests: 232 passed and 1 skipped on the CPU, 239 passed and 15 skipped on the GPU (for the reasons below); installer: 893 checks. Not run again: video and contexts of 1M tokens but one chat of 656,000 tokens on Muse. |
| Tested on ARM64, 1.3.0 | On a 64 GB HP OmniBook X 14 (25 December 2026): Each of the five models was installed with the installer of the archive and started with the configuration it writes. Each wrote an essay and code, read a long document, called a tool, answered four requests at once, and returned two files with edits. Three models ran behind one server. The installer downloaded Cascade-3's helper model from its author's page and added it. The update from 1.2.0 was done with Qwen4, Muse and Cascade-3, into a new folder and over the old one, and chats that 1.2.0 had saved went on. Text at temperature 0 against 1.2.0, on Qwen4, its abliterated variant and Cascade-3: the same in 9 of 13 requests; the others are held to a JSON schema, which the models now read. With the CPU kept busy, requests at once gave the text each gives alone on all five models. Server tests: 3,349 passed, 0 failed; tests of the tools: 930 passed, 0 failed; C++ tests: 229 passed and 1 skipped on the CPU, 239 passed and 15 skipped on the GPU (ten of these need a second graphics card, three a model file that was not given to them, two a property that this laptop's driver does not report); installer: 664 checks. Video input on Qwen4 and Muse with FFmpeg 9.1: clips of 12 and 60 seconds, 8 questions: Qwen4 8 right, Muse 7 (it put the end of a four-second scene five seconds too late). |
| Changed in 1.2.0 | **One installer** for all models, **four engines** on Basalt `0.10.0` and several models behind one server, `--ple-file auto` for Qwen4's table on the SSD, prompt lookup on Cascade-3, 1M context for Qwen4 and Muse with fast copying, `basalt config check` reads the model files. [Details](#multi-model-installer-deskdive-and-new-engines-120). |
| Changed in 1.1.0 (not published on its own) | **One-step installer.** **64-row lookup windows** (`"spec": 64`, on in the Qwen4 and Muse presets since 1.2.0): a file returned with a few edits decodes at 823–874 tok/s against 346–355 at the default, with the same text. **`--ple-io auto`** places the n-gram table by what the conversations can take. **Fixes:** two engine exits in 1.0.0 with `"spec"` above 8 on a server for several requests, a repeated answer under `--drift-guard`, and long idle conversations pushing experts into RAM that is not there. [Measurements](#64-row-windows-table-placement-and-fixes-110). |
| Changed in 1.0.0 | Rebased on Basalt `v0.8.0` (`bb70ebec`, 2026-12-15) plus post-`v0.8.0` Windows and Blackwell updates: `basalt doctor`, `basalt config check`, `--kv-pool`, `--gpu-plan`, static CUDA runtime with lazy cuBLAS loading, `pyproject.toml`/`uv.lock`, compact integrated-GPU NVFP4 bulk MoE tiles (`#2324`), exact int8 LM head screening (`#2417`), fused `hc_fp8_mix` Q8_1 up kernel (`#2225`), exact `:turn` slot continuation, Windows iGPU `StayAwake` (`#2320`), Windows working-set conversation-switch fix (`#2906`), zero-spill Blackwell prefill kernels, sparse MoE L2 fix (`+2.5%` Qwen4 16K prefill), unified-memory elastic-KV RAM skip (`-4.9 s` cold start, `-5.52 GiB` locked RAM on `4×262K int8`), `--embedding-gpu` for Qwen4-35B-A3B ([PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5)), and opt-in `--route-coprune` and `--drift-guard`. |
| Rebuilt 2026-12-17 | The 1.0.0 download was replaced with a build that adds wide lookup windows for rewrites (`"spec": 32`, [measurements](#wide-lookup-windows-for-rewrites-100-build-of-2026-12-17)). |
| Changed in 0.5.68 | `basalt-bench --community` writes its row on the N1X under Windows and `basalt-device` ships in `bin\`. |
| Changed in 0.5.67 | Rebased on Basalt `v0.7.2` (`fcc315e7`, via [PR #4](https://github.com/BenGoldfeder17/Emerald/pull/4) by [@StefanoMarchesi](https://github.com/StefanoMarchesi)), plus Emerald's 48-SM N1X kernel stack. |
| Not tested | DeskDive controlling the desktop with any model (its own self-check and its connection to Emerald were tested, not a screenshot, click or keystroke), Cascade-3 beyond 247,879 tokens of context, Mistral 5 beyond 234,642, laptops with 32, 96 or 128 GB (`basalt_config.128gb.json` was loaded on a 64 GB one), adapters that somebody trained (small random LoRAs and control vectors made for a test work with Qwen4, Muse and Mistral 5), pictures with an adapter, PDF files from a real scanner, more than one GPU, a real company network, and Basalt's other architectures. |

The release figures above were measured on one laptop; community runs on other N1X configurations live in [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions) and [`BENCHMARKS.md`](BENCHMARKS.md). Please report problems with Emerald in this repository, not to Basalt.

## Quick start (prebuilt 1.4.0)

No compiler or Rust toolchain is needed. You need an RTX Spark laptop with the N1X chip running Windows 11 on Arm, a current
NVIDIA driver (616.41 or newer, Emerald does not start with an older one; tested with 621.24), an internet connection, and free disk
space for whichever models you select below. The installer sets up Python.

Windows counts the GPU's memory against RAM plus page file, so leave the size of the page file to Windows and keep free space on its
drive. On our laptop a loaded model took 21 to 34 GB of the two together with 1.2.0: Cascade-3 21, Muse 22, Qwen4 27, Mistral 5 34.
With 1.3.0 Mistral 5 takes about 3 GiB more where there is room, Cascade-3 about 0.7 for its helper model, and Qwen4 up to 10.7 for its table while nobody else uses
that GPU memory.

### Tested models and DeskDive compatibility

Choose any combination of the five tested models during installation. Only vision-capable models can see the desktop in
**DeskDive** (the optional native Rust desktop controller bundled in `bin\deskdive.exe`):

| # | Model (CLI id) | Engine | Disk size | GPU share it starts from | DeskDive? | Source & notes |
|---|---|---|---:|---:|:---:|---|
| 1 | **Qwen4-35B-A3B** (`qwen4`, default) | `qwen4exp` | 45.9 GB | 12 GB, best from 28 | **Yes** | [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (`e986e975`). A 34.4 GB download, plus 11.5 GB the engine writes beside it at the first start (a copy of the model's n-gram table, for faster reading of new text). The all-rounder: image input, 262K context or 1M. |
| 2 | **Qwen4-35B-A3B abliterated** (`qwen4-abliterated`) | `qwen4exp` | 45.9 GB, or 34.4 GB more beside #1 | 12 GB, best from 28 | **Yes** | [`SC117/Qwen4-35B-A3B-abliterated-Basalt`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Basalt) (`d0584559`). Reduced refusals, otherwise as #1; the two share the copy of the table. Only 4.2 GB to download when #1 is installed at revision `e986e975`, the one 1.0.0 and 1.1.0 downloaded too; with the older pack of 0.4.1 to 0.5.68 (SHA-256 `82d6bdee...`) it is the whole 34.4 GB. |
| 3 | **Muse Glimmer 1.5 30B** (`muse`) | `museglimmer` | 19.3 GB | 23.5 GB, best from 24.5 | **Yes**, slower | [`jesdga/Muse-Glimmer-1.5-Basalt`](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) (`cc9927ff`). Dense 30B, all in GPU memory; image input (off unless asked for), 262K context or 1M. |
| 4 | **Mistral 5 Nano Preview** (`mistral5`) | `mistral5` | 59.2 GB | 16 GB, best from 32 | **Yes**, slower | [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) (`3a568342`). 95B in all; on a 64 GB laptop a large part of its experts is read from RAM and the SSD. Image input (off unless asked for): 3 to 6 s to read each picture or screenshot. |
| 5 | **Nemotron-Labs Cascade-3 30B A3B** (`cascade3`) | `nemotronh` | 20.4 GB (85 GB while it is made) | 12 GB by the engine's own plan; started here with 16 GB and more; best from 24 | **No (text-only)** | [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (`69f8b672`, [OpenMDW-1.1](https://openmdw.ai/license/1-1/)). Mamba-2 + MoE, all in GPU memory. The installer downloads 63.2 GB of BF16, converts it here (about 8 minutes) and deletes the download. Then it adds a [helper model](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) by leventct (`1f5c1ff5`, 1.06 GB, OpenMDW-1.1), which makes most new text faster; `-NoHelper` leaves it out. 262K context; the model card says 1M, which was not tested here. |

The menu names a model that does not fit your GPU's share of memory, and the installer asks before it downloads one. Below the
"best" figure a part of the model runs from RAM or the SSD, or the context is smaller
([figures](docs/arm64.md#the-share-on-an-n1x-laptop); smaller shares were imitated on our 64 GB laptop).

### One step (interactive installer)

1. Download `emerald-v1.4.0-windows-arm64.zip` from [Releases](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.4.0)
   and unzip it somewhere you want to keep it, in a folder that OneDrive does not back up. The executables are not code-signed, so
   Windows may ask you to confirm ("More info", then "Run anyway"). With Smart App Control on, or under a company rule that allows
   only signed programs, there is no such button: see "Unsigned programs" in `installer\INSTALL.txt`.
2. Open the unzipped folder, then `installer`, and double-click **`Install Emerald.cmd`**. No administrator rights are needed.
3. At the prompt:
   - **Pick your models** (press Enter for `1` = Qwen4-35B-A3B, or type `1,3` for Qwen4 and Muse, or `all`).
   - **Choose whether to set up DeskDive** (`[y/N]`). It needs a model that can see; the installer says so when none is picked.
   - With more than one model, **choose the home model**: it is loaded at the start and answers requests that name no model, or a
     name the server does not know. A request that names another installed model loads that one (6 to 11 seconds; to Mistral 5 about 17, measured on 25 December
     2026 with a build of 1.3.1).
   - **Advanced settings** (`[y/N]`): context size (262K or 1M), image input, video input (a download of 57 MB), the size of the
     conversation cache on disk, and the minutes without a request before the model is unloaded (30). While a model is loaded, the
     screen stays on.
   - An answer the installer does not understand is asked again. Yes and no can also be typed as ja, oui, si, nein or non, and `quit`
     stops with nothing changed.
4. "Emerald is installed." in green means that every check passed: open the Start Menu, find the **Emerald** folder and click
   **Start Emerald** (and optionally **Start DeskDive** if you enabled it). "Emerald is not ready yet" names what failed and what to do.
   The API is at `http://127.0.0.1:8080/v1` and the web UI at `http://127.0.0.1:8080/`. If another program uses port 8080, the
   installer offers the next free port and shows the address.

The installer checks the computer first: Windows on Arm, the NVIDIA driver (616.41 or newer), whether `basalt.exe` can use the GPU, RAM,
whether the models you picked fit the GPU's share of memory, page file, disk space, port, and whether the folder is in OneDrive. It stops
before the download when Emerald cannot run. Then it adds NVIDIA's cuBLAS DLLs to `bin\` (from NVIDIA's package on PyPI, or from
NVIDIA's own server when that does not answer; both are checked against a pinned SHA-256), builds the Python environment with `uv sync --python cpython-3.13-windows-aarch64 --locked --group installer` (with your `uv` if it is 0.13.8 or newer and
built for Arm, else with a pinned, checksummed one of its own), downloads each model at a pinned Hugging Face revision and compares it
with its pinned SHA-256, writes `basalt_config.json` (and `deskdive.toml`), runs `basalt.exe doctor`, `basalt.exe config check` and
`deskdive.exe self-check`, and adds Start Menu shortcuts (**Start Emerald**, **Stop Emerald**, **Uninstall Emerald**, and **Start
DeskDive** if you enabled it). Its last screen lists the exact model names for API requests, and says when an idle model is unloaded.
With Cascade-3 a last step adds its helper model; if that fails, everything else is in place and the next run goes on with it.
It uses the proxy set in Windows or in `HTTPS_PROXY`, and the certificates installed in Windows. A download that is cut off goes on where
it stopped. When a sign-in page of the network answers instead of a file, the installer says so and keeps what has arrived.
While it downloads or converts, it keeps the laptop from going to sleep; the screen may turn off. Connect the charger and leave the lid open: on
battery, or with the lid closed, Windows puts a laptop to sleep all the same. The folder `models` may be a link to a folder on another drive
(`installer\INSTALL.txt` has the command).

**Run it again at any time** to add a model, change a setting or finish a cut-off run: it lists what you had chosen, and downloads go on where they stopped. Installed models stay installed, and
a setting you changed by hand in `basalt_config.json` or `deskdive.toml` stays as you set it; the file it replaces is kept as
`<name>.bak-<time>`. **To update**, stop Emerald, put the new version into a new folder or over the old one, and run its installer. Your
settings stay either way: what you changed in `basalt_config.json`, by hand or on Emerald's page, what you chose in the installer,
`deskdive.toml`, and the counts and prices of "Pricing and totals". What you never changed gets the values of the new version.

**Switching between one model and several ("Pricing and totals"):** Emerald takes the counts and prices along by itself. With one model they
are in `basalt_config.totals.json`, with several in one file per model. That also holds when you update from 1.3.2 or older and add a model
in the same run. If you had several models on 1.3.2 or older and a `basalt_config.totals.json` from an earlier time is still there, Emerald
cannot tell which model it counts, and leaves it. Move it away before you go down to one model, or that model goes on with it.

**In a new folder** the installer finds the old Emerald through the Start Menu and asks "Take your settings from ...?". Enter takes them,
and at the list of models Enter takes the models of the old folder, linked without a second copy when both are on one drive. If `models`
in the old folder is a link to another drive, first make the same link in the new folder, to the same place (`installer\INSTALL.txt` has the
command). Otherwise the models are copied to the drive of the new folder. Press Enter at the questions that follow as well. If you
renamed or moved the old folder before, the installer cannot find it, and says so. To name the old folder yourself, add
`-Source <old folder>\models -Link`; with `-NonInteractive` the installer needs that, and then takes the settings without asking.
`-ResetConfig` starts with new ones. Nothing in the old folder is changed. Files of your own in it, such as another model, stay there, and
the installer names them.

**Over the old folder:** unzip the download somewhere else and copy everything in its folder `emerald-v1.4.0-windows-arm64` into the old
folder. Let Windows replace the files, then run the installer there. The download has no `basalt_config.json`, so yours stays.

**From an older version:** 1.0.0 and 1.1.0 kept no record of what was yours, so their settings do not come along by themselves. If you
changed `basalt_config.json` there, copy it into the new folder before you run the installer. To keep the counts and prices of "Pricing and
totals", copy `basalt_config.totals*.json` as well. With the settings of 1.2.0 an idle model
stays loaded, so the installer asks once after how many minutes to unload it (Enter: 30, 0: never).

**To go back**, if you updated into a new folder, stop Emerald and run the installer in the old folder again. Nothing was changed there, and **Start Emerald** is the old
version's again. If Emerald starts with Windows, run it there from Terminal instead:
`powershell -ExecutionPolicy Bypass -File installer\install.ps1 -SkipModel -Autostart`. Settings and counts from the time since the update stay in the 1.4.0 folder (to take
them along, do steps 3 and 4 below first); when you update again later, unzip into a fresh one. The installer and **Start Emerald** of 1.3.0 stop at a separate adapter entry (one with `"base"` instead of `"model"`) in
`basalt_config.json`: take that entry out first (not `-ResetConfig`, which begins a new file).

**To go back after an update over the old folder** (it is the 1.4.0 folder now):

1. Stop Emerald and unzip 1.3.0 into a folder of its own on the same drive, not over the 1.4.0 folder: its `basalt_config.json` would replace yours.
2. Move the folder `models` from the 1.4.0 folder into it. (If `models` is a link to another drive, make the same link there instead.)
3. Copy `basalt_config.json` from the 1.4.0 folder into it as well, over the one that is there. In this copy delete what 1.3.0 does not
   know: the `"network-control"` line under `"server"` (and, if it is the last line of its block, the comma at the end of the line above
   it), every entry with `"base"` instead of `"model"`, and any `//` comments. If you had turned image input off for a Qwen4, add the
   line `"vision": "off",` below `"model"` in its entry, or 1.3.0 turns it on again.
4. Copy `basalt_config.totals*.json`, the counts and prices of "Pricing and totals", and, if you use DeskDive, `deskdive.toml` into it too.
5. Run the installer in the 1.3.0 folder and press Enter at the list of models and at the questions. If Emerald starts with Windows, run it
   there from Terminal instead, or Windows goes on starting the 1.4.0 folder:
   `powershell -ExecutionPolicy Bypass -File installer\install.ps1 -Autostart`. Move `models` first: the installer of 1.3.0 takes a model that is
   not there out of the settings.

**After an update into a new folder** the Start Menu belongs to the new version. If the old one started with Windows, the new one does
as soon as it has a model and its checks pass. When the new version works, delete the old folder in File Explorer; linked packs stay in
the new one. If `models\` in the new folder is a link into the old folder, all your models are only there: move them out first, as
`installer\INSTALL.txt` says under "To get rid of the old folder". Models that you did not choose in the new version are only in the
old folder and are deleted with it: to keep one, run the new installer again with the same `-Source` and `-Link` and choose it too. Do
not run the uninstaller of 1.3.0 or older for that: it also removes the new version's shortcuts (running the new installer again brings
the Start Menu back).

Options go after the command, in a command prompt or PowerShell in the unzipped folder:

```bat
powershell -ExecutionPolicy Bypass -File installer\install.ps1 -Models qwen4,muse
```

| Option | Effect |
|---|---|
| `-Models <list>` | comma-separated ids (`qwen4`, `qwen4-abliterated`, `muse`, `mistral5`, `cascade3`, or `all`) |
| `-RemoveModel <list>` | stop serving a model; its pack stays in `models\` |
| `-HomeModel <id>` | the model that is loaded at the start |
| `-Context 1m` / `262k` | the context of Qwen4, Qwen4 abliterated and Muse |
| `-Vision` / `-NoVision` | image input; on by default for the two Qwen4, off for Muse and Mistral 5. From the first picture on it takes RAM (0.9 GB with Qwen4, 1.7 with Muse, 3.3 with Mistral 5), until 10 minutes pass without one |
| `-NoHelper` | leave out Cascade-3's helper model in this run; a later run without it adds the helper. A helper that is in the pack already stays (`"spec": 0` in the model's entry turns it off) |
| `-WithVideo` | video input for the two Qwen4 and Muse: downloads five libraries of FFmpeg 9.1 (57 MB, LGPL) into `bin\`. Switches image input on for them if none has it |
| `-DiskCacheGiB <n>` | conversation cache on disk, per model. Default: 32 or 16 where all models together take at most an eighth of the free space, else 8; at least 32 with Qwen4 at 1M and 16 with Muse at 1M |
| `-IdleMinutes <n>` | minutes without a request before the home model, or the only one, is unloaded, so that the screen can turn off (30 in a new configuration; 0: never) |
| `-Port <n>` | the server's port |
| `-DeskDive` / `-NoDeskDive` | DeskDive on or off, without the question; `-DeskDiveModel <id>` and `-DeskDiveMode standard` / `step_confirm` choose its model and mode |
| `-NonInteractive` | no questions, and no DeskDive unless asked for. Without `-Models` it takes what is installed, or with `-Source` at an older Emerald the models that one had, else Qwen4 |
| `-DryRun` | print what each step would do; change nothing |
| `-Source <folder> [-Link]` | take `.basalt` packs from a folder, searched five levels deep; `-Link` hard-links them on the same drive. From the `models` folder of an older Emerald its settings come along. A linked Cascade-3 becomes a copy when it gets its helper model, so the other folder's pack stays as it is |
| `-SkipModel` | repair everything but the packs; adds no model |
| `-ResetConfig` | write `basalt_config.json` anew, without your changes (kept as a `.bak-` file) and without the settings of an old folder |
| `-Verify` | hash the installed packs again |
| `-Autostart` | start Emerald when you sign in to Windows. To end that, delete "Start Emerald" in the Startup folder (Windows key + R, `shell:startup`), or switch it off under Settings > Apps > Startup |
| `-ForceDownloadUv` | use the installer's own `uv`, not the one on `PATH` |
| `-IgnoreChecks` | go on although a model does not fit your GPU's share or `basalt.exe` did not start in step 1. It does not help with an old driver or another GPU |

The exit code is 0 when all is well, 1 when the installer stopped, and 2 when everything is in place but a check failed.

`installer\INSTALL.txt` has the same steps in plain words. **Uninstall Emerald** in the Start Menu removes the shortcuts,
`deskdive.toml`, `.venv`, the downloaded `uv`, the cuBLAS DLLs, FFmpeg's libraries and encoded pictures left in the temp folder. It asks
before deleting model packs and their `.ngram` copies, says in every question which folder it is about, and leaves the shortcuts of an
Emerald in another folder. It names what it leaves outside the folder: the conversation cache in `%USERPROFILE%\.cache\basalt`, DeskDive's
own state in `%USERPROFILE%\.config\deskdive`, and uv's packages and Python in `%LOCALAPPDATA%\uv\cache` and `%APPDATA%\uv\python`,
which other programs may use.

### Optional: DeskDive desktop controller (`v0.4.1`)

[DeskDive](https://github.com/lymvista/DeskDive) (`MIT` or `Apache-2.0`) is a desktop controller written in Rust: a model looks at
your screen, moves the mouse and types. It is bundled as `bin\deskdive.exe`, built for ARM64 from its `v0.4.1` source; no Rust
toolchain is needed.

- **Which models work with it:** **Qwen4-35B-A3B** and its abliterated variant (the fastest), **Muse Glimmer 1.5** (slower) and
  **Mistral 5 Nano** (slower, 3 to 6 s to read each screenshot, and it thinks briefly before every step). **Cascade-3** is text-only and does
  not work.
- **What the installer sets up:** `deskdive.toml`, pointed at Emerald on this computer; image input for the model DeskDive uses,
  which becomes the home model unless you chose another (a model that is not is unloaded after a minute's pause); the **Start DeskDive** shortcut; and
  the command that prints the MCP configuration (`bin\deskdive.exe --config deskdive.toml mcp --print-config`).
- **What it asks before doing:** a new `deskdive.toml` has `execution_mode = "step_confirm"`: every action is shown and waits for your
  confirmation. In the other mode, `"standard"`, it asks only before risky keys (Enter, Delete, Alt+F4), typed shell commands and
  buttons it finds by a label such as Send or Delete; **a click aimed by position on the screen is not confirmed.** Moving the mouse
  or pressing any key pauses it, and **Esc twice stops it**. (What each mode confirms was read in DeskDive's source, not tried.)

### Alternative: set it up by hand

1. Download and unzip `emerald-v1.4.0-windows-arm64.zip`.
2. Add NVIDIA's cuBLAS library, which the engine loads at start. Download `nvidia_cublas-13.8.0.4-py3-none-win_arm64.whl` (147 MB) from
   NVIDIA's package on PyPI, <https://pypi.org/project/nvidia-cublas/13.8.0.4/#files>. It is a zip: put `.zip` after its name, open it,
   and copy `cublas64_13.dll` and `cublasLt64_13.dll` from its folder `nvidia\cu13\bin\arm64` into `bin\`, beside `basalt.exe`. The same
   two files are in `libcublas` (`13.8.0.4`, CUDA 13.4.2), folder `bin\arm64`, on NVIDIA's own server, which can be slow:
   <https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-arm64/>.
3. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if you do not have it. Then, in a command prompt in the
   unzipped folder, create the Python environment (pinned in `uv.lock`, including `huggingface-hub`
   in the `installer` dependency group) and download one or more verified model packs:

   ```bat
   uv sync --python cpython-3.13-windows-aarch64 --locked --group installer
   .venv\Scripts\hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision e986e975935d96b01f491dd9f9bf4ca9dce112d5 --local-dir models
   ```

   After an update by hand run the first of these two lines again. 1.4.0 needs one more package, `pypdfium2`; without it Emerald runs, but scanned PDF pages
   that have to be drawn are only named to the model.

   `--python` asks for a Python for Arm; without it `uv` may take one for x64, which Windows then emulates, and the server is slower.
   Where `uv` cannot download that Python, `--python any-any-windows-aarch64` takes a Python 3.12 to 3.14 for Arm that is installed.
   On a network that replaces website certificates with its own, use
   `uv sync --python cpython-3.13-windows-aarch64 --system-certs --locked --group installer`.

   Other tested packs:
   - **Muse Glimmer 1.5 30B (19.3 GB):** `.venv\Scripts\hf download jesdga/Muse-Glimmer-1.5-Basalt Muse-Glimmer-1.5-30B-NVFP4.basalt --revision cc9927ff66a17699b784c3840ca2537e61a841d3 --local-dir models` (preset: `basalt_config.muse.json`)
   - **Mistral 5 Nano Preview (59.2 GB):** `.venv\Scripts\hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --revision 3a5683425369909fd2b9cb48fb8793567c6e156b --local-dir models` (preset: `basalt_config.mistral5.json`)
   - **Nemotron-Labs Cascade-3 30B A3B (text-only, 20.4 GB converted from 63.2 GB of BF16; 85 GB of disk meanwhile):**
     `.venv\Scripts\python.exe -I installer\cascade3-fetch.py nvidia/Nemotron-Labs-Cascade-3-30B-A3B 69f8b672dd1512d2c3025183798d2276ef400c52 . models\Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt` (preset: `basalt_config.cascade3.json`)
     Its helper model, if you want it, with Emerald stopped (2.4 GB free; it changes the pack in place, in every folder that shares it by a hard link):
     `.venv\Scripts\hf download leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2 model.safetensors config.json --revision 1f5c1ff56801b2048ac8dbaecb8d7981dc857400 --local-dir models\helper`, then
     `.venv\Scripts\python.exe -I tools\convert\convert.py --drafter models\helper --into models\Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt --undo-dir models\helper-undo`.
     The pack then has 20,350,145,971 bytes, SHA-256 `a043183ce6f2a423f00b89229202eaefe43d4fc17fb76b78040b6d501d0aaae4`; delete the two folders `models\helper` and `models\helper-undo`.

   The presets leave image input off. To send pictures, add `"vision": "dynamic"` to the model's entry under `models` in the
   configuration (not for Cascade-3, which reads text only).

   Expected Qwen4-35B-A3B file: `34,384,266,513` bytes, SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`
   (earlier revision `8d5b2768`, SHA-256 `82d6bdee...`, also works unchanged).

4. Copy a preset to `basalt_config.json`, the file the server reads and an update leaves alone, then check your setup and start. If you have
   a `basalt_config.json` already, leave out the first line, which would replace it:

   ```bat
   copy basalt_config.qwen4.json basalt_config.json
   bin\basalt.exe doctor --config basalt_config.json
   bin\basalt.exe config check basalt_config.json
   bin\basalt.exe serve --config basalt_config.json
   ```

If Windows reports that `MSVCP140.dll` or `VCRUNTIME140.dll` is missing, install Microsoft's
[Visual C++ Redistributable for ARM64](https://aka.ms/vc14/vc_redist.arm64.exe). The download's presets are documented under
[Configuration](#configuration).

If a model does not load, or Emerald stops, although memory looks free: let Windows manage the size of the page file and keep space
free on that drive. The engine's log says at every start how much of RAM plus page file (the commit charge) is free.

### Alternative: Abliterated Qwen4-35B-A3B (`SC117`)

Emerald also ships a ready-to-run config (`basalt_config.abliterated.json`) for the top verified abliterated Basalt pack,
[`SC117/Qwen4-35B-A3B-abliterated-Basalt`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Basalt) (Apache-2.0, pinned to
revision `d0584559`).

- **Safety and provenance:** `.basalt` is a pure binary `BASALTMF v2` tensor container (no Python pickle or executable code).
  18 of its 20 sections — including the tokenizer, chat protocol, `IQ4_NL` PLE n-gram table, vision tower, `head_i8`, `hc_fp8`,
  DFlash 2 drafter, and 2026-12-07 MTP drafter — are **byte-identical** to `jesdga/Qwen4-35B-A3B-Basalt` (`e986e975`, exact same
  `34,384,266,513`-byte layout); only the 78 residual-stream writers in layers 8–33 (`experts` and `dense_i8`) are modified in
  place. *Note: refusals are reduced on purpose; review outputs before relying on them and add moderation/access controls if
  exposing the API to other users.*
- **Download (full pack, 34.38 GB):**

  ```bat
  .venv\Scripts\hf download SC117/Qwen4-35B-A3B-abliterated-Basalt Qwen4-35B-A3B-abliterated-NVFP4.basalt --revision d058455920332244d3c82aafba8640d805dbbeef --local-dir models
  ```

  Expected file: `34,384,266,513` bytes, SHA-256 `75c5399dafda59944137ffc470882b0e9fb006957697ee32deadefb84ed36edf`.
- **Or patch an existing official `e986e975` pack (3.89 GiB download instead of 34.38 GB):**
  If you already have `models\Qwen4-35B-A3B-NVFP4.basalt` with SHA-256 `09bc931b...`, download SC117's verified binary delta and
  pure-stdlib Python applier (audited: stdlib only, checks full-file SHA-256 before and after writing):

  ```bat
  .venv\Scripts\hf download SC117/Qwen4-35B-A3B-abliterated-Basalt delta/basalt-p3-delta.bin delta/apply_basalt_delta.py --revision d058455920332244d3c82aafba8640d805dbbeef --local-dir .
  .venv\Scripts\python.exe delta\apply_basalt_delta.py --src models\Qwen4-35B-A3B-NVFP4.basalt --patch delta\basalt-p3-delta.bin --dst models\Qwen4-35B-A3B-abliterated-NVFP4.basalt
  ```

- **Start:** copy the preset to `basalt_config.json` first; if you have that file already, keep a copy of yours. What you change on
  Emerald's page is saved in the file that Emerald was started with, and an update replaces the presets.

  ```bat
  copy basalt_config.abliterated.json basalt_config.json
  bin\basalt.exe config check basalt_config.json
  bin\basalt.exe serve --config basalt_config.json
  ```

- **Inference adjustments for the abliterated pack:**
  - **Cache directory isolation:** Because `SC117` patches `experts` and `dense_i8` in place while keeping `meta` byte-identical
    to `jesdga` (`e986e975`), Emerald 1.0.0 mixes weight-section digests into the server's cache key (`serve/engine/modelfile.py`)
    so the standard and abliterated packs never collide on `engine.log` or compete for the same 8 GiB disk conversation cache.
  - **Model ID:** `basalt_config.abliterated.json` sets `"alias": "Qwen4-35B-A3B-abliterated"` so OpenAI/Anthropic clients and
    the web UI distinguish it cleanly from the standard pack.
  - **Exact speculative verification:** Both DFlash 2 (default, 94.4% `struct` acceptance) and MTP are verified strictly against
    the abliterated target logits, so drafting cannot re-introduce refusals. Leave `--drift-guard` **off** (default) with the
    abliterated pack so relaxed verification never biases borderline tokens back toward the unmodified base drafter.
  - **Reasoning effort:** Qwen4's native `qwen4` chat protocol defaults to `reasoning_effort = high`, which matches SC117's
    lowest-refusal operating point (`0.0%` refusal across 40 bilingual prompts with zero loops, vs `10.0%` with thinking off).
  - **Measured N1X config options on `SC117`** (RTX Spark N1X, 36.5 GiB GPU share, `basalt-bench --seed 42`, `15.0 s` `4×262K`
    cold start, `100%` bit-exact `--spec 0` parity for both `dflash2` and `mtp`). These are 1.0.0's figures, from before `"spec": 64`.
    With 64, which the configurations set today, 1.2.0 did not use the MTP drafter's proposals; since 1.3.0 it does: new text at 202 to
    209 tok/s instead of 71 to 72 (standard pack, one start each, during development):

    | Config (on `basalt_config.abliterated.json`) | `conv` | `struct` | `prose` | `pp16k` / `pp64k` | Notes |
    |---|---:|---:|---:|---:|---|
    | **Default** (`dflash2`, `int8`, `lazy`, auto VRAM PLE) | 130.7 | **311.5** | 108.2 | 7,678–8,060 / 7,494 | **Recommended lossless default** (4.9 GiB VRAM free; auto VRAM PLE adds +10–25% vs `--ple-io direct`) |
    | `"drafter": "mtp"` (2026-12-07 MTP, `int8`) | **135.0** | 278.7 | 110.8 | 7,508 | Lossless bit-exact; +3.3% `conv` / +2.4% `prose`, -10.5% `struct` |
    | `"kv": "nvfp4"` (`dflash2`) | 132.0 | **311.5** | 111.2 | **8,068–8,313** / **7,864** | **+4.9% 64K prefill & 41% smaller KV** (`1.85` vs `3.02 GiB` at 262K; opt-in `+0.004–0.008` KLD) |
    | `"kv": "nvfp4"` + `"drafter": "mtp"` | 134.0 | 284.8 | **116.8** | 7,720 | Highest prose speed without route pruning (+7.9% `prose`) |
    | `"embedding-gpu": true` (`dflash2`, `int8`) | 130.6 | 308.5 | 108.2 | 7,793 | Bit-exact; drops host pinned RAM `1.17 → 0.67 GiB` while keeping VRAM PLE on 36+ GiB carve-outs |
    | `"route-coprune": "safe"` (`dflash2`, `int8`) | 129.6 | **347.8** | 113.0 | 7,774 | **Opt-in lossy**: +11.7% `struct` (exact 7,230-tok stop) & +4.4% `prose` |
    | `"route-coprune": "safe"` + `"drafter": "mtp"` | **135.8** | 310.7 | 115.8 | 7,428 | **Opt-in lossy**: +3.9% `conv` & +7.0% `prose` while matching DFlash 2 `struct` |

**Coming from 1.3.2, 1.3.1, 1.3.0, 1.2.0, 1.0.0, 0.5.68, 0.5.67, 0.4.1, 0.4.0 or 0.3.0:**
- If you already have any `.basalt` pack (e.g. the **34.38 GB** `Qwen4-35B-A3B-NVFP4.basalt` with SHA-256 `82d6bdee...` or
  `09bc931b...`, or `SC117` / Muse / Mistral 5 / Cascade-3 packs), **keep those files** — pass `-Source <your-models-folder> -Link`
  to `installer\install.ps1` after unzipping `emerald-v1.4.0-windows-arm64.zip` to reuse them without re-downloading. Each is
  compared with its pinned SHA-256 once. The 4.2 GB delta for the abliterated pack applies only to `09bc931b...`.
- **Model names:** with more than one model, a request has to name the one it wants, spelled as on the installer's last screen (in any
  case). A name no model has is answered by the home model, and the server's window says so once.
- If you still have the older 46.2 GB (0.3.0) or 36.2 GB pre-0.7.0 (`hc8`) Qwen4 pack, re-download using the pinned
  `--revision e986e975` command above.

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
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DBASALT_MODELS=qwen4exp;museglimmer;mistral5;nemotronh" -DCMAKE_CUDA_ARCHITECTURES=121 ^
  "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%/bin/nvcc.exe" "-DCUDAToolkit_ROOT=%CUDA_PATH%" ^
  "-DCUDAToolkit_LIBRARY_DIR=%CUDA_PATH%/lib/arm64"
cmake --build build -j 6
```

The build of all four engines takes about 15 to 25 minutes and the executables land in `bin\` (pass a subset such as
`-DBASALT_MODELS=qwen4exp` for a faster single-model build). Two settings make it an Emerald N1X build:

- `-DCMAKE_CUDA_ARCHITECTURES=121` builds for compute capability 12.1 (the default, 120, is Basalt's desktop RTX 50 target).
- `-DBASALT_MODELS=qwen4exp;museglimmer;mistral5;nemotronh` builds all four model engines shipped in Emerald 1.4.0.

Then, in the same command prompt (it has the CUDA libraries on its path), set up the server's Python environment (`pyproject.toml` / `uv.lock`), download one or more packs and start:

```bat
uv sync --python cpython-3.13-windows-aarch64 --locked --group installer
.venv\Scripts\hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision e986e975935d96b01f491dd9f9bf4ca9dce112d5 --local-dir models
copy basalt_config.qwen4.json basalt_config.json
bin\basalt.exe config check basalt_config.json
bin\basalt.exe serve --config basalt_config.json
```

## Configuration

The server reads `basalt_config.json`. The installer writes that file; if you start by hand, copy one of the presets to that name.
`basalt_config.qwen4.json` is the Qwen4-35B-A3B configuration:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "Qwen4-35B-A3B",
      "gpu": "0",
      "max-context": 262144,
      "kv": "int8",
      "fit-max-tokens": true,
      "max-running": 4,
      "embedding-gpu": true,
      "idle-unload": 1800
    }
  ],
  "engine": {
    "vram-reserve-mib": 1024,
    "ram-reserve-mib": 4096,
    "resident-budget-gib": 6,
    "conversation-cache-mib": 2048,
    "conversation-cache-disk-mib": 8192,
    "gpu-wait": "lazy",
    "spec": 64
  },
  "server": { "host": "127.0.0.1", "port": 8080, "network-control": false }
}
```

- **Context and conversations:** `max-context` is the context of one conversation and `max-running` the number of
  conversations served at once. The memory for them grows as they are used: about 700 MiB of GPU memory per 70,000 tokens
  held on Qwen4.
- **An idle model:** `idle-unload` is the number of seconds without a request after which the model is unloaded. While it is loaded, the
  screen stays on. Leave the key out to keep it loaded.
- **Windows RAM:** this source keeps no copy of the model's experts in RAM when all of them fit in GPU memory, which they
  do on the N1X for Qwen4, Muse Glimmer 1.5 and Cascade-3. `resident-budget-gib` caps the RAM expert copy where one is
  needed (such as Mistral 5 Nano, which streams cold experts from RAM and SSD) and does nothing when all experts fit in VRAM.
  Do not raise `ram-reserve-mib` towards the free RAM: the engine also uses it as a floor while serving and holds requests
  back when free RAM is below it.
- **Rewrites and edits:** `"spec": 64` is enabled by default on Qwen4 and Muse presets for wide lookup windows
  ([1.1.0](#64-row-windows-table-placement-and-fixes-110)); new text is not affected.
- **The n-gram table (Qwen4):** with `"ple-io"` unset the engine places it automatically (GPU memory, or the SSD where the
  conversations this config allows would need the room). When left on the SSD on Windows, `--ple-file auto` (default)
  creates `<model>.ngram` once so row reads bypass the OS file cache (**+21–34%** cold first-sight prompt reads); models of one folder
  that hold the same table, such as Qwen4 and its abliterated variant, share that copy. While GPU memory is free, the engine also keeps
  the table there, until five minutes have passed without a request. Other GPU programs find about 2 to 3 GiB free at first; when they
  take memory, the table makes more room within a second. The 1M preset leaves free GPU memory alone (`"ple-io": "direct"`). Set `"ple-file": "off"` to skip the sidecar copy, or `"ple-io": "vram"` / `"direct"` to pin placement; `"direct"` also
  leaves the free GPU memory alone.
- **Shipped presets:** `basalt_config.qwen4.json` (Qwen4 262K), `basalt_config.abliterated.json` (SC117 Qwen4 262K),
  `basalt_config.long-context.json` (Qwen4 1M, `nvfp4` K/V), `basalt_config.muse.json` (Muse Glimmer 1.5 262K),
  `basalt_config.muse.long-context.json` (Muse 1M, `int8` K/V and A16 prompts: closer to the model, prompts read 15 to 30% slower),
  `basalt_config.mistral5.json` (Mistral 5 Nano 262K, `fp8` K/V), `basalt_config.cascade3.json` (Cascade-3 262K, `fp16` K/V),
  `basalt_config.128gb.json` (Qwen4 for a machine with 128 GB, not run on one), and
  `basalt_config.qwen4-muse.json` (Qwen4 and Muse behind one server, `"home-model": "Qwen4-35B-A3B"`). On a 64 GB laptop the
  installer writes the same settings as that model's preset for one model, plus image input for the two Qwen4, and a disk
  cache by the free space. With a larger or smaller GPU share it adapts them ([the share](docs/arm64.md#the-share-on-an-n1x-laptop)).
- **A key the engine does not know stops the start.** `bin\basalt.exe --list-flags` prints the options a build accepts,
  `bin\basalt.exe config check basalt_config.json` checks a config file and the model files it names without loading one (a
  missing or cut-off pack, a damaged header, a setting or K/V format the model does not take, two models that would share a cache
  folder; the weights are not checked), and `bin\basalt.exe doctor --config basalt_config.json`
  checks the driver, GPU, Python environment, cuBLAS libraries and the config's port.
- **A report about your laptop:** `bin\basalt.exe doctor --report` prints a short text about the laptop and its settings, without private data,
  to paste into [Discussions](https://github.com/BenGoldfeder17/Emerald/discussions). The settings for GPU shares other than 36.5 GB are
  worked out, not tried, so reports from other laptops help ([what is in it](docs/configuration/doctor-report.md)).
- **Everything else:** Basalt's [configuration](docs/configuration/index.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md),
  [Muse Glimmer 1.5](docs/models/museglimmer.md), [Mistral 5 Nano](docs/models/mistral5.md) and
  [Nemotron-Labs Cascade-3](docs/models/nemotronh.md) pages.

## What Emerald adds to Basalt

### Options for the N1X

Each is a command-line flag and, without the dashes, a key in the config. Emerald's presets set `gpu-wait` to `lazy`, and
`embedding-gpu` for Qwen4. Without a configuration, a start on an integrated GPU under Windows chooses by itself:
`gpu-wait` `lazy`, 4 GiB of RAM left to Windows, and copy windows of 64 tokens for Qwen4 with its DFlash 2 drafter and for Muse.

| Option | What it does | Measured on the N1X |
|---|---|---|
| `--gpu-wait lazy` | The CPU thread that waits for the GPU sleeps through most of each wait and spins only at the end. The default with an integrated GPU on Windows. Other modes: `auto` (the default elsewhere), `spin`, `yield`, `block`. | Qwen4-35B-A3B: the engine's processes use 0.55 of a core while generating instead of 1.06, with the same text at temperature 0; code is 2% slower (194 against 198 tok/s, before the later kernel stack). |
| `--embedding-gpu` | Qwen4-35B-A3B (one GPU, added in [PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5)): keeps the token embedding (515 MiB) in GPU memory instead of page-locked system RAM, which leaves that much more RAM to Windows. | On a 32 GiB GPU share (4 slots, 262,144 context, `--kv nvfp4`, `--ple-io direct`): GPU memory after start 23,066 to 23,578 MiB, decode 193 tok/s (1 request) and 250–253 (2 requests) vs 193–194 and 255 without it (within run-to-run spread), identical text at temperature 0. On borderline GPU shares (~34–37 GiB) using auto `--ple-io vram`, check that the extra 515 MiB does not push the n-gram table back to SSD. |

### Experimental options

Off by default (zero overhead and identical output unless passed on the command line or in `basalt_config.json`):

| Option | What it does | Notes |
|---|---|---|
| `--loop-adapter PATH` (`--loop-passes N`) | Qwen4-35B-A3B (experimental, from [PR #1](https://github.com/BenGoldfeder17/Emerald/pull/1) / Basalt `#1845`): loads a looped-adapter `.safetensors` + `.json` checkpoint (such as [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)) and repeats core layers 12–27 `N` times per token (`2` = 56 visits, `3` = 72 visits) using the resident weights. | Can be passed directly to `basalt.exe serve --config basalt_config.json --loop-adapter PATH --loop-passes 2` or under `"engine"` / `"models"` in `basalt_config.json`. See [`docs/precision/looped-adapter.md`](docs/precision/looped-adapter.md). |
| `--route-coprune [safe\|K:W[:P]]` | Qwen4-35B-A3B (**opt-in lossy**, default off; from Basalt `#2246`): core-anchored window-coherent MoE expert pruning in multi-token verify windows. Keeps each token's top `K` core experts plus experts already activated by other tokens in the window for free, dropping low-mass single-token orphans and L1-renormalizing. It prunes steps of up to 32 tokens; the wider copying steps run exact. | Measured on N1X (`safe` = `4:0.16:2`): **`conv` 150.2 (+12.4%)**, **`struct` 334.4 (+12.0%, exact 7,230-token stop)**, `prose` 108.6 (-5.0%). Best on wide verify windows (`T=5..8`) and structured/code generation. |
| `--drift-guard [d30\|d55\|D_max]` | **Opt-in lossy**, default off (from Basalt `#2262`): bounded-deficit greedy speculative verifier with a bidirectional Red-Zone shield protecting digits, operators, indentation, negations, and `<tool_call>` spans. | Sampled requests, JSON/tool calls, grammar, and `logit_bias` stay strictly exact. Composes with `--route-coprune` on greedy workloads. |

### What is new (1.4.0)

The figures compare 1.4.0 with 1.3.2, the version before it, on the same laptop. They were measured from 28 to 30 December 2026 with builds made during
development. Most of them come from one run each, and in many of these runs other programs were working, so they are good for large
differences only. How often the repaired faults happened to people was not measured.

**Videos and pictures**
- Running replies go on while Emerald reads a video or scanned pages. They get about a third of the time:

  | What is read | Model | Longest pause of a reply, 1.3.2 | 1.4.0 |
  |---|---|---:|---:|
  | A clip of one minute in full HD | Muse | 26 to 32 s | 0.6 to 0.8 s |
  | 14 scanned pages | Qwen4 | 7.4 s | 0.6 to 0.8 s |
  | A clip of one minute in full HD | Qwen4 | | 0.4 s |
  | 5 to 14 scanned pages | Muse | | 1.5 to 2.3 s |
  | 8 scanned pages | Mistral 5 | | 1.7 to 2.0 s |

  In these tests the replies had the same words as without the video or the pages. On Qwen4 that holds while all of its experts are in GPU
  memory; beside very long chats a reply can be worded differently, as before. On Mistral 5 one reply stood still for 6.5 seconds, because
  it reached its thinking limit while a group of pages was read ([what is left](docs/known-issues.md#video-holds-others)).
  Beside a video with Muse one pause was 1.1 seconds while other programs kept the CPU busy. When many requests bring one or a few pictures each,
  the replies get less than a third: with about 20 of them the longest pause was about 3 seconds with Muse and 1.5 with Qwen4.
  The scanned pages in the table were A4 at 150 dpi. With Qwen4 a reply stands still for 5 to 9 seconds for each A4 page scanned at 300 dpi or photo of about 9 to 10
  megapixels, less for smaller ones and longer for larger ones, in older versions too. We estimate up to about 30 seconds for a photo of 17 megapixels or more. Over a request with four pictures of 10 megapixels the
  reply kept 27% of its speed.
- What it costs: a clip that is read alone takes Muse as long as before. The clip of one minute took 26 seconds to convert, and 41 with one
  reply beside it. Scanned pages take longer too: 14 pages took Muse 29 seconds beside one reply instead of 19. Qwen4 took 14 seconds beside
  two replies instead of 8.
- While pictures or a video are read, a new streamed request with text alone hears from the server at once, and one with new pictures or a video
  after about ten seconds. Then a sign of life comes every ten seconds, also while a request's own files are fetched, read or
  drawn. Beside 24 scanned pages on Muse a short question had its first word after 16
  seconds instead of 47. A chat whose pictures were read before no longer waits for other people's pictures.
- Stop works while a video or pictures are read. The next question had its first word within 2 seconds of the stop with Qwen4 and
  Muse, and after 2.5 seconds with Mistral 5 (a clip and pages of 150 dpi; with Mistral 5 pages only). A large picture is read to its end first. A client that leaves frees its place in the same way.
- Muse reads long clips in large pictures. We tried 4K of 70 seconds, full HD of 5 minutes, and 4K of 10 minutes at 60 frames a second in
  10-bit HEVC, all made for the test: it named every word shown in the clips in the right order. The first word about the clip of 5 minutes came
  after 4 minutes. Beside the clip of 10 minutes a running reply wrote on; its longest pause was 0.8 seconds.
- Reading a long video no longer has a time limit of five minutes. Emerald ends the engine only when it has shown no progress for five
  minutes. Clips of [more than 10 minutes or 1 GiB](docs/known-issues.md#video) are refused.
- Scanned pages reach Muse faster: 24 pages took 33 seconds to read instead of 46. Long scans need less memory, because the server holds the
  converted data of one page at a time.
- Gray pictures (TIFF, PGM) with 16 bits a pixel, 32-bit integers or floating point reached the model almost white, or black. Now the model
  sees their shades.

**PDF, Word and links** ([documents](docs/configuration/documents.md))
- Scanned PDF pages that Emerald could not read, or only in part, are drawn and shown to the model: the JBIG2 format of many office scanners,
  pages stored in strips or layers or cut out by a mask, gray scans with 2, 4 or 16 bits a pixel, pages that hold only drawn lines and very
  large color scans. We tested this with files made for the test, not with files from a scanner.
- In a long scan of this kind the first pages are drawn until they fill half of the model's context, so that a chat with such a file goes on:
  33 pages with Qwen4 and 31 with Muse in the usual context. The model is told what is missing ([how to get the other pages](docs/known-issues.md#pdf-drawings)).
- For this Emerald installs one more Python package, `pypdfium2` 5.16.1 (4 MB). It draws the pages in a separate process with a limit of
  memory and time, so a damaged file does not stop the server.
- Word files: the small letters above a Japanese word that say how it is read no longer stand in front of the word.
- A document that is named by its path or web address may have 64 MiB (before: 32 MiB).
- A picture, video or document link that no longer answers held up every message of its chat, for up to a minute, or two for a picture or
  video. Now a link that gives nothing is waited for once and then left out with a note for five minutes, before Emerald tries it again. A
  link whose server answers with an error, or whose download breaks off, is left out only when this happens twice in a row. A link in the
  message you are sending is always tried. (The times are the limits in the code, not a measurement.)
- A chat over `/v1/responses` whose earlier messages name files only by a `file_id` can go on.

**Long chats and documents**
- Coding agents that shorten the output of earlier tool calls in every request no longer wait for nearly the whole chat to be read again. In
  a chat of 30,000 tokens whose tool output of eight turns ago is shortened at every turn, Muse reads about 10,000 tokens a turn instead of
  26,000, and the first word comes after 4.0 seconds instead of 9.4. Qwen4 reads 9,700 instead of 28,400, and its first
  word comes after 1.5 seconds instead of 4.1 (one run each). This also holds when more agents take turns than there are places. The first
  shortening still reads the chat from the system prompt on, and chats with pictures gain nothing. Nothing has to be set, but the
  messages after the change have to come again as they were: an agent that ends each request with a line that changes, such as the time, and
  leaves it out of the next one gains nothing. A script played the agent in these tests, not a real program. On Muse the engine took about
  0.3 GiB more of Windows' RAM while such a chat ran.
- Qwen4 no longer reads a whole chat again when it had been moved to RAM and the next request is much shorter than the chat was.
- A chat keeps the state after up to five of its turns instead of two while there is room, in all four places and not only in the first. So
  a change of a message a few turns back costs only what follows it.
- Qwen4 finds a document again in a new chat also after a longer first question: of up to about 8,000 tokens in messages of 32,768 tokens or
  more (before: 2,000), and of up to about 2,000 from 4,096 tokens on (before: 240 below 8,192). With a document of 65,000 tokens and a first question of
  5,000, the next chat's first word came after about 1 second instead of 11. In exchange the first read of a message of 4,096 to 8,191 tokens takes about
  20 ms longer, and one of 32,768 or more about 1%. Such a chat takes 63 MiB more when it is moved to RAM.

**Answers and tools**
- Answers held to a format, at a temperature above 0, come as often as the model's own odds say. Before, when the model's first pick was not
  allowed, the next pick used the same random number and favored some values. In 400 answers with a seed each on Qwen4, a word that should come in 44% of
  the answers came in 28% with 1.3.2 and comes in 43% now. Without a seed we saw no difference on Qwen4. The same rule holds for all five models, for JSON
  schemas, forced tools and the script filter. JSON on Qwen4, one request at a time, came at 183 instead of 185 tok/s (six starts each), which is less
  than single starts differ. On a server set to one place it was 179 instead of 183, with two starts each.
- `thinking_temperature`: the answer has its own temperature from its very first word. Before, the first words still had the temperature of the
  thinking. In exchange the answer begins a little later: about 0.02 seconds on Qwen4, 0.04 on Mistral 5 and 0.2 on Muse. Requests
  without this setting are not affected.
- Files that Qwen4 writes back stay fast in two more cases: after a thinking that was cut at its limit (about 800 tokens a second instead of about 200)
  and when the program shows the file with an arrow behind the line numbers (about 850 instead of 205 to 258).
- Qwen4's tool calls with an empty value arrive whole. When another field followed the empty value, its tag and its text often ended up in that value, also in 1.3.0.
  Creating a file with an edit tool then failed, and an edit that removes every match of a text could write tag lines into the file instead. In an earlier build of 1.4.0, 21 of 34 calls that create
  a file and 9 of 10 that remove every match were damaged. With the repair the same requests gave no damaged call.
- Cascade-3 mixed up details of a short question that was sent again while another reply was running, for example with Regenerate: 4 of 12 answers of an earlier build of 1.4.0 were wrong.
  With the repair none of the 12 was. 1.3.0 has the same code, but we saw no wrong answer there.
- Muse no longer takes one tool's result for that of another. When one of several calls had no result, or a message stood between two
  results, the results after it carried the wrong tool's name or none. The same holds for a result that comes a round late.
- Over the Responses API, the results of several calls follow the order of the calls, with every model. When the model had thought or written
  something between two calls of one turn, their results reached it in the wrong order.
- Mistral 5 loses fewer tool calls in agent programs. Behind a late system message, for example hook output or a token count, the model can leave out
  the mark that opens a call. The call then arrived as plain text and the program stopped. Emerald now asks the model once whether it means the call, and you
  get its second reply: a proper call, or words. In our tests a short example lost its call in 2 of 60 replies before and in none of 60 now, and
  one with a JSON system message in 8 of 8 before and none of 8 now. The second reply took 8 to 45 seconds there, because the model thinks
  again. The question is [no safeguard](docs/known-issues.md#mistral5-late-system) against a call you do not want.
- Qwen4 and Cascade-3: an answer that ended with a code span over two lines showed a stray `<|im_end|>`, and the model went on. Cascade-3 then sometimes wrote its
  answer or its thinking a second time. In our test questions this happened seven times with 1.3.2, and not once now.
- An answer that writes about the `<tool_call>` tag arrives as written, also when a line begins with the tag and the name of one of your
  tools. A whole example call on lines of its own at the very end of an answer, outside a code block, is
  [still taken for a call](docs/known-issues.md#tool-tags-in-files).
- A JSON format also holds Muse's answer when the model writes a note into the answer's header. We never saw it do so; the case comes from the code.

**Waiting and restarts**
- A reply that has used up its thinking limit goes on sooner when other long prompts wait. On Muse, with four or six texts of about 17,000
  tokens at once, the longest stop in seven rounds was 3.1 seconds; in seven rounds with 1.3.2 it was 14.9. On Mistral 5 it was 3.9 seconds with
  four such texts, in one run; 1.3.0 had 15.6 and 27.6.
- After the engine was ended by force, the next request no longer fails. Windows needs about two seconds to end it, and a request sent in that
  time got an error. It now waits for the new engine: 12 of 12 were answered, each after 11 to 13 seconds.
- Requests that still waited when the engine ended are answered by the next one, with pictures too as long as the engine had not begun with them.
  Before, some or all of them could get an error `503`.
- Emerald says when the GPU's clock is probably stuck, in its window and on the page. Some N1X laptops suddenly run
  [about ten times slower](docs/known-issues.md#slow-gpu-clock) until they are hibernated. We have not seen the fault on our laptop, so the
  notice was tested with made-up times only. It says nothing on battery and in the first minute after the start.
- After a night in which the laptop slept, the home model is no longer loaded for nobody (tested with a made-up clock, not with a real night).
- An empty chat for Cascade-3 gets a clear error. Before, the connection was closed without an answer.
- `POST /v1/completions/stream`: a refused request gets its error message also while it is still sending, and the `sampling` of an input
  line is checked like that of `/v1/completions`.

**Web page and settings** ([the page](docs/console.md))
- The arrow beside `+` in the chat saves the conversation as a Markdown file, with the model, the date and the version of Basalt that Emerald builds on. Thinking is
  saved only where you have opened its row. The browser makes the file on your computer.
- The chat says when a reply was cut off, because it reached the length limit or the end of the context. Before, such a reply looked finished.
- Opening a row such as Thinking with the keyboard keeps your place. Salty finds the documentation also when your question is very long. When
  a request was refused because its `tool_calls` were malformed, the Requests page shows that request and the reason, not the text of
  another one. A message with a very long run of one Latin letter no longer makes the page in Edge stop answering.
- With an adapter in `basalt_config.json`, the settings page could save no change to the file. It can now. A setting that a model does not
  have, such as another model's KV format, is named before you save.
- **Counts and prices go along** when one model becomes several, or several one. Before, "Pricing and totals" began at zero until you renamed a file by
  hand. A model that runs alone in the place of another begins its own counts, or goes on with its own; the other's are kept.

**Installer** (tested with stand-ins)
- The advanced settings name your own values as the default. After a change by hand in `basalt_config.json` they showed 0 minutes, 262k or image
  input although the file said otherwise.
- An install of the runtime alone, followed by a `models` folder that is a link to a folder not yet made, makes that folder instead of stopping.
- With image input turned off by hand in `basalt_config.json`, the installer no longer offers video input for that model, and `-WithVideo` switches
  image input on. Before, it downloaded FFmpeg and videos could still not be sent.

**Measured, and new in the documentation**
- [Adapters](docs/configuration/adapters.md) (LoRA and control vectors) were run for the first time, on Qwen4, Muse and Mistral 5, with small random ones
  made for the test. On Qwen4 a small one writes about a third slower without drafts (54 instead of 86 tok/s, one start). Cascade-3 takes none and says so.
- Qwen4 puts [single Chinese words](docs/known-issues.md#qwen4-foreign-words) into German, Spanish and Russian answers: 41 of 99 long answers held a word of another
  script. The setting `script-filter` stops it and is off by default.

On Qwen4, a refusal of memory at one exact moment, while the GPU gives up experts for a longer chat, could leave a wrong table behind; the engine
now stops in order there. We read this in the code and never saw it.

**From Basalt** come six commits of these changes: the longer chain of kept states of a chat (Raine), the checks of `/v1/completions/stream`
(Andrew Doty) and the empty values in tool calls (DagaVedant, jemo19). Two faults were reported there: the calls that Mistral 5 loses (goodbadwolf, issue 3995) and the Chinese words in Qwen4's answers
(AlonDan, issue 1638). The [release notes](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.4.0) name them all.

### What is new (1.3.2)

The figures compare 1.3.2 with 1.3.1, the version before it, on the same laptop. They were measured on 26 and 27 December
2026 with builds made during development.
How often the repaired faults happened to people was not measured.

**Updates and the installer** (tested with stand-ins for the engine and the models)
- Into a new folder, the installer finds the old Emerald through the Start Menu or `-Source` and asks once. Then your changes in
  `basalt_config.json`, your choices in the old installer, `deskdive.toml`, video input, the counts and prices of "Pricing and totals" and
  the models come along. A setting that no longer
  exists is named and left out. An old file that cannot be read does not stop the update.
- The download has no `basalt_config.json` any more, so unzipping it over the old folder cannot replace yours. Qwen4's preset is called
  `basalt_config.qwen4.json`.
- When the folder `models` is a link to a folder on another drive, the installer now looks for free space on that drive as well. It no
  longer copies a model without looking whether the copy fits. When that drive is not connected, it says so and leaves your settings as
  they are. It also says when a drive is formatted as FAT32, which cannot hold a model. The warning about a folder in OneDrive now also
  comes when the folder is reached through links.
- The settings of an old folder come along when it is on a drive of this computer and still has its `bin\basalt.exe`. If not, the installer
  says so, and what to do.
- `-StartMenuName` takes the name of a single folder. If an earlier version put the shortcuts into a nested one, such as `AI tools\Emerald`,
  they now go into `Emerald`, and the installer says so.
- While the installer downloads or converts a model, it keeps the laptop from going to sleep. On battery it asks you to connect the charger.
- A model file that turned out to be damaged is downloaded at the next run, and the model keeps its settings. Before, the installer could
  take Qwen4 instead. When the files of all your models are gone, the next run brings back those models, not Qwen4.
- A double-click also checks model files that were copied into `models` and never checked.
- The installer and Start Emerald read a `basalt_config.json` with `//` comments or adapter entries, as the server does. When the installer writes the file
  anew, your comments are only in the `.bak-` copy, and after an update into a new folder only in the old folder's file.

**Cascade-3**
- New documents are read faster. Seconds to the first word:

  | Tokens | 1.3.1 | 1.3.2 | |
  |---:|---:|---:|---|
  | 8,883 | 2.1 | 1.5 | mean of four reads each |
  | 68,362 | 21.0 | 13.6 | mean of four reads each |
  | 247,879 | 141.5 | 79.2 | one read each |

  The answers are the same. The gain comes from two kernels: the prompt's Mamba-2 scan has one of its own, and attention
  uses the one Basalt made for Muse ([more](docs/models/nemotronh.md#reading-a-document)).
- When a reply closes a code block and then makes several tool calls, every call arrives. Before, only the first one did and the others came as
  text. Behind a block that shows other code blocks none did. Now they do when the outer block is marked with more backticks than the inner
  ones, or with `~~~`; with three outside and three inside [they still come as text](docs/known-issues.md#cascade3-calls-in-blocks).
- A call behind a code block that begins on the line of a list item (`1. ```bash`) arrives as a call too. (Both tested with made-up replies.)

**Muse Glimmer 1.5**
- While one chat reads a long text, the other chats go on more evenly. The figures are for two replies beside it. When
  nothing is read, each of the two writes about 26 tokens a second:

  | Text that is read | | 1.3.1 | 1.3.2 |
  |---|---|---:|---:|
  | 31,000 tokens | longest pause of the replies | 0.77 to 0.94 s | 0.34 s |
  | | each reply writes | 6.2 tok/s | 8.6 tok/s |
  | | the text is read in | 13 s | 14.5 s |
  | 114,000 tokens (one run each) | longest pause of the replies | 1.21 s | 0.39 s |
  | | each reply writes | 4.4 tok/s | 8.1 tok/s |
  | | the text is read in | 60 s | 70 s |

  So the long text takes 12 to 18% longer while others write. A text that is read alone takes as long as before, and all replies are the same.
- A reply that is asked for again is written as fast as the first one. Before, 100 tokens about a document of 2,000 tokens took about 0.5
  seconds longer, and 300 tokens about 1.4 seconds longer. The next answer in a chat that goes on, 100 tokens long, took 2.0 seconds instead
  of 2.1. This holds while the chat is still in the GPU's memory. In four chats side by side, with five questions each, the last two answers
  were written 15 to 20% faster than before and the first three as fast (within 2%), with 16,000 tokens in each chat and with 64,000; in
  return a reply can pause for about 0.4 seconds instead of 0.2 while the questions of the other chats are read.
- A video is ready sooner and takes less memory (one run each). A clip of one minute in full HD: 49 seconds to the first word instead of 54. A clip of 64
  seconds in 4K: 54.1 seconds instead of 67.5, and Emerald's memory grew by 0.8 GiB instead of 3.6. The answers are the same, and so was the
  limit on long clips, which went with 1.4.0.
- With a context of 1M, the same question at temperature 0 could get another answer when it was asked again. In our test this happened to
  two of six questions, and now to none. The first answers are the same as before.
- After writing out a tool call inside its thinking, the model can no longer add another tag directly behind it. This closes a way for a
  reply to repeat closing tags and never reach its answer. Basalt's users reported such replies; we never saw one ourselves.

**Mistral 5 Nano and Qwen4**
- Mistral 5: 286 MiB of GPU memory that was lost to rounding now holds experts, 3 to 4 more of 512 in each layer. The answers and the
  speed are the same ([memory](docs/models/mistral5.md)).
- Mistral 5 with `logprobs` and a required tool call: each token's score is listed with its own call (tested with a small program in the model's place).
- Qwen4: stray closing tags at the end of an answer are also left out when they come with Windows line ends.
- When Emerald's window is closed while Qwen4 is waiting on slow or busy storage, its work on the GPU ends at once instead of waiting for
  the host to finish. On an idle NVMe drive on our laptop (driver 621.24), Windows already freed the GPU in about 2 seconds; in a test
  that artificially slowed SSD reads to 20 ms per call to simulate busy storage, closing the window freed the GPU in about 2 seconds
  instead of 7 (two runs each).

**Documents** ([documents](docs/configuration/documents.md))
- Word, Excel and PowerPoint files saved as "Strict Open XML" are read. Before, they arrived empty without a message.
- Word paragraphs with their own tab stops no longer begin with stray tabs, and Japanese reading hints in Excel cells no longer follow the word.
- An Office file from which no text can be read now says so in its place.

**Web page and APIs**
- The settings dialog opened from another device explains in the page's language why it shows nothing. The model menu shows long names in full.
- "Clear saved chats" pressed again while the first one still waits reports its own figures (tested with a small program in the model's place).
- A full disk while a picture or video is read is answered in plain words (status 507). Before, the connection closed without an answer, or
  the answer named the server's temp folder. The part already written is removed at once. (Tested with a made-up error, not with a full drive.)
- Errors of `/v1/messages` have the form Anthropic's programs expect, with `"type": "error"`. A request nested too deeply is answered in the
  form of the API that was called.
- `/v1/responses` keeps the arguments of tools that bring them as `inputSchema`, the way MCP writes them.

**A report about your laptop:** `basalt.exe doctor --report` prints the laptop, the GPU's share of the memory, RAM, page file and driver, the memory
settings of each model, the engine's plan of a start, and where the experts lay at the last one. It loads no model, and the server can
go on running ([the page about it](docs/configuration/doctor-report.md)).

**From Basalt** come eighteen commits of these changes. The [release notes of 1.4.0](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.4.0) name each one and its author.

### Repairs (1.3.1)

The repairs of 1.3.1 are part of 1.3.2 and 1.4.0. This is what a user of 1.3.0 no longer meets. How often these faults happened
to people was not measured. The [known issues](docs/known-issues.md) have what is left of them.

**Chats and the web page**
- A message that fails before any reply, for example because it is too long, is left out of what is sent from then on, and its text goes
  back into the field. A line of thousands of `>` is shown as plain text and no longer empties the chat.
- Half of an emoji, which programs leave when they cut a text by its length, is read as the replacement character. Thousands of opening
  brackets in a message no longer close the connection without an answer.
- Several open tabs of the page no longer block each other: a hidden tab lets go of its connections after three seconds.
- After a crash of the engine with several requests under way, the whole server could stand still until it was restarted. It goes on now,
  and a request from before the crash can no longer stop or mix up a new one.

**Tool calls**
- Qwen4 and Cascade-3: a call in which the model left out a tag has the same arguments streamed and in one piece, and more often the right ones.
  Of 6,000 made-up calls with one tag line missing, 3,701 now give what was meant, 581 before. In 1,388 a tag line
  [still stands in the text](docs/known-issues.md#tool-tags-in-files).
- Qwen4 now and then writes the first tag of a call twice, mostly when it says a sentence before the call. A streamed reply of 1.3.0 then held
  the call and also its raw tags as text, and ended with `stop` in place of `tool_calls`, so that a program could take it for finished: in 7 of
  our 90 questions about the weather. The call is read as one now, on Cascade-3 too.
- A broken call no longer ends in an empty reply: when a second try brings nothing either, you get what the model wrote first. A turn of
  Qwen4 or Cascade-3 that ends while the model still thinks, behind a call it broke off, gets its answer too.
- Five or six required fields can be written in any order. In a test that asks for another order on purpose, 9 of 15 calls of Mistral 5 and
  Qwen4 ran on to the token limit before, and none now. [Seven or more](docs/known-issues.md#seven-required) still keep the listed order.
- Cascade-3: a call that the model writes out while it thinks and then drops is no longer sent. We never saw the real model do this in
  368 replies; it was tested with made-up ones.

**Thinking**
- Muse: when the model starts to think again after a limit had stopped it, it gets a small share of the room that is left, and then the
  answer comes. Before, the reply could end without one.
- Mistral 5: an answer that quotes `[THINK]` or `[/THINK]` stays whole.
- Qwen4: a request with a `thinking_temperature` no longer changes the replies beside it. Of 8 replies at temperature 0 beside such a request,
  8 are now the text that each gives alone, and 3 were before.

**Memory and several requests**
- Mistral 5: with another program holding 2.5 GB of GPU memory, one of two replies stood still for 28 s, and one beside a long prompt broke
  off. Now all are written to the end. In our test (one run each) the two side by side paused for 0.3 s at most, and the one beside the long
  prompt stood still once for 7.6 s. A long prompt that is read at the same time takes longer.
- On all models a running reply that needs more memory while a prompt is read waits and no longer ends with an error, and a stopped reply
  ends at once (tested with a small program in the model's place).
- A streamed request that waits for its turn or for memory hears something about every ten seconds. While pictures are read it still heard
  nothing; that came with 1.4.0. Clearing the saved chats during a long read answers after about
  ten seconds with `202` and `"status": "queued"`.
- Mistral 5: after a change of `kv` between `fp8` and `int8`, a saved chat is read again and no longer read in the wrong number format.
- When Windows refuses memory once, a long prompt that needs some is refused by itself in more cases than before, and Mistral 5 goes on
  reading its experts from the SSD. We gave small test programs 0 KB to 40 MB of memory: the code of 1.3.0 crashed in 17 of these runs,
  and none crashes now. A refusal inside a reply's own work, or when nothing at all is left, [still ends the
  engine](docs/known-issues.md#memory-limit).
- When another program fills the GPU at the wrong moment, Muse, Mistral 5 and Cascade-3 go on without the memory that only makes them
  faster. The text stays the same. Writing was 0 to 9% slower meanwhile with Muse and up to a third slower with Cascade-3 (simulated
  refusals, single runs). [Qwen4 with several requests](docs/known-issues.md#full-gpu) is not covered.
- Muse with the 1M context saves its chats like every other model. One of 656,000 tokens, which took 15 minutes to read, went on 9 s after
  the next question, the start of the model included. It needs [enough free RAM](docs/known-issues.md#long-chat-save), and up to 16 GiB on
  the disk. On laptops with a large GPU share or much RAM the same was repaired for Qwen4, tested with
  small programs only; we have no such laptop.
- Idle chats that together were larger than the disk cache pushed each other out of it and were written again, in turn, until the next
  request. In a test with little free RAM 1.3.0 wrote two chats 36 times, 17.9 GiB. Each is written once after its turn now, and the
  chat used last stays, also when the model is unloaded. A chat whose checkpoint had found no memory was written again and again too.
- Two Emerald servers that share a folder of saved chats no longer disturb each other. A test with two programs gave 3 damaged chats
  in 895 loads before, and none in 1,276 now.

**Access without an API key**
- Only a browser or program on this computer can read the log, the recent requests and the settings. Another website that is open in your
  browser cannot take up the live view of this computer ([who sees what](docs/console.md#who-sees-what-without-an-api-key)).
- Another device can no longer pause the server, load or unload models, clear the request list or the saved chats, change the prices or
  reset the totals: it gets `403`. It can still use the models, and a request for another model still loads it. To let it control the server as in 1.3.0, set `"network-control": true`
  under `"server"`, on the web page's settings (the cogwheel, on the computer Emerald runs on) or in `basalt_config.json`, then stop and
  start Emerald. With an API key the setting changes nothing.
- The settings page takes no new path on another computer (`\\server\share`), and Emerald no longer looks for a proposed model there.
- The live figures, which other devices can still read (`/metrics`), no longer name the tool that a reply is calling.

**Pictures and documents** ([documents](docs/configuration/documents.md))
- Qwen4 reads a picture with a transparent background as on white paper, as Muse and Mistral 5 did already.
- Excel dates and times, line breaks on slides, fixed hyphens and formulas in Word files reach the model.
- Scanned PDF pages arrive upright, very large ones are made smaller, and what cannot be read is named. 20 pages of lossless color need
  78 MiB of memory while they are read, and 576 before.
- Very long scans are encoded in groups, each with a time limit of its own. Before, all pages had five minutes together, and past them the
  server ended the engine with the chats it held in memory. A document that cannot fit the context is refused early, after eight pages at
  the latest when all have one size.
- Stop Emerald, the next start and the uninstaller delete the encoded pictures in the temp folder. Those of 1.3.0 and older go once
  nothing was written to them for three days.

**Installer** (tested with stand-ins for the engine and the network, not on a real hotel or company network)
- If the old version started with Windows, the new one in another folder takes that over. Before, the old one went on starting at sign-in
  while the installer said that Emerald does not start with Windows.
- The uninstaller names its folder in every question and leaves the shortcuts of an Emerald in another folder.
- Stop Emerald no longer ends with a red error. In about half of our stops it did, although it had stopped the server.
- A sign-in page of a hotel or guest network no longer spoils a download that is half done.
- Unzipped over a folder of 1.2.0, the installer asks once whether an idle model may be unloaded.
- An `ALL_PROXY` or `HTTP_PROXY` it cannot use no longer switches off the sign-in at a good `HTTPS_PROXY`. When a certificate is not trusted,
  the message names the site.
- `-Link` also links packs from a folder with `[ ]` in its name. Before, it copied them, up to 59 GB.
- `basalt.exe doctor` warns when the server's Python is one for x64, which Windows emulates.

**Benchmark:** `basalt-bench --config` runs with the shipped settings for one model and leaves your saved chats alone. The table it prints
names the Emerald version. The download contains [`BENCHMARKS.md`](BENCHMARKS.md).

**From Basalt** come eleven fixes that were taken over at the start, and the base of eleven more: the retry after a broken call, Muse's second round of
thinking, earlier thinking that is sent as `reasoning`, requests after a crash (three), the number format of saved chats, the chat page that stays where you scroll, chats that find no room on a
full GPU, Mistral 5's drafts there, and servers that share a folder of saved chats. The [release notes of 1.4.0](https://github.com/BenGoldfeder17/Emerald/releases/tag/v1.4.0) name their authors.

### Known issues worked off (1.3.0)

Figures marked "during development" come from the builds of the single changes, not from the release.

**From Basalt, whose state of 24 December 2026 this version takes over**
- Regular text: where the rows of a list or table follow a pattern, also with numbers that count up, the engine proposes the next rows and the
  model checks them, up to 64 tokens a pass for a request running alone. Emerald weighs these series against copies from the text and takes what
  promises more. The text stays the same ([figures](#speed-on-the-n1x)).
- Several chats that start with the same document share its memory on the GPU, and requests with the same long start that arrive together
  read it once.
- Muse and Mistral 5 read and write with new kernels of Basalt's.
- More of a document reaches the model: filled-in form fields of a PDF, text boxes and tables inside tables of a Word file, empty cells
  of an Excel file ([documents](docs/configuration/documents.md)). A video shows the picture that was on the screen at each moment.
- The web page has an editor for `basalt_config.json`, and its assistant Salty can suggest a change. Nothing is written until you press
  Save, the file from before is kept, and the change takes effect at the next start. Without an API key only a browser on this computer may do it
  ([console](docs/console.md#the-config-editor)).
- With `tool_choice: "none"` the tools stay in the prompt, followed by "Do not call tools on this turn. Answer directly.", so that the chat
  before it is not read again.

**Mistral 5 Nano**
- Experts that are not in GPU memory are read from the SSD directly into page-locked memory, neighbours as one read, and a
  prompt of up to 4,096 tokens reads only the experts it needs. System prompt, pictures and question share one pass. The times
  are in the [table above](#speed-on-the-n1x). A question about a document that was read before starts after 0.6 to 1.2 s
  when it is short (under 64 tokens); a longer one took about 3 s during development.
- The GPU computes the experts that lie in Windows' memory, so writing takes 2 to 3 CPU cores instead of about 14, and an
  expert that changes its place no longer changes the text. A chat that is continued, or a second question about a document, can
  still be worded differently than a read from the start ([details](docs/known-issues.md#mistral5-repeat)).
- Other replies go on writing while a prompt is read: beside a 62,020-token prompt the longest pause of two replies was 0.7
  to 0.8 s, and 10.1 before this change; that prompt's own answer began after 44 to 54 s (during development).
- While Mistral 5 writes, the GPU memory that a prompt would need holds experts that otherwise come from the SSD, and an expert is no longer
  kept twice. Much of the gain in writing speed [against 1.2.0](#speed-on-the-n1x) comes from this. A prompt, a picture or a growing chat gets the memory back, and so do other
  programs; a minute after the last request it is free again. In 13 of 13 test requests the text was the same as in a build without this.
- What it costs: from about 16,000 new tokens on the first word came 1 to 3% later than in a build without it, still sooner than with 1.2.0. A program that takes 4.5 GB of GPU
  memory within a minute of the last request pushed about 1.8 GiB into Windows' RAM until that program ended, and one time 3 s passed inside a
  request until the memory was free. In the same test, with another program holding 6,500 MiB of the GPU's memory, Mistral 5 answered three requests that the build
  without this refused.
- A tool call is sent when it is complete and its arguments are valid; 1.2.0 sent the arguments while they were written.

**Qwen4-35B-A3B**
- The last step of every token, the output head, is read through a small copy first (2 bits a weight, 131 MB of GPU memory and 4 MB of buffers).
  Only the few words that can still win are then calculated exactly. During development, against the same build without the copy, ordinary
  text came about a tenth faster, returned files 3 to 4%, and four different requests at once 3 to 5% (single runs). The text was the same in every comparison. How far the copy can be
  off was measured, not proven ([precision](docs/precision/qwen4-35b-a3b.md#the-output-heads-2-bit-copy)).
- A new chat about the same document goes on from a state saved near the end of the first message. This works for messages of
  2,048 tokens or more, when the first question after the document was shorter than about 2,000 tokens (about 240 in a message
  under 8,192). Since 1.4.0 it may have about 240 tokens, about 2,000 in a message of 4,096 tokens or more, and about 8,000 in one of 32,768 or more.
- The lookup table is read into GPU memory that is free, and gives it back when a conversation, a prompt or another program
  needs it, and after five minutes without a request. The 1M preset does not do this.
- A long read lets other replies write between two layers: the longest silence was 0.4 s instead of 1.1 to 1.7. In exchange a
  prompt of about 12,000 tokens starts its answer 0.35 s later while others write (during development).
- What one request copied no longer sets the speed of the next: a file rewrite right after a request whose copies kept breaking
  ran at 873 to 922 tok/s instead of 763 to 829 (during development).
- 1.2 GiB less of Windows' RAM is locked for reading and drafting.

**Muse Glimmer 1.5**
- `none` turns thinking off: 36 of 36 short questions right, with 88 tokens instead of 2,403. For problems with several steps
  ask for `low` ([why](docs/known-issues.md#muse-off)).
- The server gives the text of the command line: 11 of 11 chat prompts, against 2 of 11 in 1.2.0. So its replies differ from
  1.2.0's.
- Long documents are read faster (66,345 tokens in 24.0 s instead of 31.6), and `<|`, `<image>` and `<video>` in your text
  arrive as written.

**Cascade-3**
- A small helper model proposes up to seven tokens at a time, and Cascade-3 checks them, so the text stays the same. Against the same build without
  it, two runs each: new code at 128 to 129 tok/s instead of 86 to 87, an essay at 83 to 85 instead of 77, a conversation at 93 to 97 instead of
  83, and a tool call of 55 to 63 tokens in 0.53 to 0.56 s instead of 0.81 to 0.95. Slightly slower are returned Python files (3 to 5%, C++ files about level),
  questions about a document (90 to 93 instead of 93) and four different requests at once (117 to 119 instead of 120 together): while several
  run, the helper proposes nothing ([table](docs/models/nemotronh.md#drafter)).
- The helper is by [leventct](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2). The
  installer fetches it from there and adds it to the model's file, also to one that is already installed (2.4 GB free). A pack that another folder shares by a hard
  link is copied first and never changed there (22.1 GB free). It takes about 0.7 GiB of GPU memory. If the download or the step fails, Cascade-3 works without it and
  the next run goes on. After an update in place Emerald 1.3.0 still finds the chats 1.2.0 saved; if you go back, 1.2.0 runs with the extended pack
  but reads its old Cascade-3 chats again.
- While one request returns a file, short replies beside it finish sooner, and the file takes about twice as long
  ([figures](docs/models/nemotronh.md)). The rule holds for the other models too.
- Accuracy is now measured on texts of up to 16,384 tokens: the same top token as NVIDIA's BF16 model at 100.0% of positions in
  edited files, 88.9% in an essay, 98 to 99.9% in code, a table and JSON, 90.7% in program files and 82.7% in prose
  ([table](docs/models/nemotronh.md#quality)). The essay, code, table and JSON were written by the converted model itself, which
  flatters it.
- With tools and `max_tokens` below 128 a short ready-made thought replaces its own, so that the call still fits.

**Server, all models**
- A limit on thinking falls on its own token. On Cascade-3, 0 of 45 repeats of a request differed, against 11 of 45 in 1.2.0.
- A `json_schema` format is shown to Muse, Qwen4 and Cascade-3, so units and formats described in it count. Of 50
  test values, right before and now: Qwen4 10 and 50, Cascade-3 6 and 48, Muse 7 and 50.
- A system message in the middle of a chat keeps its role. `"properties": {}` in a schema allows any keys. A tool call cut by
  `max_tokens` is no longer sent as text or as a whole call. An earlier picture, video or document that can no longer be read is left
  out with a note.
- A long chat with a short new message is answered before a new long prompt. A reply paused for a read of more than five minutes no
  longer ends the engine. A saved conversation is no longer thrown away because GPU memory is full.
- With two models in use, a few short requests for the loaded one go first, so that not every request costs a change.
- RAM for restart points and for reading pictures is taken when it is first needed: after a start Windows has about 2.3 GiB more
  than with 1.2.0 on Qwen4, 2.7 on its abliterated variant, 1.2 on Cascade-3 and 0.7 on Muse. On Mistral 5 the runs differed too much to say.
  In exchange the first picture after a start takes 0.3 s longer on Qwen4 and 0.6 s on Muse.
- When Windows refuses memory for a saved conversation or a picture, Emerald goes on without it.

**Installer:** the checks and options in the [quick start](#quick-start-prebuilt-140), sign-in to a proxy, Windows'
certificates, a choice of settings by GPU share and RAM, and a run that was cut off goes on with your choices.

**Removed:** `relaxed-drafting` and `dump-final-r`, which nothing in the engine read. A configuration that still has them
starts, with a warning. So does one with `control-vector` or `cvec` settings, which Basalt replaced by [adapters](docs/configuration/adapters.md).

### Multi-model installer, DeskDive, and new engines (1.2.0)

- **Rebased onto Basalt `0.10.0`** (`d59294d97`, 2026-12-19) with four engines. Several models can share one server, one loaded at a time: a request loads the model
  it names, and the `home-model` comes back when another one has been idle for a minute or did not load.
- **Muse Glimmer 1.5 30B (`museglimmer`):** the drafter's windows share the reads of the conversation they start from (a 16-row
  window at 200,000 tokens takes 97 ms instead of 123 to 130), narrower windows at depth, tail checkpoints, so another question
  about the same document reads only the question and at most about 2,000 tokens before it, tool calls streamed argument by argument (and a truncated call no longer
  completed with made-up quotes), and `--prompt-a16`, which reads prompts as Meta's recipe does
  ([measurements](docs/models/museglimmer.md#arithmetic)).
- **Mistral 5 Nano Preview (`mistral5`):** the expert cache sized for the N1X's GPU share, a bounded RAM tier, experts kept on the
  card by how often they are used, drafting that no longer waits for the expert cache, 16-row copy windows, `--gpu-wait lazy`, image input, and the
  state kept shortly before a prompt's end (`prompt-cache-tail`), so that a second question about a document does not read it again.
- **Nemotron-Labs Cascade-3 30B A3B (`nemotronh`):** a new engine for this hybrid of Mamba-2, MoE and attention without positions,
  and the BF16-to-NVFP4 converter (`tools/convert/checkpoint_nemotronh.py`). Text the
  conversation already holds is copied in windows of up to 64 tokens for a request running alone and 16 a request while several run,
  with the same output: a file returned with three edits at 523 to 676 tok/s instead of 77 (four at once: 541 to 604 together
  instead of 154), new code at 87-98 instead of 78. `gpu-wait lazy` takes
  0.36 to 0.38 of a CPU core instead of 1.08. With thinking off the model answers for its tools instead of
  calling them, so the server keeps thinking on for a request that offers tools.
- **`--ple-file auto` (Qwen4's n-gram table on the SSD):** the first start copies the 11.5 GB table once to `<model>.ngram`, and
  reads of it bypass the Windows file cache. Measured when it was added (2026-12-19, first-sight prompts of 13,000 to 15,000 tokens,
  mean of two runs): prose **4,350 to 5,825 tok/s (+34%)**, code **5,094 to 6,180 (+21%)**, decode +4 to 5%, the same text in 18
  of 18. It needs 15.8 GB free at the first start (the copy, and 4 GiB that stay free); without the room the engine reads the table the slower way.
- **1M context:** `"spec": 64` in Qwen4's 1M preset (a file rewrite at 687 to 727 tok/s instead of 354 to 359, the same text), and
  Muse's 1M preset keeps `int8` K/V and reads prompts in A16, which is closer to the model than `nvfp4` and slower to read
  (899,809 tokens in 2,094 s).
- **`basalt config check`** reads the head of each model file: a missing or cut-off pack, a damaged header, a setting or a K/V format
  the model does not take, image input for a model without an encoder, and two models that would keep their conversations in one folder are
  errors before a start. The weights are not checked.
- **Fixes:** the `json_schema` regression that came after 0.8.0 (multi-byte tokens such as `{"` were split), a lookup handle leak
  across session restarts, Mistral 5's `expert_used_count` flag, a model name spelled in another case (now found) or not known
  (answered by the home model, and said once in the server's window), and `tools/sync_benchmarks.py`.

### 64-row windows, table placement and fixes (1.1.0)

**Wider lookup windows.** `"spec": 64` in the config's `engine` section (any value above 32) lets one verify pass accept
up to 64 tokens the conversation already holds; `"spec": 32` still gives 32 rows, and the default is unchanged. A request
that runs alone on a server for several requests now takes that full window (in 1.0.0 only `max-running` 1 did); while
two or more run, each has 16 rows as before. Two engine changes carry it:

- The GDN layers' recurrence past 16 rows runs 8 rows at a time. On the N1X's 48 SMs the kernel 1.0.0 used for 17 to 32
  rows fitted one block an SM (255 registers a thread and 52 KB of shared memory), so a layer's 128 blocks ran in three
  waves; the chunked kernel fits four an SM and gives the same bits. That alone took a 32-row pass from 46.0 to 43.4 ms.
- The commit of a window's accepted rows replays them 32 at a time, so 64 rows need no more registers than 32.

Measured on the N1X on 2026-12-19 (36.5 GiB GPU share, the shipped config with `max-running` 4, where 1.1.0 leaves the
n-gram table on the SSD; temperature 0, one request at a time, two runs each, decode tok/s):

| | default | `"spec": 32` | `"spec": 64` |
|---|---:|---:|---:|
| Return a ~200-line file with three one-line edits (Python, C++) | 346–355 | 620–647 | **823–874** |
| Tokens per verify pass on those | 7.8–7.9 | 26.9–28.8 | 45.1–50.1 |
| New code with nothing to copy | 199–203 | 199–204 | 196–204 |
| GPU memory after load, four conversations of 65,536 tokens | 32,702 MiB | 32,876 MiB | 32,914 MiB |

- **Same output.** The rewrites came back as exactly the edited file at every setting. `tools/greedy_identity.py` against
  the 1.0.0 download's binary gives identical tokens at the default, `--spec 32` and `--spec 64`, on the bench fixtures and
  on copy-heavy prompts, and so does its `--slots` mode; `tools/batch_identity.py` at 2, 4 and 8 slots is identical at all
  three settings, every token equal to 1.0.0's. Through the API, greedy, seeded-sampling, JSON-schema and tool-call
  requests return the 1.0.0 text at `"spec"` 8, 16, 32 and 64, alone, four at once and with staggered starts.
- **Limits.** Above 32 rows a window runs at 40, 48, 56 or 64 rows (the engine holds a graph for each of those; a
  shorter draft is trimmed to the count below and the rest go in the next window). While experts are out of GPU
  memory, and with the experimental looped adapter, a window keeps to 32 rows. `"spec": 64` takes 38 MiB more GPU
  memory after load than `"spec": 32`.

**Where the n-gram table lives.** With `--ple-io auto` (the default) 1.0.0 put the 10.7 GiB n-gram table in GPU memory
whenever it fitted beside the experts. On a 64 GB laptop with the shipped config that left 3.7 GiB for four conversations
that can take 12.6 GiB: past roughly 350,000 to 385,000 tokens held at once, experts left the card for RAM, and where RAM was short
requests stalled or were refused ("RAM low"). 1.1.0 decides at the start: the table goes to GPU memory only where the
conversations the config allows (`max-context` times `max-running`), at their ceiling, still leave every expert a place on
the card or in the RAM above `ram-reserve-mib`. Otherwise it stays on the SSD and the log says why
(`auto --ple-io: the 10.7 GiB n-gram table stays on the SSD. ...`). Measured on the N1X, shipped config:

| | table in GPU memory (`"ple-io": "vram"`) | on the SSD (1.1.0's choice here) |
|---|---:|---:|
| GPU memory after load | 32,724 MiB | 21,654 MiB |
| Three 193,468-token conversations held, a follow-up in each and a code request, all at once | 14.6 s; 2,359 of the 10,240 experts moved to RAM and the code request's text changed | 5.6 s; every expert on the card, the text unchanged |
| Rewrite of a ~200-line file, `"spec": 32` (Python / C++) | 622.8 / 636.1 | 614.8 / 632.6 (-1.3% / -0.6%) |
| New code with nothing to copy | 211.2 | 202.1 (-4.3%: -7% the first time a text is seen, -1% after) |
| Nibbler's 15 writing tests at temperature 0, mean (same text in all 15) | 277.9 (2026-12-18, the build before) | 273.7 (-1.5%: new code and think-then-code 6 to 8% slower, writing tests 3 to 5%, rewrites and edits level) |
| `basalt-bench` `conv` / `struct` / `prose` / `pp16384`, first repetition (the text's rows not read yet) | 138.8 / 306.0 / 102.6 / 7,811 | 127.1 / 295.6 / 92.3 / 6,165 (-8% / -3% / -10% / -21%) |
| The same, warm repetitions | 137.8 / 303.4 / 104.7 / 7,922 | 137.1 / 302.9 / 103.8 / 8,111 (within 1%; the read +2%) |

In 1.1.0 and 1.2.0 the cost was on text the engine had not seen in this run: its first pass decodes up to 10% slower and a new prompt
read up to 21% slower, until the rows it uses are in the row cache; after that, and on rewrites, the two were level.
Since 1.3.0 the table is also read into GPU memory that nobody uses and given back when it is wanted: during development the first word of a new
7,929-token document came after 1.10 to 1.12 s instead of 1.28 to 1.36, with the same text, and three conversations of 193,000 tokens answered
together with a code request in 5.9 s (1.2.0: 5.8 s).
A machine with the RAM or the GPU share to hold both is not touched, and neither is a start whose conversations fit
beside the table (four of 65,536 tokens: the table goes to GPU memory as before). `"ple-io": "vram"` keeps the table in
GPU memory whatever the conversations may take, and `"ple-io": "direct"` keeps it on the SSD and out of the free GPU memory.

**Fixes.**

- **Two engine exits in 1.0.0 with `"spec"` above 8 on a server for several requests.** A follow-up of 17 or more new
  tokens read while another request ran, at `"spec"` above 16, stopped the engine ("a batch segment's slot is out of range
  ..."); and a window of more than 8 rows that kept 8 or fewer on a slot that had not warmed stopped it with "commit
  launch: invalid argument". Both are fixed.
- **A follow-up that repeated its conversation's previous answer** under `--drift-guard` (opt-in, lossy). The guard
  weighed a draft that prompt lookup had copied from the previous answer as if the model had nearly chosen it, kept it
  against the model's own pick, and the exact continuation then copied the rest: 5 of 60 follow-ups repeated the first
  answer word for word on the build before the fix (the guard's code as in 1.0.0), 0 of 60 after it and 0 of 24 with the
  guard off. The guard now weighs only
  the drafter's own predictions.
- **Long idle conversations.** A conversation sent again from an earlier point now stays in its own slot instead of being
  built a second time, and an idle conversation gives way to a tier (or is dropped where no tier keeps it) before experts
  are pushed into RAM that is not there. The start warns when the conversations at full context will not fit beside the
  expert cache.
- **`tools/sync_benchmarks.py`** cuts table cells only at spaces and with wider caps.

**Presets.** `basalt_config.long-context.json` (in the download) serves four conversations of 1,048,576 tokens with
`"kv": "nvfp4"`, the table on the SSD and a 32 GiB disk tier: a 949,417-token conversation read in 204 s, sent again
answers in under a second, and short requests beside it keep their speed and text. The price of `nvfp4` against `int8` K/V
is in [the precision page](docs/precision/qwen4-35b-a3b.md). `basalt_config.128gb.json` (in the download since 1.2.0) is for a
128 GB machine. It was loaded and given short requests on a 64 GB laptop, not run on a 128 GB one. From a GPU share of 60 GB on, `-Context 1m`
in the installer writes the same context, K/V format, number of conversations and disk cache for Qwen4.

### Wide lookup windows for rewrites (1.0.0 build of 2026-12-17)

When a reply repeats text the conversation already holds (a file returned with a few edits, a quoted document, an echoed
tool result), prompt lookup drafts the repeated tokens and one verify pass accepts a whole window of them. In the first
1.0.0 build (2026-12-16, commit `23234c20`) that window was 8 tokens. The 1.0.0 build of 2026-12-17 carries two Basalt
changes on Emerald's `v0.8.0` base that widen it: the lookup reads on
from the position it found (Basalt `#2682`, merged upstream after `v0.8.0`) and the Qwen4-35B-A3B verify window takes up to
32 rows (Basalt `#2448`, under review upstream when it was carried here). Both are Basalt's work.

It is opt-in: set `"spec": 32` in the config's `engine` section (`--spec 32`). Without it the windows, the text and the
speeds are the first build's. The 1.0.0 download was replaced with this build on 2026-12-17: a zip downloaded before that
(SHA-256 `cf7932ef...`) is the first build and does not have it, so download it again.

Measured on the N1X on 2026-12-17 (36.5 GiB GPU share, the shipped config, temperature 0, two runs each, decode tok/s):

| | First build (12-16) | This build, default | `"spec": 32`, `max-running` 4 | `"spec": 32`, `max-running` 1 |
|---|---:|---:|---:|---:|
| Return a ~200-line file with three one-line edits (Python, C++) | 334–340 | 345–355 | 462–476 | **584–603** |
| Tokens per verify pass on those | 7.8–7.9 | 7.8–7.9 | 15.0–15.5 | 27.3–29.0 |
| Four such rewrites at once, all tokens | 714–752 | 737–824 | **1,082–1,252** | – |
| New code with nothing to copy | 200–206 | 205–218 | 206–218 | 201–209 |

- **Same output.** Every configuration returned the text it returns with drafting off (`"spec": 0`), and the rewrites came
  back as exactly the edited file. Checked with `tools/greedy_identity.py` against the first build's binary and with `--slots`,
  `tools/batch_identity.py` at 2, 4 and 8 slots on the bench fixtures and on copy-heavy prompts (default and `--spec 32`;
  `--spec 0` at 2 and 4), and through the API with greedy, seeded-sampling, JSON-schema and tool-call requests, alone and
  four at once.
- **Nothing lost at the default.** `basalt-bench -t conv,struct,prose -p 16384 --seed 42 -r 3`, alternating the first build
  and this one (B A A B, warm repetitions, the first build's figure first): `conv` 137.5 against 137.7 tok/s, `struct` 306.3 against 305.5, `prose` 104.4 against
  104.6, `pp16384` 7,841 against 7,851, all within 0.3%. With `--spec 32` those three
  fixtures, which copy little, measure the same (138.4, 308.8 and 106.0 on a one-request server).
- **What a pass costs.** About 15 ms for one row, 22 ms for 8, 33 ms for 16 and 50 ms for 32 on this chip: a 32-row pass
  costs a little over twice an 8-row pass and can accept four times the tokens.
- **Limits of that build** (1.1.0 lifts the first: a request running alone takes the full window on any server). A server for two or more requests (`max-running` 2 or more) gives each request windows of 16 rows; only
  `max-running` 1 takes 32. The engine keeps the wide window only while every expert stays in GPU memory. At the default
  the shared window keeps the first build's buffers (223 MiB at four slots; `"spec": 32` there takes 365 MiB), but this
  build still leaves about 0.24 GiB less GPU memory free than the first (4,444 to 4,451 against 4,684 to 4,689 MiB after a four-slot
  `basalt-bench` start). Three 193k-token conversations held at once sit at the edge of the engine's RAM guard on this
  laptop: the first build refused the follow-ups in one run and answered them in 76 s in another, and this build answered
  them in 8.5 s in its one run, which is too few runs to rank them.

### Engine work on top of Basalt 0.8.0 (1.0.0)

In **1.0.0**, Emerald ships **Qwen4-35B-A3B** only (`-DBASALT_MODELS=qwen4exp`), rebases onto **Basalt `v0.8.0`** (`bb70ebec`, 2026-12-15) — adopting upstream's 808 commits since `v0.7.2` including `basalt doctor`, `basalt config check`, `--kv-pool` (`on|full|N`), `--gpu-plan` memory planning, static CUDA runtime with lazy cuBLAS loading, single-source `data/flags.toml`, `pyproject.toml`/`uv.lock`, upstream's compact integrated-GPU NVFP4 bulk MoE tiles (`#2324`), exact int8 LM head screening (`#2417`), and fused `hc_fp8_mix` Q8_1 up kernel (`#2225`) — and adds verified post-`v0.8.0` Windows & Blackwell improvements alongside Emerald's N1X stack:
- **Windows iGPU stability & UX:** Windows integrated-GPU `StayAwake` (`#2320`, keeps system and display awake while serving), Windows working-set soft-max fix (`#2906`, avoids trimming resident pages on first conversation-cache lock), `mid_chain` plain-load staging (`#2230`), and wide-window BF16/Q8 `window_gemm k8` 4-column warp split (`#2760`).
- **Unified-memory elastic-KV RAM trim:** skips pinning a duplicate page-locked elastic-KV RAM expert complement upfront on Windows paging iGPUs when all experts and prompt buffers already live in VRAM (cuts `4×262K int8` cold start from **21.50 s → 16.62 s (-22.7%)** and returns **5.52 GiB** of locked RAM to Windows; disableable via `--exp trim_elastic_ram=0`).
- **Blackwell prefill wins (`sm_121a`, 48 SMs):** warpgroup `setmaxnreg` zero-spill `i8_gemm` (`#2646`), `gdn_prompt` streaming loads & low-SM stripe scheduling (`#2649`), `moe_fp4_tma` 16-byte streaming epilogue (`#2650`), thin BF16 GEMM dispatch (`#2653`), and removing sparse MoE `.L2::256B` prefetch in `src/prefill/moe_fp4_common.cuh` (**+2.5%** Qwen4-35B-A3B 16K prefill).
- **`--gpu-wait` (`auto|spin|yield|block|lazy`):** registered in `data/flags.toml` and wired across Qwen4-35B-A3B solo/batch verify, DFlash 2, and DMTP.
- **`--embedding-gpu` (Qwen4-35B-A3B via [PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5)):** keeps the 515 MiB token embedding in VRAM instead of pinned RAM, with `--gpu-plan` VRAM/RAM accounting.
- **Auto VRAM-resident PLE n-gram table (`--ple-io auto|vram`) & all-resident RAM skip:** places the 10.73 GiB `IQ4_NL` PLE table in VRAM when >=12.5 GiB remains after loading experts, skips redundant RAM expert copies when every expert fits in VRAM, accounts for VRAM PLE in `--gpu-plan`, and pads bucketed batch-graph PLE indices safely on `v0.8.0`.
- **48-SM N1X tuning & opt-in bandwidth flags:** `<80`-SM 4,096-token startup warm-up cap, 48-SM `mid_chain` QKV-first split, `N=2048` QSA early PDL, DFlash 2 solo graph capture, Windows NTSTATUS child exit codes (preserving `STATUS_DLL_NOT_FOUND` loader diagnostics), Windows integrated-GPU `basalt-bench --community` + `basalt-device` packaging, experimental `--loop-adapter` / `--loop-passes`, and opt-in default-off `--route-coprune` (`#2246`) and `--drift-guard` (`#2262`).
- **Wide lookup windows for rewrites (build of 2026-12-17):** Basalt `#2682` (the lookup reads on from the position it found) and `#2448` (the Qwen4-35B-A3B verify window takes up to 32 rows), with a slot's share of the batch window following `--spec` so the default start keeps its buffers; opt-in `"spec": 32` ([measurements](#wide-lookup-windows-for-rewrites-100-build-of-2026-12-17)).

### Engine work on top of Basalt 0.7.2 (0.5.67)

In 0.5.67 Emerald rebased onto Basalt `v0.7.2` / `main` (`fcc315e7`, incorporating [PR #4](https://github.com/BenGoldfeder17/Emerald/pull/4) by [@StefanoMarchesi](https://github.com/StefanoMarchesi) with follow-up fixes for looped-adapter `cache_size` VRAM accounting, `model_loop_kernels` stack-limit scanning, and `dmtp` `--gpu-wait lazy`), bringing:
- **Basalt `v0.7.2` + `main` (`fcc315e7`):** DMTP block drafter support, `--thinking-max-codeblocks`, `--script-filter`, long-context top-k cluster kernel, page-locked conversation cache parking, and the repeated tool-call fix (`jesdga95/basalt#1795`).
- **Exact 6-bit bit-plane `head_i8` two-stage screening:** packs a 365 MiB 6-bit proxy of the int8 LM head (`dense_w8a8.cu`) to screen all 248,805 rows and compute exact int8 logits on every survivor, with PDL overlap and removal of redundant `q8_1` work — 100% bit-exact (`GREEDY IDENTICAL`).
- **48-SM N1X kernel tuning (`sm_121a`):**
  - `moe_tile`: 32-row 3-stage NVFP4 tiles (`46 KB` SMEM → 2 CTAs/SM + `shared_expert` overlap) with `.L2::256B` prefetch and `route_plan` early PDL.
  - `mid_chain` & QSA: 48-SM QKV-first tile split and `N=2048` QSA early PDL.
  - `hc_fp8_mix`: fused `native_quantize_q8_1` inside the double-buffered 4-subtile up kernel plus `down_small` `token < m` store guard and `.L2::256B` weight streaming.
  - Prefill `moe_fp4` & `window_gemm`: `.L2::256B` streaming weight prefetch.
- **DFlash 2 single-graph capture, early PDL & all-VRAM-resident window sizing:** captures solo, commit, and batch DFlash 2 passes as single CUDA graphs, keeps 1-stage 4–5 CTA/SM occupancy with `.L2::256B` + `pdl_launch_dependents()` (`head_topk`, `q8_mma`, `candidate_pairs`), and extends Basalt's lossless `0.65x` parallel-block draft threshold to solo all-VRAM-resident DFlash 2.
- **Auto VRAM-resident PLE n-gram table (`--ple-io vram` / `auto`):** when >=12.5 GiB free VRAM remains after loading experts, stages the 10.73 GiB `IQ4_NL` PLE table directly in VRAM with GPU gather for solo decode, batched decode, and prefill (falls back cleanly to `--ple-io direct` on smaller GPU carve-outs).
- **Carried forward from 0.4.1 / PR #1:** `--gpu-wait lazy` across every wait path (including `dmtp`), `--embedding-gpu` (extended to Qwen4-35B-A3B in [PR #5](https://github.com/BenGoldfeder17/Emerald/pull/5)), `<80 SM` 4,096-token startup prompt warm-up cap, all-resident RAM expert skip & slot reuse, Windows NTSTATUS exit-code handling, and experimental `--loop-adapter` / `--loop-passes`.

### Engine work on top of Basalt 0.7.1 (0.4.1)

In 0.4.1 Emerald rebased onto finalized Basalt `v0.7.1` / `main` (`d1e70565`), which natively brought:
- **Finalized 34.38 GB pack format:** FP8 (E4M3 + BF16 scale) hyper-connections (replacing the pre-0.7.0 `hc8` section),
  `dense_i8` int8-row prefill/decode projections, exact int8 LM head (`head_i8` with PDL top-k, replacing 0.4.0's 2-bit
  screened `Q8_0` head), calibrated NVFP4 experts, signed-least-squares `IQ4_NL` n-gram table, and pre-rounded NVFP4 DFlash 2.
- **Upstream 0.7.1 decode & batching improvements:** single-launch split attention and PDL tails in DFlash 2, solo early
  commit overlap, lazy per-slot DFlash 2 context rings, and 64-byte aligned TMA descriptors for MSVC.

On top of Basalt `v0.7.1`, Emerald 0.4.1 carried its N1X-specific stack cleanly:

- **`--gpu-wait lazy` across every wait path:** solo verify, batch verify, and DFlash 2 solo & batch draft syncs (keeping host CPU at **0.38–0.56 cores** while generating on laptop AC power).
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

What they changed:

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
- **New converter flags, not measured here.** For Qwen4 checkpoints the converter takes `--experts-mxfp8`, and `--dense-q8-0` on its own.

## Other N1X projects built on Basalt

Emerald is not the only one. Two others were offered to Basalt as pull requests before Basalt had Windows on Arm support of
its own:

- [SolettaSolaris/basalt](https://github.com/SolettaSolaris/basalt)
  ([pull request 230](https://github.com/jesdga95/basalt/pull/230)): Windows on Arm64 with NEON CPU kernels, so it also runs
  Qwen3.8-Flash-Next.
- [yanmindi/basalt-arm-sm121](https://github.com/yanmindi/basalt-arm-sm121)
  ([pull request 450](https://github.com/jesdga95/basalt/pull/450)): Windows and Linux on Arm64 with NEON CPU kernels,
  measured on a 128 GB N1X.

For other Basalt models or Linux, use Basalt itself or one of them. Emerald 1.4.0 ships Qwen4-35B-A3B (standard and
abliterated), Muse Glimmer 1.5 30B, Mistral 5 Nano Preview and Nemotron-Labs Cascade-3 30B A3B on Windows; what it adds is
the N1X options and engine work above, measured 64 GB presets, the unified multi-model + DeskDive installer, and the prebuilt
downloads. It shares no code with either project.

## Credits

- **Basalt** is the work of [Jesús Gulfo](https://github.com/jesdga95) and the
  [Basalt contributors](https://github.com/jesdga95/basalt/graphs/contributors): <https://github.com/jesdga95/basalt>,
  [basalt.jgulfo.com](https://basalt.jgulfo.com). The architecture, the CUDA kernels, the drafting, the server, the Windows
  on Arm support and the upstream `.basalt` packs used here are all theirs. If Emerald is useful to you, consider
  [sponsoring Basalt](https://github.com/sponsors/jesdga95).
- Basalt in turn builds on [Strata](https://github.com/Niko1221/Strata), [Infernix](https://github.com/Wallawalla47/Infernix),
  [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) and ideas from [NInfer](https://github.com/Neroued/ninfer);
  their licences are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen)'s Qwen4-35B-A3B (`jesdga/Qwen4-35B-A3B-Basalt`, with
  [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)'s DFlash 2 drafter, and
  [SC117](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Basalt)'s verified abliterated pack);
  [Meta](https://huggingface.co/meta-models)'s Muse Glimmer 1.5 30B (`jesdga/Muse-Glimmer-1.5-Basalt`);
  [Mistral AI](https://huggingface.co/mistralai)'s Mistral 5 Nano Preview (`jesdga/Mistral-5-Nano-Basalt`); and
  [NVIDIA](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)'s Nemotron-Labs Cascade-3 30B A3B, with
  [leventct](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2)'s DFlash 2 drafter as its helper model (both under [OpenMDW-1.1](https://openmdw.ai/license/1-1/)), each under the licence on its model card.
- **PDF pages** are drawn by [PDFium](https://pdfium.googlesource.com/pdfium/), the PDF part of the Chromium browser, through the Python package
  [pypdfium2](https://github.com/pypdfium2-team/pypdfium2). The package comes with its licences.
- **DeskDive** (`v0.4.1`, the optional desktop controller in `bin\deskdive.exe`) is by
  [lymvista](https://github.com/lymvista/DeskDive), under MIT or Apache-2.0. Its licence and the notices of everything linked into
  it are in [THIRD_PARTY_LICENSES.deskdive.txt](THIRD_PARTY_LICENSES.deskdive.txt).
- Emerald itself (the N1X options and engine work above, `nemotronh` support, measured presets, unified installer, and prebuilt
  downloads) is by [BenGoldfeder17](https://github.com/BenGoldfeder17).

## License

MIT, the same as Basalt. See [LICENSE](LICENSE), which carries Basalt's copyright notice unchanged.
