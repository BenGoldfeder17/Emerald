# Accuracy of each Emerald version

A model file holds rounded weights, and the engine rounds again while it computes. The figure for both together is the mean KLD:
how far the probabilities the model gives to each next token lie from those of the original model. 0 would be no difference, lower is better.
For Qwen4 and Muse the original is the unrounded one (BF16). Mistral 5 has none: its experts were trained and published in 4 bits
(MXFP4), so it is compared with the model as released, and its figure is what this engine and its model file add to that.

Every figure here was measured with the engine of the version's own archive on one RTX Spark N1X laptop (64 GB, Windows 11 on Arm).

| Model | Text | Scored tokens | Mean KLD, 1.3.0 to 1.4.0 | Same first choice | Perplexity against the original |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | program code | 16,376 | 0.02579 | 95.73% | x1.005 |
| Qwen4-35B-A3B | Wikipedia (wikitext-2) | 16,376 | 0.05796 | 90.39% | x1.005 |
| Qwen4-35B-A3B | chats, short set | 13,288 | 0.0576 | 94.51% | x1.044 |
| Muse Glimmer 1.5 30B | chats, short set | 20,894 | 0.0511 | 93.32% | x1.070 |
| Mistral 5 Nano | chats, short set | 26,133 | 0.0054 | 97.16% | x1.006 |

1.3.1 changed nothing here: all 125,819 rows of the check, the abliterated model included, are those of 1.3.0, bit for bit (measured
with its release candidate, whose engine is built from the same source).

1.3.2 changed nothing here either: all 125,819 rows are those of 1.3.0, byte for byte. Cascade-3 is not in this check. Its two new
kernels were compared with the old ones instead: the same bits in every output of the tests, and the same text and probabilities in the
replies about documents of up to 68,000 tokens.

1.4.0: [[how many of the 125,819 rows are those of 1.3.0 in the last round; if not all, the heading of the table goes back to 1.3.2 and 1.4.0 gets its own figures]].
It changed how a word is drawn at a temperature above 0 when a format or the script filter refuses the first pick. This check draws no words, so it does not cover that:
[sampling](../configuration/sampling.md) describes it.

Compare a figure only with the same row of another version. The models have different references and different texts, so the table
does not rank them, and the short set gives other figures than the whole one: Muse has 0.0511 on the short set and 0.0492 on all
417 conversations ([Muse](../models/museglimmer.md#quality)). Each model is scored with the format of the conversation cache that
its shipped settings use: int8 for Qwen4 and Muse, FP8 for Mistral 5.

- **Qwen4 abliterated** has no reference: the original of the changed model was never scored. It is run over the two texts of Qwen4, and
  only a change from one version to the next counts. From 1.2.0 to 1.3.0 nothing changed: all 32,752 rows are the same.
- **Cascade-3** has a smaller test of its own ([known issues](../known-issues.md#accuracy)) and is not in this check.
- Very long texts and later turns of a chat are not covered.

## The check for a new version

`tools/accuracy_gate.py` scores every model with the new version, keeps the rows, and compares them with the kept rows of the version
before. A part passes when its mean KLD is at most 1% higher. If it is more than 1% and more than two paired standard errors higher, it
is worse, and the version waits until the cause is known. In between the result is "unclear": it does not pass, and somebody has to
look, because a loss of a few percent can hide there. The abliterated model may not move by more than 1% in either direction. Every version is also
held against a fixed one, 1.3.0, so that small losses do not add up unseen. A part with no earlier run, or with one made with other
options, does not pass.

```sh
python tools/accuracy_gate.py --settings gate.json --label VERSION --tree DIR
```

`VERSION` names the run, and `DIR` is a checkout or an unpacked archive with its `bin/`. The settings file names the models, the references and the options; its
form is described at the top of the script. All parts take about 17 minutes on the laptop. To see that the check can fail, it was
given the rows of a Qwen4 file with 4-bit dense matrices, which had been rejected: it was stopped on all three texts (+0.0042, +0.0096 and +0.0126).

## How 1.3.0 was measured

| Part | Options | Reference |
| --- | --- | --- |
| Qwen4, code and Wikipedia | `ppl_gate.py --chunks 8 --max-context 8192 --kv int8 --ple-io direct` | BF16 weights through llama.cpp b13358, 8 chunks of 4,096 tokens, the second half of each scored |
| Qwen4, chats | `basalt_score.py --smoke -- --kv int8` | BF16 weights, [quality suite](quality-suite.md): `ref_qwen4_35b_assistant.safetensors` (sha256 `6ad492ae...`) |
| Muse, chats | `basalt_score.py --smoke -- --kv int8` | BF16 weights: `ref_glimmer15_bf16_assistant.safetensors` (sha256 `603c9e03...`) |
| Mistral 5, chats | `basalt_score.py --smoke -- --spec 0 --kv fp8 --ram-reserve-mib 4096 --resident-budget-gib 6 --gpu-wait lazy` | the model as released (MXFP4 experts), run in vLLM: `ref_mistral5_nano_assistant.safetensors` (sha256 `d4d448ec...`) |

Engine: `basalt.exe` of the 1.3.0 archive, `v0.11.0 (2b8a431fd5)`, sha256 `baafd4e36e2f...`, 25 December 2026. For Qwen4 and Muse
66,934 rows are the same, bit for bit, as those of 24 December from before the merge with Basalt 0.11.0; the chats among them were
compared with an fp16 cache, the engine's default (0.0552 for Qwen4, 0.0508 for Muse). On the same rows int8 costs +0.0024 +- 0.0018
for Qwen4 and +0.0004 +- 0.0003 for Muse, both within two standard errors. Mistral 5's
rows from before the merge were not kept, but its mean KLD (0.005399) and its share of equal first choices are the same.
