# Nemotron-Labs Cascade-3 30B A3B (`nemotronh`)

NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B (text-only, OpenMDW-1.1): a 52-layer hybrid Mamba-2 + Mixture-of-Experts +
NoPE GQA attention architecture with a 1,048,576-token context window. Runs with `basalt serve PACK`.

## Pack

Convert the official BF16 safetensors release (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) straight to a `.basalt` v2 pack:

```sh
python3 tools/convert/convert.py --checkpoint DIR --out Nemotron-Labs-Cascade-3-30B-A3B.basalt
```

The folder's name does not go into the pack. From the revision the installer downloads, with these tools and no
`--name`, the pack is the one the installer makes itself, so `-Source` takes it.

- **Routed experts (`experts`):** 23 MoE layers × 128 experts, gateless uncapped `relu2` (`[up_proj | down_proj | 16B tail]`),
  quantized once from BF16 to NVFP4 (type 40) with `moe_intermediate_size` zero-padded from 1,856 to 1,920 (exact multiple of 128).
- **Dense / Mamba / Attention projections (`gguf`):** FP8 E4M3 per-matrix (`mamba_in` split from `in_proj[:10240]`, `mamba_out`,
  `attn_{q,k,v,o}`, `shared_{up,down}`), lossless BF16 `mamba_dt` (`in_proj[10240:]`), per-row FP8 `lm_head`, BF16 `token_embd`
  (mapped host memory), and exact FP32 norms, `conv1d`, `ssm_a = -exp(A_log)`, `dt_bias`, `D`, and MoE routers.

## Architecture

- **Hybrid pattern (52 layers):** `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` — 23 Mamba-2 (`M`), 23 MoE (`E`),
  and 6 NoPE GQA attention (`*`, layers 5, 12, 19, 26, 33, 42); hidden size 2,688, vocab 131,072, RMSNorm `eps = 1e-5`.
- **Mamba-2:** 64 heads × 64 head dim (`d_inner = 4,096`), 8 groups, `d_state = 128`, causal depthwise `conv1d` (`kernel = 4`)
  with bias + SiLU, register-resident FP32 SSM scan (bit-exact across decode, batch windows, rollback and prefill), and gated
  group RMSNorm (`norm_before_gate = False`, `group_size = 512`).
- **MoE:** Sigmoid top-6 of 128 routed experts with `e_score_correction_bias` and `routed_scaling_factor = 2.5` (gateless
  uncapped `relu2`), plus 1 shared `relu2` expert (`intermediate_size = 3,712`).
- **Attention:** 32 query heads, 2 KV heads, `head_dim = 128`, NoPE (no rotary embeddings, no Q/K norm), scale `1 / sqrt(128)`.

## KV cache & checkpoints

Only 6 layers carry KV caches (`--kv fp16` default: 6 KiB/tok; `--kv int8` / `--kv fp8`: 3.375 KiB/tok per-head scaled).
Conversation checkpoints (`--prompt-cache`, `--prompt-cache-tail`) save the 23 Mamba-2 layers' FP32 `ssm_state` (48.2 MiB)
and `conv_state` (1.7 MiB) alongside the 6 attention layers' cells. `--prompt-cache-tail` (default 2, `0` = off) also takes
one at the last multiples of 2,048 tokens before the turn checkpoint, so another question about the same document reads only
from there.

## Prompt lookup

The pack has no drafter (`--spec` stays 0). Text the conversation already holds is copied in windows, each checked against the
model's own picks: with every expert on the card (the N1X's layout) up to 64 tokens for a request running alone, where the
repeat it copies is long, and 16 tokens a request while several run, up to 64 in one round. The Mamba-2 state is rolled back to the last accepted token, bit
for bit what one-token decode leaves, so the output is the same as without it, also where the server ends long reasoning at its
limit: the engine ends it on the limit's own token, wherever in a window that lies. With experts in RAM a window has 16 tokens, for a request alone only;
card and CPU round differently, so the output is the same for a fixed placement, and one-token decode does not repeat itself either
while experts move. `--suffix-draft 0` turns it off.

On the RTX Spark N1X (`--kv fp16`, 262,144 tokens, four slots), decode tokens a second at temperature 0:

| Reply | One token a window | With prompt lookup |
|---|---|---|
| A ~200-line file returned with three edits (Python / C++) | 77-78 | 523-575 / 640-676 |
| Four of them at once, all together | 154-155 | 541-604 / 570-577 |
| The same with a word renamed throughout | 78 | 422 / 531 |
| 90 lines copied from a 12,000-token prompt | 76-77 | 515-520 |
| New code | 78 | 87-98 |
| Four copies of one code request at once, all together | 184 | 225-236 |
| An essay | 78-79 | 75 |

Four different requests at once (an essay, code, a tool call, JSON) made 119-120 tok/s together. While one request copies a file, a reply
written beside it runs at 21-22 tok/s instead of 44 among writers only.

The model's own editing is not exact, with prompt lookup or without. Asked for three one-line edits in each of two files, it
changed one line too many in the first, and left out two edits and changed a comment in the second.

`--gpu-wait lazy` lets the host thread sleep through most of a window: 0.36 to 0.38 CPU cores while decoding instead of 1.08, at the
same speed.

## Chat

The `nemotronh` dialect (`serve/models/nemotronh.py`) renders the checkpoint's ChatML template with `<think>...</think>`
reasoning (`enable_thinking`, `preserve_reasoning` mapped to `truncate_history_thinking`) and Qwen3-Coder XML tool calls
(`<tool_call><function=...><parameter=...>`). With thinking off the model answers for its tools instead of calling them, so
the server keeps thinking on for a request that offers tools ([API](../api.md)); a forced `tool_choice` still runs without it.
With `max_tokens` below 128 a thinking and a call do not both fit, so the prompt then ends with a short stock thought ("I check
my tools first ...") and the whole limit is the call's or the answer's. Right means the tools that the request needs, and no
others (N1X, temperature 0, 67 requests, 47 of which need a call):

| thinking | right | calls missing | calls too many | tokens a reply |
| --- | ---: | ---: | ---: | ---: |
| the model's own (`max_tokens` 128 and more) | 64 of 67 | 2 | 1 | 102 |
| the stock thought (below 128) | 61 of 67 | 2 | 4 | 37 |
| none (`<think></think>`) | 40 of 67 | 27 | 0 | 45 |

Where the model's own thinking reaches its limit in such a request, it is closed without the wrap-up sentence: after "time to give
my answer" it answered in 9 of 29 requests that needed a call, without the sentence in 2.

The template has no place for the schema of a `json_schema` response format, so the server ends the system message with it, in the
words of Muse Glimmer's template. On ten short texts with five schemas whose descriptions carry units, formats and codes (N1X,
temperature 0), 48 of 50 values were as described, and 6 of 50 with the schema enforced but not stated (thinking off: 42 and 8).

A system message after the first is a system turn in its place, as the template writes it. Of 48 replies (12 conversations whose
instructions change, before or after the last question, with thinking and without; N1X, temperature 0), 42 followed the change as a
system turn and 31 as a user turn, where the model often answered the instruction instead of the question.

## Quality

Against NVIDIA's BF16 checkpoint (a forward pass over it in FP32), over the whole vocabulary at 1,758 positions of 12 texts of
at most 161 tokens, decoded on the RTX Spark N1X (16-token windows and one-token decode give the same bits):

| `--kv` | mean KLD | standard error, over positions / over texts | same top-1 | paired against `fp16` |
|---|---:|---:|---:|---:|
| `fp16` | 0.0883 | 0.0059 / 0.022 | 86.8% | |
| `int8` | 0.0869 | 0.0055 / 0.021 | 86.8% | -0.0014 +- 0.0012 |
| `fp8` | 0.1019 | 0.0066 / 0.022 | 86.1% | +0.0136 +- 0.0025 |

The texts are few and short: longer contexts were not measured, and the figures do not compare with the
[quality suite's](../precision/quality-suite.md) of the other models.
