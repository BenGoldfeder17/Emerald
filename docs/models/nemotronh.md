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
  group RMSNorm (`norm_before_gate = False`, `group_size = 512`). A prompt's chunks of up to 2,048 rows have a scan kernel of their
  own (`mamba2_scan_rows`): the same sums in the same order, so the same bits, in a third of the time.
- **MoE:** Sigmoid top-6 of 128 routed experts with `e_score_correction_bias` and `routed_scaling_factor = 2.5` (gateless
  uncapped `relu2`), plus 1 shared `relu2` expert (`intermediate_size = 3,712`).
- **Attention:** 32 query heads, 2 KV heads, `head_dim = 128`, NoPE (no rotary embeddings, no Q/K norm), scale `1 / sqrt(128)`.
  A prompt's chunks over `fp16` cells have a kernel of their own (`kernels/attn_prompt.cu`, after Muse Glimmer's): the bits of the one
  that also takes `int8` and `fp8` cells (`attn_prompt_cells`), in about 0.6 of its time.

## KV cache & checkpoints

Only 6 layers carry KV caches (`--kv fp16` default: 6 KiB/tok; `--kv int8` / `--kv fp8`: 3.375 KiB/tok per-head scaled).
Conversation checkpoints (`--prompt-cache`, `--prompt-cache-tail`) save the 23 Mamba-2 layers' FP32 `ssm_state` (48.2 MiB)
and `conv_state` (1.7 MiB) alongside the 6 attention layers' cells. `--prompt-cache-tail` (default 2, `0` = off) also takes
one at the last multiples of 2,048 tokens before the turn checkpoint, so another question about the same document reads only
from there.

## Drafter

A pack can hold a drafter: [leventct's DFlash 2 drafter](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2)
for this model (OpenMDW-1.1), five attention layers of the model's width that read its hidden states after layers 20, 27, 34, 43 and
49 and guess the next seven tokens in one pass. The model checks every guess, so the text is the one without the drafter. The
installer adds it; by hand:

```sh
python3 tools/convert/convert.py --drafter DRAFTER_DIR --into PACK.basalt --undo-dir NEW_DIR    # in place, 0.64 GB more
python3 tools/convert/convert.py --drafter DRAFTER_DIR --into PACK.basalt --out COPY.basalt     # or a copy
```

Stop Emerald before you change a pack in place: Windows lets the converter write to a pack that a running engine reads. A pack that is
hard-linked into other folders changes in every one of them; use `--out` there (the installer copies such a pack first).
`--into PACK.basalt --undo-dir NEW_DIR --roll-back` gives the pack its old bytes back.

- **Stored:** NVFP4 projections (columns padded with zeros to a multiple of 256), BF16 for the rest, and the model's output head a
  second time in NVFP4, which only ranks the drafter's candidates.
- **What it brings** depends on the text: thinking, code, tool calls and JSON gain a quarter to a half, a tool call sometimes more;
  essays and conversations 5 to 15%; answers copied out of a document nothing, or up to 3% less than without it.
- **When it runs:** while one request runs. Several at once take no drafts from it (prompt lookup goes on); a request that is alone
  again drafts at once. It rests while plain tokens come faster, and a long copy or a counting series takes the window instead.
- **Memory:** about 0.7 GiB (0.6 for its weights, 0.1 for scratch, and 23 MiB a slot) of GPU memory. It runs only
  with every expert on the card: where it would push experts off, the start leaves it in the file and says so. `--spec 0` leaves it there too, and prompt lookup stays on.
- **Saved conversations** go on with and without it: nothing in them depends on it. One that comes back from RAM or disk drafts
  worse for its first hundred tokens or so, until the drafter has seen the model's states again.

On the RTX Spark N1X (`--kv fp16`, 262,144 tokens, four slots), decode tokens a second at temperature 0, one request, two runs of each in
turn:

| Reply | Without the drafter | With it |
|---|---|---|
| Code, one function | 86-87 | 128-129 |
| Code beside its documentation | 106-107 | 137-153 |
| A tool call of 55 to 63 tokens, whole | 0.81-0.95 s | 0.54-0.56 s |
| An essay | 77 | 83-85 |
| A conversation / prose (`basalt-bench`) | 83 / 79 | 93-97 / 84-86 |
| A long numbered JSON list (`basalt-bench`) | 592-593 | 623-649 |
| 24 short requests, all | 87 | 105-107 |
| ... with thinking / agent steps / JSON / code / chat | 90-91 / 110-112 / 84 / 80 / 80 | 138-141 / 147-149 / 105-115 / 101-102 / 86-87 |
| ... questions about a document in the prompt | 93 | 90-93 |
| A ~200-line file returned with three edits (Python / C++) | 540-554 / 631-640 | 539-554 / 631-648 |

Four requests at once run at 117-120 tok/s together with it and without. The text was the same in every one of these runs, and so were
seeded samples, JSON schemas and tool calls.

## Reading a document

Seconds to the first word of an answer about a new document on the RTX Spark N1X (`--kv fp16`, 262,144 tokens, four slots). The first two
rows are means of four reads, in two starts of each build; the last row is one read each.

| Tokens | 1.3.1 | With the prompt's Mamba-2 scan | With its attention kernel too |
|---:|---:|---:|---:|
| 8,883 | 2.07 | 1.58 | 1.54 |
| 68,362 | 21.0 | 17.2 | 13.6 |
| 247,879 | 141.5 | not measured | 79.2 |

The answers were the same, and so were the 64 log probabilities compared of each read in the first two rows. While another reply ran, a text
of 66,481 tokens took 19.6 s instead of 29.8, and that reply went on at 29 tok/s with both.

## Prompt lookup

Text the conversation already holds is copied in windows, each checked against the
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
| New code, without the drafter | 78 | 87-98 |
| Four copies of one code request at once, all together | 184 | 225-236 |
| An essay | 78-79 | 75 |

Four different requests at once (an essay, code, a tool call, JSON) made 119-120 tok/s together.

While one request copies a file and others write, the copying one sits some rounds out
([Scheduling](../architecture/batching.md#scheduling-slots-x-draft-rows)). That spreads the copy's work out and does not make it less:
the others run faster beside it, but it lasts longer. A reply that is done before the copy ends sooner than in 1.2.0, one that is still
being written after it ends at the same time, and beside long replies the copied file takes about twice as long. The text is the same.
Seconds on the N1X for the replies / for a copied file of 2,309 tokens, asked for a second after them:

| Beside the copy | 1.2.0 | With turns |
|---|---|---|
| Three replies of 150 tokens | 6.2-6.7 / 5.9-6.3 | 4.4-4.6 / 5.6-5.7 |
| Three replies of 300 tokens | 10.7-11.6 / 7.5-7.8 | 8.5-8.7 / 9.2-9.4 |
| Three replies of 900 tokens | 23.8-24.2 / 7.3-7.5 | 23.5-24.5 / 16.0 |
| One reply of 150 tokens | 4.0-4.4 / 5.1-5.4 | 2.4 / 4.3-4.6 |
| One reply of 300 tokens | 8.5-9.2 / 6.6-7.1 | 5.4 / 6.6-6.8 |
| One reply of 900 tokens | 16.7-16.8 / 6.5-6.6 | 16.6-16.8 / 13.1-14.2 |

Decode tokens a second of each request while all of them run, beside replies of 900 tokens:

| At once | Copying | Each writer | Each writer without the copier |
|---|---|---|---|
| 1 copying, 1 writing | 163-176 | 51-52 | 77-78 |
| 1 copying, 3 writing | 144-145 | 33-35 | 44-46 |
| 2 copying, 1 writing | 150-155 | 39 | 77-78 |
| Emerald 1.2.0: 1 copying, 1 writing | 350-355 | 22 | 77-78 |
| Emerald 1.2.0: 1 copying, 3 writing | 309-315 | 20-21 | 45-46 |
| Emerald 1.2.0: 2 copying, 1 writing | 228-239 | 15 | 77-78 |

The model's own editing is not exact, with prompt lookup or without. Asked for three one-line edits in each of two files, with thinking
off, it changed one line too many in the first, and left out two edits and changed a comment in the second. NVIDIA's unrounded BF16
model goes wrong at the same places: given the right file token by token, its likeliest token leaves it once in the first file and three
times in the second, and the engine's leaves it at the same four places. With thinking on, which is the default, four edit tasks came
back with every edit that was asked for; two files were exact, and in the other two the model also changed a comment or a help text
that went with the edit. With thinking off, one of the same four was exact, and two lacked edits. Files with a word renamed
throughout were not exact either way.

`--gpu-wait lazy` lets the host thread sleep through most of a window: 0.36 to 0.38 CPU cores while decoding instead of 1.08, at the
same speed.

## Chat

### A call with a tag left out

The tool grammar holds the calls of the answer to their form. Nothing holds a call the model writes in its thinking, or any call
with `"grammar": false`. The server reads such a call the same way whether the reply is streamed or not (`serve/tool_calls.py`,
`value_end` and `call_span`; Qwen4's calls too):

- `</parameter>` left out: a text ends where its call ends, or at the line of a parameter that the tool requires and the call has
  nowhere else. Another `<parameter=...>` line is part of the text. A number, a list or an object ends at the first tag outside
  its strings; a tag inside a string is text. A parameter whose schema does not rule text out (`{}`, only a description, text or
  list) is read as text unless whole JSON stands before the tag: then it also ends at the line of any parameter that the tool
  takes and the call has nowhere else.
- `</function>` or `</tool_call>` left out: the call ends where the next call opens, where the thinking ends, or with the reply.
- `<parameter=NAME>` left out: the value has no name. After a number or a list it is dropped; after a text it is read as more of
  that text.

A reply that the token limit cuts gives a call only when the call's own tags are all there but the last. Cascade-3 writes its tags
as plain text, so a value may quote them: a file that shows two calls in a row, a pattern that holds `</tool_call></think>`. Such a
value goes on to its own `</parameter>`. It is read as left unclosed only when no whole call comes out otherwise, or when what
follows is made of whole calls of the offered tools and nothing else; until that is known the text from there on is held back. In the
answer, with the grammar on, no tag is missing and none of this applies. A call that is damaged and followed by more prose stays
unfinished.

With the grammar on, a text value cannot hold `</parameter>` directly followed by `</function>` or by `<parameter=` (blanks and
line breaks between them count as nothing): that is how the end of a value is told. A file that shows a whole call in this form
cannot be written through a tool that way. Asked for one, Qwen4 left out the last character: `</function` in all six replies.

### A call inside the thinking

A call the model writes before its `</think>` is a call when `</think>`, the end of the reply or another such call follows. When the
thinking goes on, it is thinking text (`NemotronHParser`; up to 1.3.0 it was sent as a call). In 368 replies of the model
to prompts with tools, 32 wrote their calls this way, 37 in all. Every one was wanted and ended its reply; none was dropped. We also put 79 wanted calls into a
recorded thinking that was still open and let the model go on: it ended its reply behind each of them.

A call that stops behind its header or inside its name, with no argument, no `</function>` and no `</tool_call>`, asks for nothing.
Where the thinking ends or the next call opens right there, it is thinking text; the calls beside it and the answer arrive.

The tags are plain text, so a file can hold the end of a call. After a dropped call with a text argument the server therefore cannot
tell at once that the call was over: the rest of the thinking and the answer then arrive together at the end of the reply, and a
thinking budget does not count until then. With `logprobs`, the entries of several calls inside one thinking all stand under the
first of them.

### Thinking and tools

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

Against NVIDIA's BF16 checkpoint (a forward pass over it in FP32, a layer at a time), over the whole vocabulary, on the RTX Spark N1X with
`--kv fp16`: each text's first part read by the prompt path, as a request's is, and the rest through 16-token decode windows.

| Text | Texts, tokens each | Rows | mean KLD | same top-1 |
|---|---|---:|---:|---:|
| Files returned with edits (the right file) | 4 of 4,685-6,046 | 10,498 | 0.0003 | 100.0% |
| An essay the pack wrote | 1 of 654 | 615 | 0.075 | 88.9% |
| Code, a table and JSON the pack wrote | 3 of 343-1,342 | 2,598 | 0.005 | 99.1% (98.3%, 99.9%, 98.1%) |
| Source code | 2 of 4,096 and 16,384 | 6,142 | 0.069 | 90.7% |
| Prose and documentation | 3 of 2,048-16,384 | 7,165 | 0.108 | 82.7% |

- The loss does not grow with depth: over 16,384 tokens it is as large at the end as at the start, in prose and in code.
- `--kv int8` is as good as `fp16` on the same rows (-0.0016 +- 0.0013). `fp8` was measured on short texts only: +0.0136 +- 0.0025.
- 1.2.0 stated 0.088 and 86.8%, from 1,758 positions of 12 texts of at most 161 tokens. Most of those were pieces of plain text, where every
  model is unsure of the next word. The same measurement gives the same numbers today.
- An essay is nearly as hard as plain text; code, tables and JSON are not. The pack wrote these four replies itself, which flatters it.
  None of this compares with the [quality suite](../precision/quality-suite.md) of the other models, whose replies the BF16 model wrote.

Where the loss comes from, each part rounded alone in the FP32 reference (10,387 rows of six of these texts; the parts do not add up):

| Rounded | mean KLD |
|---|---:|
| Everything, as in the pack | 0.044 |
| Routed experts, NVFP4 | 0.036 |
| Mamba-2 projections, FP8 | 0.010 |
| Shared experts, FP8 | 0.005 |
| Attention projections, FP8 | 0.005 |
| Output head, FP8 | 0.002 |
| Activations of the decode windows (int8, BF16), weights unrounded | 0.003 |
| For comparison: the model run in BF16 throughout instead of FP32 | 0.003 |

- The engine's decode windows add nothing of their own: on these rows they are within 0.009 KLD of the pack's weights computed in FP32 with the
  same rounding of activations. The user's part of a chat, which no model writes, reacts far more to any rounding: on the 3,103 tokens of
  an edit request BF16 instead of FP32 already costs 0.065, the pack 0.20 to 0.21 and the engine 0.22.
- The prompt path rounds the dense products' activations to 8 bits a row. For the rows after the prompt that means, against the decode windows
  alone, and with the same rounding done in the FP32 reference:

  | Text | Windows only | Prompt path, then windows | The same rounding in the reference |
  |---|---:|---:|---:|
  | Documentation, 4,096 tokens | 0.086 | 0.134 | 0.136 |
  | Python, 4,096 | 0.059 | 0.091 | 0.072 |
  | C++, 16,384 | 0.068 | 0.058 | 0.059 |
  | Prose, 2,048 | 0.074 | 0.080 | 0.087 |
  | Prose, 16,384 | 0.100 | 0.102 | not computed |
  | Edits and replies | 0.005 | 0.005 | not computed |

  So the format explains the documentation, C++ and prose, but not the Python text: there the engine loses 0.019 +- 0.002 more than the
  reference, all along the text. We have not found the cause.
- One of the 2,944 experts, number 108 of layer 6, causes 40 to 50% of the loss on plain text that does not start with the chat
  template. Its error on the first tokens of a text stays with the whole text. Rounded again against the inputs it sees (same format and
  size), it brings prose, documentation and Python code from 0.078 to 0.042 and from 85.7% to 89.4%, in the FP32 reference (10,240
  tokens). Chat replies do not change (0.032 and 0.034). The pack still has the old rounding.
- FP8 instead of NVFP4 for the experts of the first six expert layers (3.2 GiB more) would bring replies and prose in a chat
  from 0.047 to 0.040.
