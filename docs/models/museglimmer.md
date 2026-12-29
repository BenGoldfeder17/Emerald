# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 30B (Apache-2.0): text, images and video, with Meta's DFlash 2 drafter. Runs with the same command
as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality:
[precision](../precision/museglimmer.md).

## Pack

`Muse-Glimmer-1.5-30B-NVFP4.basalt` ([Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), 17.98 GiB),
or build it from Meta's NVFP4 release and its `assistant` checkpoint (the drafter) with `tools/convert/convert.py
--checkpoint DIR --drafter DIR` (16.24 GiB without `--drafter`). Every tensor in it is the release's bytes, the vision
tower's included, and `convert.py --verify` checks that ([model file](../model-file/museglimmer.md)).

### STQ packs

Dense STQ-Trellis (`PAIR1`) packs use Hadamard-rotated trellis coding and adaptive per-projection mixed-bitrate
allocation directly from `meta-models/Muse-Glimmer-1.5-30B` BF16 (1.50 to 4.00 bpw, type IDs 192..212 in the `stq`
section) while keeping the token embedding, output head (`1.41 GiB`), norms, ViT-G/14 vision tower (`1.61 GiB`) and
DFlash 2 drafter (`1.74 GiB`) in their original formats ([model file](../model-file/museglimmer.md#stq-packs),
[precision](../precision/museglimmer.md#stq-packs)). They run on a single card or across cards with `--gpu-mode split`,
including `--spec 16`, `--max-running` continuous batching, and `--vision dynamic`. Published on
[Hugging Face](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) (4-tier lineup):

| Pack | Avg bpw *(MLP / Attn)* | Text weights | File size | Target GPU tier |
|---|---:|---:|---:|---|
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` | 3.59 *(3.50 / 4.00)* | 11.93 GiB | 15.32 GiB | 24 GB / 2× 16 GB split *(or 1× 16 GB `--spec 0`)* |
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | 3.09 *(3.00 / 3.50)* | 10.47 GiB | 13.86 GiB | 16 GB all-in *(+DFlash 2 + Vision + 128K KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt` | 2.59 *(2.50 / 3.00)* | 9.00 GiB | 12.39 GiB | 12 GB *(text + 128K KV)* / 16 GB *(all-in + 256K+ KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt` | 2.09 *(2.00 / 2.50)* | 7.54 GiB | 10.93 GiB | 12 GB all-in *(+DFlash 2 + Vision + 128K KV)* |

Each `.basalt` file bundles both the `1.74 GiB` DFlash 2 drafter (loaded only when `--spec > 0`) and the `1.61 GiB`
vision tower (staged in pinned host RAM with `--vision dynamic`, `0 GiB` idle VRAM). Prefer `--kv int8` (`~0.31 GiB`
at 32K, `~0.95 GiB` at 128K) over `--kv nvfp4` to preserve STQ fidelity:

```sh
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --gpu 0,1 --gpu-mode split --kv int8 --max-context 524288 --spec 16 --vision dynamic
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt --gpu 0 --kv int8 --max-context 131072 --spec 0
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
```

### 8-bit packs

`tools/convert/convert.py --checkpoint BF16_DIR --drafter DIR --vision-from NVFP4_DIR` builds an MXFP8 pack (type 46) from
Meta's BF16 checkpoint: the token embedding, the head and every layer's projections rounded to E4M3 codes with a
power-of-two scale per 32 values, the norms as the checkpoint stores them. The BF16 checkpoint's tower is not converted:
the vision tower comes from the NVFP4 release named by `--vision-from` and the drafter from its own checkpoint, both byte
for byte as in the NVFP4 pack (30.14 GiB with both). It is served with the same command and the same options; the engine
takes the format from the pack's tensor types ([model file](../model-file/museglimmer.md#8-bit-packs),
[precision](../precision/museglimmer.md#8-bit-packs)). It is closer to the BF16 model than the NVFP4 pack (mean KLD 0.0084
against 0.0493) and decodes at about half the speed ([speed](#8-bit-and-nvfp4-packs)).

## Architecture

The `museglimmer` architecture (code in `src/models/museglimmer`): 52 layers, 6,656 wide, dense.

- **Attention:** 32 query heads, 2 key/value heads of 128. Every fourth layer (3, 7, ..., 51) attends every position with
  no rotary positions; the other 39 attend a window of 2,048 with NeoX rotary positions. Queries and keys pass a weightless
  RMS norm, the queries scaled by a learned constant; a sigmoid gate per query channel on the attention's output.
- **MLP:** SwiGLU, 19,968 wide.
- **Norms:** centered RMS norms (weight 1 + w) before and after the attention and the MLP; the embedding's rows pass a
  weightless RMS norm.
- **Head:** 202,048 tokens, softcapped (`20 tanh(x / 20)` after a fixed scale).

## Arithmetic

- **Weights:** every product reads the release's NVFP4 codes, E4M3 scales and FP32 tensor scale as stored.
- **Decode:** the projections and the head read their weights once per window of up to 16 rows against bf16 activations;
  the attention splits each row's keys in chunks by its own position on the fp16 tensor cores (the query as two fp16 terms)
  and merges them, so a row's result does not depend on the rows beside it.
- **Prompt:** chunks of up to 2,048 positions, each ending at a multiple of 2,048 (a chunk of which the prompt fills
  16 rows or fewer runs as a decode window), so a prompt's rows get the same arithmetic in one call or in parts, wherever
  the server stops for a checkpoint. Every product runs W4A4 on the FP4 tensor cores: the MLP's activations
  rounded to NVFP4 with the release's static input scales (the SwiGLU and its rounding in one kernel), the attention
  projections' (the normed residual, the gated attention) with per-token scales. The attention runs flash style on the
  fp16 tensor cores; from 4,096 positions on, a chunk of 128 rows or more first writes a quantized layer's cells out as fp16,
  once for all its rows (the same bits as converting them tile by tile). The chunk does not run the head.
- **Prompt precision, measured:** rows whose context was read as a prompt (every 32nd assistant row of the quality
  suite's conversations, 10,151 rows, `--kv int8`), against Meta's BF16 model and against the NVFP4 release
  as vLLM serves it (mean KLD over the top 256 / its p99 / same top-1):

  | prompt attention projections | vs BF16 | vs the NVFP4 release in vLLM |
  | --- | --- | --- |
  | W4A4, per-token scales (this path) | 0.0612 / 0.691 / 92.32% | 0.0430 / 0.472 / 93.60% |
  | A16 (the release's recipe) | 0.0534 / 0.618 / 92.77% | 0.0354 / 0.383 / 94.37% |

  Decode is A16 either way.
- **`--prompt-a16` (Emerald, off by default):** a prompt chunk runs its attention projections A16 instead: the release's
  NVFP4 weights written out as bf16 (exact) against bf16 rows on the BF16 tensor cores (cuBLAS, fp32 sums), the
  attention's input normed and packed as decode packs it; the MLP stays W4A4 with the release's static scales. One card
  (not with `--gpu-mode split`); with it the prompt path's buffers take 137 MiB more (52 MiB with a drafter in the
  pack). Off, the output is the default path's bit for bit; on, a request's tokens are still the same alone and in slots
  (`tools/greedy_identity.py --slots`), and a prompt's rows get the same bits wherever the conversation cache cuts it (rows that a decode window wrote keep
  its arithmetic). Measured on an RTX Spark N1X (`--kv int8`), against Meta's BF16 model over quality suite v2 (score.py, conversation bootstrap, off against on paired):

  | | rows | KLD off | KLD on | on - off (paired) | top-1 off / on |
  | --- | ---: | ---: | ---: | ---: | --- |
  | rows read whole as a prompt (every 128th assistant row of the 410 conversations not of the `long` kind) | 2,237 | 0.0723 | 0.0593 | -0.0129 +- 0.0025 | 91.69 / 92.62% |
  | every assistant row of all 417 conversations (teacher-forced after each one's first prompt) | 322,164 | 0.0492 | 0.0483 | -0.0009 +- 0.0001 | 93.09 / 93.16% |
  | rows read whole as a prompt (every 64th assistant row of the smoke slice) | 314 | 0.0764 | 0.0581 | -0.0183 +- 0.0059 | 91.72 / 93.31% |
  | the `long` conversations' answers (9K-31K-token prompts, rows teacher-forced after them) | 7,007 | 0.0457 | 0.0417 | -0.0040 +- 0.0012 | 94.42 / 94.65% |
  | the smoke slice's answers (163-793-token prompts) | 20,894 | 0.0511 | 0.0507 | -0.0004 +- 0.0003 | 93.32 / 93.29% |

  Prompt reads take 1.25-1.4 times as long (basalt-bench, four cold runs each): 2K 2,640 -> 1,910 tok/s, 16K 2,780 ->
  2,090, 64K 2,040 -> 1,640. The cost is the same for every chunk, about 0.28 s, so it weighs less the longer the document: see
  [long reads](#long-reads-emerald). Greedy answers change from an early near-tie on (9 of 9 prompts differed within the first
  64 tokens), as with any change to the prompt's arithmetic.
- **STQ packs (`PAIR1`):** decode windows (`T = 1..64`) decode trellis weights on the fly against FP16 activations using
  overflow-safe FP16 block-MMA accumulation with FP32 outer folding, preserving exact 32-bit row identity across batch and
  window widths, CUDA graph replay, and `--gpu-mode split`. Prompt chunks run block-scaled MXFP8 (`mxf8f6f4`, FP32
  accumulation) with row-invariant chunk splits and alias STQ activation scratch onto dead attention buffers.

## Memory

Weights 14.6 GiB on the main card (26.8 GiB for an 8-bit pack). Each slot's caches: the 39 window layers keep rings of
4,096 positions (the window and a chunk; 156 MiB with fp16 keys and values), and the 13 global layers grow with
`--max-context`, up to 1,048,576:

| `--kv` | per position (13 global layers) | a cell (a layer's keys, or values, at one position) |
| --- | --- | --- |
| `fp16` (default) | 13 KiB | 512 bytes |
| `int8` | 6.9 KiB | 272 bytes: 256 signed codes, an fp16 scale per 64 channels |
| `fp8` | 6.5 KiB | 256 bytes, unit-scale E4M3 |
| `nvfp4` | 3.7 KiB | 144 bytes: 128 bytes of E2M1 codes (two channels a byte) and 16 E4M3 scale bytes, a scale per 16 channels |

`nvfp4` is Meta's recipe for the release (its model card and GETTING_STARTED: global layers NVFP4 in 1x16 blocks without a
tensor scale, sliding-window layers BF16): only the 13 global layers' cells are quantized, and the 39 rings stay fp16. A
group's scale is its largest magnitude divided by 6 rounded to E4M3, and each channel takes the nearest E2M1 code
(0, 0.5, 1, 1.5, 2, 3, 4 or 6, ties to the even code) against that scale; a decoded value is exact in fp16. `fp8` and `int8`
quantize the rings too. Every reader decodes the cells to fp16 tiles for the same attention: a decode window, a prompt chunk
(the same tensor-core kernel), the slots' batch windows, a split's cards, a parked conversation's cells (stored as
quantized) and a tree window's kept path. A conversation on disk belongs to the cut that saved it: under another one its rings would lie
in another order, so it is not used there and the prompt is read again.

For late corrections to a long tool result, `--late-edit-checkpoint` (off by default) saves the last complete
2,048-token chunk boundary before the turn when it is still in the sliding rings. The boundary must cover at least
8,192 new tokens and lie at most 2,048 tokens behind the completed read. The extra save copies the window state
and prefix IDs using spare checkpoint capacity. It adds no prompt stop. An edit can reuse it only when the
whole saved prefix matches. The ordinary turn and root checkpoints have priority.

This applies to single-slot text on one card with `--kv-resident host`, prompt caching enabled and no RAM or
disk conversation tier. Automatic KV placement keeps the normal checkpoint schedule.
A nonzero `--prompt-cache-every` takes precedence. At 2,048 that interval can stop the
read up to four times and covers earlier edits, but skips boundaries within 1,024 tokens of the turn.
For example, with a turn at position 66,558, the single late save can keep 65,536 and the interval ends at 63,488.

The prompt path writes a layer's cells out as fp16 into the two buffers of its products' outputs, which hold 106,496 positions at
once; past that it takes them in slices, in turn. This takes no extra GPU memory at any context.

## Slots

One request runs at a time unless `--max-running N` asks for up to 64 ([running](../running.md#concurrent-requests)). A
slot's caches, its logits and the drafter's rings come from the KV pool ([continuous batching](../architecture/continuous.md))
while it holds a conversation, beside one conversation of the whole `--max-context`, so an idle slot costs only a few
small buffers; the batch windows' scratch is sized for N slots' rows. `--kv-pool N` and `--kv-pool full` hold a floor as
for every pooled model, and a start whose `--max-context` or floor does not fit is refused with the numbers.

With one slot, one card, `--kv-resident host --kv int8` and a RAM conversation cache, a restored conversation
can keep its original global keys and values in the cache budget. On the next switch only new or rewritten
positions need copying. The sliding-window state is still saved in full. If the retained buffers no longer
fit, the server can drop them and save the full conversation as usual. `--kv-resident auto` always saves
the full global KV, even when all global layers end up in host memory.

The running slots decode together in batch windows of up to 64 rows, which read the weights once. A request's tokens and
log probabilities are the same alone and batched, drafted or not, greedy or drawn with a `seed`: a row gives the same bits
and the same draw in a window of any width (`museglimmer_window_bits`). Below 16 running slots each slot drafts into
its share of the window's rows, and the slots' drafter blocks run together in passes of up to 64 rows. A round's blocks
have the rows its longest ask needs, an even number up to 16. From 16 slots a round takes
one row a slot without drafts, which is faster there, and those rounds skip the drafter's view of the rows: once fewer
slots run, a slot's drafter reads its context from its first drafted round on.

## Conversation checkpoints

A checkpoint (`--prompt-cache`) holds the 39 rings' cells of the window before its position: 78 MiB with fp16 rings
(`fp16`, `nvfp4`), 41.4 MiB with `int8`, at any context length; the 13 global layers' cells stay where the conversation
is (its slot, or its parked copy), since below a checkpoint they never change. Besides the system prompt's end, the
pictures' edges and the turn's end, a read of new text also stops at the last two multiples of 2,048 before its turn
checkpoint (`--prompt-cache-tail N`, default 2, `0` = off), each with 2,048 or more new tokens before it, so another chat
with the same document and another question resumes from the deepest one it shares and reads only the rest. The prompt
path cuts its chunks at multiples of 2,048 anyway, so a read that stops there runs the same arithmetic. The tail
checkpoints take places in the checkpoint pool, which grows as they need it, and a slot keeps its two longest beside
its root and latest turn ends while the chat goes on. A checkpoint does not hold the drafter's rings: a chat that goes on
in its own slot still has them there, one that comes back from RAM or disk drafts from the rows it reads from then on.

## Drafter

A pack converted with `--drafter` carries Meta's DFlash 2 drafter (`dflash.*`, 1.74 GiB):
five layers that read the target's hidden rows at layers 1, 13, 25, 37 and 49 and draft a block of 16 tokens in one
pass. `--spec 16` is the default with such a pack, 64 when served on an integrated GPU under Windows (`--spec 0` decodes plainly); a window checks the drafts against the target,
so greedy output is the target's token for token. With one slot and the NVFP4 pack, a greedy request at
`--spec 16` can check up to 32 rows of repeated text or up to 64 rows of a series in one pass. This works on a
single card and on a two-card split when both cards have room for the wider windows at the same layer cut.
These copies stay within the KV pages a regular 16-row block would need on each card. On a split, a partial series
leaves the choice between a repeated passage and the neural drafts to the usual policy. When a whole series window
matches and the series fills another window, the engine skips the intervening DFlash pass. The target checks every
proposal. Sampling and grammars keep the regular window.

### Wide windows for a request running alone (Emerald)

`--spec` above 16, up to 64 (`"spec": 64`), lets a request that runs alone verify prompt lookup's copies of text the
conversation already holds (a file it rewrites, a document it quotes) in windows of that many rows; the drafter's
blocks stay 16 rows, and so does each request's share of a batch window while several run. A lone window runs as a
batch window of one segment over the main scratch (`kLoneRows`), so the products read the weights once for all its
rows: on an RTX Spark N1X a round takes about 100 ms at 16 rows and about 200 ms at 64. Past 16 rows a window holds a
multiple of 8 rows (`window_rows_fit`), and the serve fills it only behind a long lookup match (`kLoneWideMatch`).

Measured on the N1X (`--kv int8`, four slots, a request alone, a ~200-line file returned with three one-line edits,
temperature 0, every saved file exact and the same text as at `--spec 16`), tok/s:

| The file reaches the model as | `--spec 16` | `--spec 64` |
| --- | ---: | ---: |
| text in the user's message, the reply a code block | 211-216 | 433-448 |
| a JSON tool result, the reply a `write_file` call | 175-176 | 354-361 |
| a raw tool result | 175-177 | 361-372 |
| numbered lines, with `prediction` | 173-175 | 352-356 |

`tools/greedy_identity.py --slots` at `--spec 64` gives the same tokens alone (lone windows) and in slots (16-row
windows). Each session's logits region holds the wider window's rows (64 x 202,048 fp32, 49 MiB).

## Images and video

`--vision dynamic` (the only mode) reads pictures and video with the release's vision tower (a 50-layer ViT: its attention and
second MLP products MXFP8 as released, the first MLP's NVFP4 codes widened to BF16 on the card), on the main card. The first picture reads the tower's weights into page-locked RAM
([when they leave it](../running.md#vision---vision)); they stream in two layers at a time while a request's pictures are encoded, into the prompt path's buffers and the room the
model keeps free beside its caches, so the tower holds no VRAM between requests. What staging its kernels leaves on the
card comes out of the card's spare (at most half of it), so `--gpu-plan` and the start size the same context.
Pictures are sized and cut as Meta's
processor does (cells of 56 pixels); a video is sampled at 2 frames a second (at most 600), each two-frame group one picture
with its time in the prompt, each 2 x 2 square of its patches averaged as the release's video compression ratio asks
([video](../running.md#video)).

## Several cards

`--gpu 0,1 --gpu-mode split` (up to 8 cards) divides the layers in order: each card holds its layers' weights and their
cells, the main card also the embedding, the head, sampling and the drafter. Without `--gpu-share` the main card takes every layer it has
room for at the context and the later cards the rest, so a model that nearly fits one card keeps its decode speed there;
`--gpu-share` divides by the shares instead. The split's tokens and logits are bitwise those of one card, at every
`--kv` ([several GPUs](../architecture/multi-gpu.md)). Uses: a context whose cells do not fit one card (1,048,576 positions
with fp16 cells), or two 16 GB cards for the pack.

## Chat

The dialect (`serve/models/museglimmer.py`) renders the checkpoint's template, its `Current date` line included, except
that `<|`, `<image>` and `<video>` inside a text stay as written (the template puts a space in them). The template's other
change to your words stays: in the first system message, "reasoning effort" is written as "reasoning strength". A reply's
framing tokens are read by id, so a reply that writes `<|eom|>` or `<|eot|>` as text keeps it. A reply
is addressed: `<|start|>assistant to=self<|message|>` holds reasoning, `to=user` the answer, `to=commentary` an update,
and `to=NAME` a call of tool NAME written as `<atem:function_calls>`, `<atem:invoke name="...">` and
`<atem:parameter name="...">` blocks; the parser turns them into JSON arguments, a parameter the tool's schema types as
other than a string read as JSON. The tool grammar holds a call from its message's start: from a header that names one
of the request's tools, read as the parser reads it, or from a message that opens with `<atem`. So a tag cannot break
off into `<|message|>` or lose its colon, a value's closing tag included, a framing token cannot stand in a parameter's
value, and a message to a tool cannot end without its call. With `"grammar": false` it can. An empty message to a tool
whose schema asks for no argument is then read as a call with `{}`, unless the token limit ended it or the next message goes to
the same tool. The text of a call that ended
behind its header is the reply when the model wrote no answer and no other call; a streamed reply brings it at its end.
With tools offered every message names its recipient, as in training: the model may leave it out, and then tends to make
up a tool's result in place of the call. The template writes a tool's name on each result: the one of the call with the
same id, also when other calls of the turn have no result, a message stands between two results or a result comes a round
late. When no call has the id, it is the `name` sent with the tool message (Chat Completions), else the call that is left
over, else `tool`. The schema of a
`json_schema` response format is stated in the system message, as the template
writes it. Reasoning effort `low`, `medium`, `high` and `xhigh` (8, 32, 256 and 512 in the template); `max`
is `xhigh`, `none` and `minimal` turn the thinking off ([below](#presets-for-the-rtx-spark-n1x-emerald)), and a number picks the nearest.

With tools offered, a call drafted after prose in a `to=self` message stays plain text. To keep tags from repeating after
`</atem:function_calls>`, the guard rules out `<` as the next nonblank character. The message can still end, and the
answer can quote a call.

A JSON response format holds the answer's message: the model reasons before it as always, with tools offered it may call one
instead, and an update it writes first is returned with the reasoning, so the content is the JSON value alone. The value is held
from the end of that message's header, also when the header has a note (`to=user constrain=json`) or, without tools, no name. On ten short
texts with five schemas whose descriptions carry units, formats and codes (N1X, temperature 0, effort `low`), 7 of 50 values were
as described with the schema enforced and not stated, 38 with it stated and the JSON written at once, and 50 with it stated and
the model reasoning first (149 tokens a reply in place of 37).

A system message after the first is a system turn in its place, as the template writes it. Of 24 replies (12 conversations whose
instructions change, before or after the last question; N1X, temperature 0, effort `low`), 19 followed the change as a system turn
and 16 as a user turn.

When a request names a session (a session header such as `x-opencode-session-id`, or `session_id`), the server pins
the date of its first render for that session and writes the pinned date on every later render, so the prompt prefix
and its cached KV survive midnight. A request with no session identity uses the server's date on each render. An
explicit `"chat_template_kwargs": {"current_date": "2026-01-02"}` wins over the pin and becomes the pin for later
requests without one; an omitted or null date uses the pinned or current date. A supplied date must be a calendar
date in `YYYY-MM-DD` form. Pins are held in memory only (at most 1024 sessions): a restart or an eviction costs one
re-read, and separate server processes may pin different dates around midnight. A request that never gets an
answer pins nothing: a refusal, or an engine that died before it answered. `/apply-template` and
`/v1/messages/count_tokens` show the pinned date when the session has one but never create a pin. If the
conversation crosses midnight, include the new date in a later message when the answer depends on it.

## Quality

Against Meta's BF16 model over [quality suite v2](../precision/quality-suite.md) (417 conversations, 322,164 assistant
rows, `--kv int8`, decode): mean KLD 0.0493, top-1 agreement 93.09% (`--kv nvfp4`: 0.0538, 92.74%); the prompt path's rows and the per-kind numbers are on
the [precision](../precision/museglimmer.md) page. Emerald's build on an RTX Spark N1X (2026-12-20, all 417
conversations, `--kv int8`): 0.0492 +- 0.0012 and 93.09%, the same. An 8-bit pack of the BF16 model over the same rows: mean KLD 0.0084,
top-1 agreement 97.19%.

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, one RTX 5090 at 400 W, each row a cold engine (the mean of two runs). Decode, one
request at a time, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Drafter | Conversation | Structured output | Prose |
| --- | ---: | ---: | ---: |
| off (`--spec 0`) | 91 | 89 | 90 |
| DFlash 2 (`--spec 16`, the default) | 292 | 999 | 199 |

The drafter's acceptance on the three: 22% of the drafts in conversation, 97% in structured output, 13% in prose, about 15
drafts a window.

Prompt read, tok/s (`-p`):

| Prompt | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 9,637 | 11,715 | 10,964 | 10,268 | 9,154 | 7,409 | 5,295 |

Several requests at once (`--slots`, `tools/batch_identity.py`: each slot decodes 256 tokens of one of the three fixtures,
all slots together), tok/s of all of them; every slot's tokens are the ones it decodes alone:

| Requests | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drafter on (`--spec 16`) | 236 | 388 | 476 | 635 | 921 | 1,276 | 1,545 |
| drafter off (`--spec 0`) | 90 | 176 | 336 | 620 | 985 | 1,277 | 1,433 |

The drafter pays most where its drafts are taken: structured output accepts nearly every draft, conversation about one in
five, prose about one in eight. From 8 requests on the drafter adds little: the two stay within 8% of each other.

### 8-bit and NVFP4 packs

The 8-bit pack beside the NVFP4 pack: `basalt-bench`, `--kv int8`, `--seed 1`, one RTX PRO 6000 at 600 W, each row a cold
engine. Decode, one request at a time, tok/s (the mean of two runs):

| Pack | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| NVFP4 | off (`--spec 0`) | 99 | 97 | 99 |
| NVFP4 | DFlash 2 (`--spec 16`) | 292 | 1,128 | 235 |
| MXFP8 | off (`--spec 0`) | 53 | 52 | 53 |
| MXFP8 | DFlash 2 (`--spec 16`) | 178 | 638 | 127 |

A decode window reads 26.8 GiB of MXFP8 weights where the NVFP4 pack reads 14.6: 18.9 ms a window against 10.1 without
the drafter, 23.6 against 13.2 with it. The drafter's acceptance on the three fixtures is 22%, 97% and 13% with the 8-bit
pack and 19%, 97% and 14% with the NVFP4 pack.

Prompt read, tok/s (`-p`, one run):

| Pack | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 11,218 | 14,940 | 14,554 | 13,496 | 12,356 | 10,170 | 7,484 |
| MXFP8 | 5,443 | 6,271 | 6,220 | 6,063 | 5,823 | 5,283 | 4,452 |

## Presets for the RTX Spark N1X (Emerald)

Two config files beside `basalt_config.qwen4.json`, both checked with `basalt config check`, both started and measured as written
(only the port changed): `basalt_config.muse.json` (262,144 context, `--kv int8`, Emerald's shipped choice) and
`basalt_config.muse.long-context.json` (1,048,576 context, `--kv int8`, `--prompt-a16 all`). The model path is `models/Muse-Glimmer-1.5-30B-NVFP4.basalt`
(relative to the file, as in the other presets). What they set, and what they leave out:

| Key | Value | Why |
| --- | --- | --- |
| `max-running` | 4 | batch windows are sized for it; agents that work side by side each take a slot |
| `spec` | 64 | a request running alone verifies long prompt-lookup copies in 64-row windows (rewrites 211-216 -> 433-448 tok/s); 16 rows a request while several run |
| `gpu-wait` | `lazy` | a decode that spun one core (1.03 cores) uses 0.24-0.27, same speed |
| `reasoning-effort` | `low` | see below |
| `idle-unload` | 1800 | the screen stays on while a model is loaded: after 30 minutes without a request it leaves, see [running](../running.md#the-screen-and-an-idle-model-windows-on-arm) |
| `conversation-cache-mib` / `-disk-mib` | 2048 / 8192 | as `basalt_config.qwen4.json`; a finished turn's conversation is kept for the next |
| `conversation-cache-disk-mib` / `-disk-queue-mib` (the 1M file only) | 16384 / 8192 | a conversation of 1,048,576 tokens takes about 7.2 GiB on disk, and Muse writes it through the queue: with the default queue of 4,096 MiB one above about 560,000 tokens could be lost |
| `vram-reserve-mib`, `ram-reserve-mib` | 1024, 4096 | as `basalt_config.qwen4.json` |
| `prompt-a16` (the 1M file only) | `all` | see below |

Left out because Muse does not take them (the server skips each with a line in the log, so they would only read as if they did
something): `route-coprune`, `route-tail-skip`, `route-prior`, `ple-io`, `embedding-gpu`, `prefill`,
`prompt-cache-every`, `loop-adapter`, `drafter`, `short-read`, `kv-disk`, `kv-resident`, and `resident-budget-gib` (a dense model
has no experts to budget). `drift-guard` is left out too (it changes output). `vision` is left out: add `"vision": "dynamic"` to
the model entry to read pictures and video (the first one reads the tower's weights, 1.6 GiB, into page-locked RAM).

**Which one.** Both files keep `int8` K/V cells. The long-context file takes up to about 0.8 GiB more GPU memory to start (about 19 GiB
after load), for the faster reads and only where that is free, and reads its prompts A16 (`--prompt-a16 all`), which is closer to the model on answers after long documents (KLD 0.0417
against 0.0457, the table under [Arithmetic](#arithmetic)) and slower: a 190,372-token prompt took 127.2 s against 102.2 s without
it. Use it when a conversation needs more than 262,144 positions, and the first file otherwise. On a 37.4 GB GPU share about two
full conversations of 1,048,576 tokens fit beside the model with `int8` (6.9 KiB a position; worked out, not run). For about
four, or for the faster reads, set `"kv": "nvfp4"` (3.7 KiB a position, Meta's recipe; mean KLD 0.0538 against 0.0493, top-1
92.74% against 93.09%) or take `prompt-a16` out. Either change changes the text.

**Reasoning effort.** Muse starts at `xhigh` (strength 512) and every thinking token costs 12-60 ms here. `reasoning-effort`
(model entry or `engine`) sets the effort of a request that names none; a request's own `reasoning_effort` always wins. Three
checkable questions (a clock sum, a divisibility sum, a code task run against tests), temperature 0, on the preset's server:

| effort | tokens (3 questions) | seconds | right |
| --- | ---: | ---: | ---: |
| `low` (the preset's default; a request naming none gets the same) | 1,010 | 12.1 | 3/3 |
| `medium` | 1,610 | 20.3 | 3/3 |
| `high` | 3,850 | 51.4 | 3/3 |
| `xhigh` | 4,208 | 53.3 | 3/3 |

All were right, so on questions this small the higher tiers only cost time (4x the tokens of `low`); the table does not show
what they buy on hard problems, which this test did not measure. Put `medium` or `high` in the entry (or in the request) for hard
reasoning and coding.

**Thinking off.** The template has no off switch, so the server ends the prompt past the reasoning: with the header of the
answer's message or, where tools are offered, with an empty reasoning message. The whole `max_tokens` is then the answer's.
Measured at temperature 0 against `low` (N1X):

| test | off: right | tokens | `low`: right | tokens |
| --- | ---: | ---: | ---: | ---: |
| 36 short questions (facts, sums, sorting, translation) | 36 | 88 | 36 | 2,403 |
| 37 requests with tools | 37 | 2,799 | 36 | 3,500 |
| 16 word problems, "only the final number" | 9 | 34 | 16 | 1,292 |
| the same 16, free to show the steps in the answer | 16 | 1,590 | - | - |

So turn thinking off for quick answers, and ask for `low` where a result needs several steps and the answer must not show them.

**A near-1M read** (`basalt_config.muse.long-context.json`, one request of 899,809 tokens of English documents with two notes
planted at 20% and 80% depth, asked for at the end; one run with Emerald 1.2.0's engine, 2026-12-21): the read took 2,094 s (430 tok/s over the whole read,
which slows as the context grows); both notes answered right; the answer decoded at 28 tok/s. A follow-up in the same
conversation reused 899,807 tokens and began after 1.7 s, decoding at 27 tok/s; an unrelated short request ran at 83 tok/s. GPU
memory 19.0 GiB after load and 25.2 GiB at the most; Windows had 11.7 GiB of RAM free at the least.

### Long reads (Emerald)

The same documents, a new prompt each, on an RTX Spark N1X, one run each (1.2.0: 2026-12-23; 1.3.0: 25 December 2026):

| Prompt | Emerald 1.2.0 | 1.3.0 | 1.3.0, with `--prompt-a16 all` (the 1M file) |
| --- | ---: | ---: | ---: |
| 66,345 tokens | 31.6 s | 24.0 s | |
| 190,372 tokens | 146.6 s | 102.2 s | 127.2 s |

Where a chunk of 2,048 tokens spends its time (ms on the GPU, int8 cells, without `prompt-a16`). "Before the merge" is Emerald's own
attention of 23 December 2026, which Basalt's has since replaced; 1.3.0 was not timed step by step. Only the global layers'
attention grows, with the number of positions before the chunk, so the time of a whole read grows with the square of its length:

| Step | at 8K | at 35K | at 70K | at 131K |
| --- | ---: | ---: | ---: | ---: |
| 13 global layers' attention, 1.2.0 | 73 | 327 | 651 | 1,224 |
| the same, before the merge | 53 | 232 | 469 | 866 |
| 39 window layers' attention, 1.2.0 | 71 | 72 | 71 | 72 |
| the same, before the merge | 56 | 55 | 56 | 54 |
| MLP products | 364 | 367 | 357 | 356 |
| attention products | 95 | 98 | 98 | 99 |
| norms, cache writes, the drafter's rows | 146 | 144 | 138 | 138 |

In a
benchmark of the attention alone the chip draws about 80 W, its power limit, and the attention reaches about 80 TFLOP/s; a loop of
nothing but the same tensor-core products reaches 115-120.

## Not supported

- `--gpu-mode peer`: a dense model has no experts to lend; it runs split.
