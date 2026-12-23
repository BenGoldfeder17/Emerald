# Mistral 5 Nano

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
under the Mistral 5 Ecosystem Open-Weight License, a modified MIT: see the checkpoint's `LICENSE.md` for its commercial
terms): 95B parameters, about 7B active a token, text and images. Runs with the same command as any model:
`basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

The pack is [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

Or build it yourself from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head.
- **Drafter:** the release's MTP block: the anchor's embedding beside the model's last state, one attention and expert
  layer of its own, the same head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- **Prompt:** a long read runs in chunks of up to 16,384 rows, a short one in decode windows. A chunk copies the experts the card
  lacks onto it once, so it pays from 33 rows with every expert on the card, from 321 with some in RAM and from 97 with some on the SSD (the
  file tier), where a chunk of up to 4,096 rows reads only the experts its rows choose: 1,150 to 3,850 of some 5,500 for 170 to
  2,400 tokens on the RTX Spark N1X. A read in windows brings them in one after the other as its tokens need them, at about 13 ms a
  token on text it has not seen. Up to three chunks share a pass (fewer when the card has no room for the extra chunks'
  residual streams, about 0.56 GiB each, or when a full chunk cannot fit and smaller chunks share it). Each layer stages its experts
  once for the pass while each chunk keeps its own residual streams and positions. A short rest behind the last full chunk stays on
  the decode windows.
  With experts on the SSD a pass is up to eight chunks of 4,096 rows: one reading of the experts for 32,768 rows. A longer read goes in
  parts of that size from where it starts, between which a shorter request may take its turn. Where the card has no room for eight
  chunks' streams the parts are shorter, and conversations idle for a while leave the card for them first. A rest of up to 96 rows is
  read with the part before it.
  The MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32 values); the experts are grouped by expert on the
  int8 tensor cores against their MXFP4 bytes in place; the DeltaProduct state is kept as the rows go.
- **Tail checkpoints** (`--prompt-cache-tail N`, default 2, `0` = off): the running state is also kept shortly before the end of a prompt,
  so another chat with the same document and another question reads only what follows. A read of 256 rows or more does not stop
  for it, because a stop costs one more pass over the experts off the card: it keeps the state 64 rows before the prompt's end, from
  where windows read a short question, and a second one for a longer question: 256 rows before the end from 512 fresh rows, 2,048
  from 8,192. The end of a long system prompt (`--prompt-cache-root`) and a picture's edges are kept the same way, without a stop. Inside
  the chunk that holds such a point only the DeltaProduct scan runs in parts, and the read gives the same bits as
  without it (checked on whole prompts of 899 to 22,222 tokens). Each point is 30 MiB, in the checkpoint pool and in every copy of
  the conversation in RAM or on disk; where the card has no room for it the read goes on without.
  An answer that goes on from a checkpoint reads the rest in other chunks, or in decode windows, than a whole read did. They round
  differently, so its wording can differ.
- **Beside running requests:** the other replies write inside a pass, between its chunks and while the SSD reads. They get about a third
  of the time of a read that takes several parts and a fifth of a shorter one's (`--exp read_turn_ms=0`: they wait for the end of each
  part). The pass keeps its buffers and its staging meanwhile, so nothing is read twice; the experts keep their places until it is over, and
  the read's bits are those of a read alone. Two replies streaming while a prompt is read, on the N1X laptop at the shipped preset, one run each:

  | Prompt, tokens | Longest pause of the replies | First token of the prompt's answer | Both replies meanwhile, tokens a second |
  | ---: | ---: | ---: | ---: |
  | 665 | 0.8 s (4.0 waiting for the read) | 4.6 s (4.1) | 5 (2) |
  | 2,069 | 0.8 s (4.9) | 5.6 s (5.0) | 7 (2) |
  | 62,020 | 0.8 s (10.1) | 43.9 s (53.3; alone 29 to 34) | 12 (11) |

- **Between requests:** with two or more slots a request also goes on from a checkpoint in another slot, even while that slot writes:
  the cells before a checkpoint never change, and the card copies them (2 to 5 ms for 500 to 9,000 rows, longer when a running window is waited for). With the experts held in place a
  copied start gives the same bits as going on in the slot that read it.
  On the N1X laptop at the shipped preset, seconds to the first token, for a first question about a document and a second one in a new chat:

  | Document, tokens | First question | Second question |
  | ---: | ---: | ---: |
  | 635 | 3.8 | 1.1 |
  | 980 | 3.8 | 1.0 |
  | 2,145 | 4.6 | 1.6 |
  | 9,130 | 7.9 | 1.9 |
  | 56,575 | 27.2 | not measured with the checkpoint 64 rows back |

  The second question had fewer than 64 tokens here. A longer one starts from the second checkpoint and takes a pass, 2.5 to 3.3 s.
- **Decode:** windows of up to 16 rows. The projections read their weights once a window, the experts run grouped by
  expert, the attention splits each row's chosen keys in chunks and merges them, so a row's result does not depend on the
  rows beside it: drafting gives plain decoding's tokens.
- **Repeatable text:** on an integrated GPU (the RTX Spark N1X) the card computes every expert, wherever it is kept, so an
  expert that changes its place changes no text. At temperature 0 the same request, read from its start, gives the same text. Checked with
  `reasoning_budget_tokens: -1`: prompts of up to 1,616 tokens alone, again and beside four others, also after another start with 100 instead of 257 of
  512 experts a layer on the card; two prompts of 8,400 tokens alone and, after another start, beside three replies being written. Not checked:
  longer prompts, and a card so short of room that a prompt is read in narrower chunks or in decode windows (the log then says "short for wider" or
  "reading in decode windows"), which can round differently.
  With the thinking limit that `max_tokens` sets, the cut can fall some tokens late, and the answer after it can differ ([thinking](../configuration/sampling.md#thinking)).
  What the engine has read before can still matter. A request that goes on from a kept state reads only the rest, in other pieces than a read
  of the whole, and the pieces round differently:
  - Another question about a document it already read goes on from a tail checkpoint. `"prompt-cache-tail": 0` in the model's entry prevents this
    case: each new question then reads its document again, so it takes as long as the first one (table above).
  - A chat goes on from its kept state. The same history of more than 96 tokens read anew, after a restart or after the state was dropped, can get another
    answer (1 of 1 did, after 437 characters).
  - A system prompt of `--prompt-cache-root` tokens or more that was read before for another request: the read goes on from its end, where a
    first read runs through it.

  `"prompt-cache": 0` in the model's entry reads every prompt from its start, so none of this happens. Every turn of a chat then waits for the whole
  history: 14 s instead of 3 s for the second turn of one with 1,800 tokens on the N1X laptop.

  On a card with memory of its own the CPU computes the experts in RAM and rounds differently, so there a reply repeats only while
  no expert changes its place (`--diag-tier-frozen --diag-tier-ram 0`, and `--diag-tier-vram 250` to compare two starts).

## Memory

The projections, the head and the caches sit on the main card. The embedding stays in RAM. With ample RAM, the card
can cache copies of experts held in RAM (about 270 of 512 a layer on a 32 GB card). With less RAM, the shared expert
tier can give some experts a permanent home on the card.

If the startup log shows expert homes on the main card and long prompts fall back to decode windows, a smaller
`--expert-cache` can leave room for prompt staging. This can move more experts to the file tier and slow decode.

- **Decode:** the card computes its resident experts from a table of their weights. Rows routed to the CPU pool go
  through mapped memory while the card computes its own. When there is room for copies, experts a conversation keeps
  routing to can replace cached copies of experts it stopped using.
- **Decode on one memory:** the RTX Spark N1X's GPU reads page-locked Windows RAM itself (130 to 160 GB/s, its own share 230 to 270), so there the card computes
  every expert. Those in the RAM tier are read where they are. One that only the SSD holds is first copied to a
  page-locked place. With `--resident-budget-gib 6` there are 160 of them (510 MiB), one for each expert a window of 16 rows can name. They
  are part of `--resident-budget-gib` and take at most an eighth of it, but never fewer than 64 places. A layer that needs more
  such experts than there are places asks for the next ones as soon as it has computed the first. The CPU pool computes experts only when
  Windows does not lock the memory for the places; the log warns then.
- **Prompt:** a chunk reads every expert on the card. Each layer's off-card experts are copied to staging on the card
  two layers ahead of the products. Those only the pack holds are read around the file cache into 204 MiB of page-locked RAM first,
  neighbours in the file as one read, because Windows runs such reads of a mapped file one at a time (`core::BankReads`): 3.4 to
  3.6 GB/s here. A pass of several chunks reads all of them ahead, 17 GiB in 5 to 6 s; a pass of one chunk waits for each layer's router and reads
  the experts it chose, the likeliest already on their way. The log says what a pass read. Experts on a second card travel directly when peer access and a test copy succeed,
  otherwise through a page-locked host buffer. The expert hidden rows reuse the mixer's projection buffer, and DeltaProduct and
  sparse attention share scratch because only one runs in each block. The buffers and staging can borrow VRAM from
  cached copies until decode starts. Expert homes stay in place. If even a 512-row chunk cannot fit, the engine
  returns the borrowed memory and reads the remaining rows in smaller decode windows. This is slower and logs a warning.
  When experts keep homes on the main card, the tier reserves room for at least an 8,192-row chunk plus the staging of
  the experts off the card (two layers' copies ahead), as DeepSeek41 and ERNIE55 do for their homes, and
  elastic KV growth leaves that room free above `--vram-reserve-mib`, less what an open prompt's buffers already hold;
  16,384-row chunks run when more free memory is available. On a card where the reserve does not fit beside every
  expert, fewer experts keep VRAM homes and the rest move to RAM or the file tier; `--expert-cache` still caps the homes
  exactly. A card holding only copies keeps no such room: a prompt borrows the copies.
- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer (the MTP block's too) keeps
  one FP8 row of 528 bytes and one indexer row of 132 bytes a position. The pool's cells take about 6.4 KB a position:
  16,384 positions 106 MiB, 262,144 positions 1.6 GiB, 1,048,576 positions 6.4 GiB, besides 201 MiB of state a slot.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8. What the cells take comes out
  of the copies: at 16,384 positions the card holds 270 of 512 experts a layer, at 1,048,576 positions 209.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs. When RAM holds all experts and only some copies fit back
  after a prompt, the tier leaves room for kernel modules without reserving the session a second time.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.
Consecutive user messages are one `[INST]` turn and consecutive assistant messages one reply, their texts a blank line
apart. A user turn of text and then one picture is rendered with the picture first. A system message after the first is a
`[SYSTEM_PROMPT]` of its own in its place, also after a reply or a tool result, where the release's tokenizer refuses one. After a reply,
in 12 conversations whose instructions change, 11 replies followed the change, as many as when it is glued to the user's message
(N1X, temperature 0, effort `low`).

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Tool calls: one `[TOOL_CALLS]name[ARGS]{json}` per call, several in one reply; the reply's thinking comes back as
  `reasoning_content` and the calls as `tool_calls`, whole or streamed. `tool_choice` `required` or a named function opens the
  call for the model; `none` leaves the tools out of the prompt.
- Structured output: a `json_schema` response format writes the request's schema into `[MODEL_SETTINGS]` beside the effort,
  and `json_object` the schema of any object or array, as the release's tokenizer does. The grammar holds the reply to the
  format as before.
- Stops: `</s>` ends a reply. Sampling options are the server's (`temperature`, `top_p`, `min_p`, `seed`, penalties, `logit_bias`,
  `stop`); greedy is `temperature` 0.

## Vision

`--vision dynamic` is the one image mode: the encoder runs in the engine, on the main card. The first picture reads its
weights (3.1 GiB) into page-locked RAM ([when they leave it](../running.md#vision---vision)); a picture borrows up to 0.85 GiB of the card from the expert copies while it is encoded and gives them back
when the answer starts. `--vision cpu` and a GPU number (the sidecar) are refused; without `--vision` a request with an image
gets a 400. A picture is read at its own aspect ratio, up to 1,540 pixels a side, one row of the model's width for each 28 x 28
pixel cell, so a 448 x 336 picture is 192 rows plus 12 line breaks, and a 1,316 x 1,080 one about 1,900.

A picture is read in one pass with the text around it, and so are several pictures. On the N1X laptop with `resident-budget-gib` 2, seconds to
the first word of the reply (one run each):

| New in the prompt | Tokens read | Seconds |
| --- | ---: | ---: |
| the first request after a start: a system prompt and a picture of 1,024 x 640 | 3,329 | 7.7 |
| a picture of 1,024 x 640 behind that system prompt | 889 | 4.7 |
| a picture of 1,920 x 1,200 behind it | 1,977 | 6.5 |
| a picture of 1,920 x 1,200 alone | 1,992, 1,988 | 6.8, 6.1 |
| three pictures of 1,024 x 640 | 2,652 | 7.1 |
| another question about a picture already read | 9 | 0.7 |

Of the 6 to 7 seconds for a large picture the encoder takes 1.1 to 1.2, the experts from the SSD about 4.

Checked on a short set of pictures (shapes and colours, printed text, a chart, a CPU graph, a diagram, a 56-pixel square): every
answer names what the picture shows; two pictures in one turn keep their order; a picture in an earlier turn is answered from two
turns later; decode speed after the pictures is within a few percent of what it was before them. `tools/mistral5_vision_gate.py`
runs them against a server; the encoder's rows against a float32 reference of the tower
([precision](../precision/mistral5.md#where-each-stage-rounds)) with `tools/mistral5_vision_parity.py`.

## Long prompts

A passphrase hidden in numbered filler text and asked for at the end came back exactly at about 100K, 250K and 1,035,000
tokens of prompt (at 10%, 50% and 90% of the filler at the first two, 30% at the last), greedy, with `--max-context` set to the
length. `tools/mistral5_long_gate.py` runs it against a server. The DeltaProduct layers carry no cache that grows with the
context, and each sparse attention layer reads its best 2,048 keys, so a long read costs the cells above and a prompt-read
rate that falls with the length.

## Two cards

`--gpu-mode peer` puts the experts' blocks of layers on up to five peer cards beside the main one; the speed tables below
use one peer. A layer split (`--gpu-mode split`) is not available, and a start that asks for it or for a seventh card is refused.
A peer trades activations with the main card over PCIe on every token, so its link sets what it adds: the tables below have
both cards on PCIe 5.0 x8, where the peer adds about 7% to conversation decode, and a [community run](../community.md) with the
peer on PCIe 4.0 x4 (6.8 GB/s) decoded 17% slower than the main card alone.

On Windows the RAM experts are pinned through host VMM, and the shared mapping's limit follows the cards' free memory
(`(free - 512 MiB) x 24`). A peer filled to its reserve leaves room for only part of the RAM tier, and the layers left pageable
are copied to the main card at about half the rate in every prompt chunk and keep their experts on the CPU in decode. So with
one peer and the default `--peer-reserve-mib`, the start leaves the peer enough extra headroom for the limit to cover the RAM
tier, or as much of it as the host budget allows (the log line `peer headroom for prompt copies: N MiB extra`). On two 16 GB
cards that is about 550 MiB, 174 fewer experts on the peer. An explicit `--peer-reserve-mib` is used as given.

## Flags

- `--max-context N`: default 32,768, 1,024 up to 1,048,576 (the model's training length; there is no scaling to go past it).
- `--spec N`: the verify window with the MTP drafter (default 4: the anchor and three drafts); below 2 the drafter is off
  and not loaded.
- `--kv fp8|int8`: the attention cache's rows (default fp8).

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, the default `--max-context`, one request at a time, each row a cold engine (the mean of
two runs). RTX 5090 at 400 W alone, and with an RTX 5060 Ti at 180 W as a peer (`--gpu 0,1 --gpu-mode peer`).
Decode, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Cards | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| 5090 | off (`--spec 0`) | 204 | 203 | 203 |
| 5090 | MTP (`--spec 4`, the default) | 283 | 447 | 268 |
| 5090 + 5060 Ti | off (`--spec 0`) | 215 | 207 | 215 |
| 5090 + 5060 Ti | MTP (`--spec 4`, the default) | 302 | 435 | 302 |

Prompt read, tok/s (the same tool and flags, `-p 16384` and `-p 65536`):

| Cards | 16K tokens | 64K tokens |
| --- | ---: | ---: |
| 5090 | 11,620 | 11,956 |
| 5090 + 5060 Ti | 11,588 | 11,991 |

The second card raises decode; the prompt read is the same within the run-to-run spread, and the drafted conversation rows move
about 5% between two runs.

The 5060 Ti alone (`--gpu 1`, same flags) decodes 65 / 67 / 65 tok/s without the drafter and 80 / 143 / 79 with it, and reads a
16K prompt at 3,899 tok/s.
