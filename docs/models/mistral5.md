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
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and the vision tower: BF16 as
  stored. Norms, convolutions, residual logits and router biases: F32. On the card all but the embedding and the vision tower lie in one block of 4.29 GiB, aligned to 256 bytes.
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
- **Head:** the final norm and an untied output head. A one-request decode window that needs only a greedy pick, a list of
  at most 64 tokens, or a `min_p` of 0.001 or more with no `top_k` and no `top_p`, scores every row from a 2-bit copy (240 MiB
  on the card), then exactly the rows that can be picked, with a margin ([precision](../precision/mistral5.md)).
  Other requests, batch windows, log probabilities and grammar redraws read the whole head. The start skips the copy where
  the experts, or a given `--expert-cache`, would not fit beside it.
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
  the decode windows. A last piece above that, of up to 4,096 rows, is not counted among the three chunks: it joins the
  read's last pass as one more chunk with a stream of its own sized to it (at most about 0.14 GiB).
  With experts on the SSD a pass is up to eight chunks of 4,096 rows: one reading of the experts for 32,768 rows. A longer read goes in
  parts of that size from where it starts, between which a shorter request may take its turn. Where the card has no room for eight
  chunks' streams the parts are shorter, and conversations idle for a while leave the card for them first. A rest of up to 96 rows is
  read with the part before it.
  The MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32 values); the experts are grouped by expert on the
  int8 tensor cores against their MXFP4 bytes in place; the sparse attention reads each row's keys with a decode window's arithmetic
  ([precision](../precision/mistral5.md)); the DeltaProduct state is kept as the rows go.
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
  the read's bits are those of a read alone. Two replies streaming while a prompt is read, on the N1X laptop at the shipped preset, one run each (a build of 23 December 2026):

  | Prompt, tokens | Longest pause of the replies | First token of the prompt's answer | Both replies meanwhile, tokens a second |
  | ---: | ---: | ---: | ---: |
  | 665 | 0.8 s (4.0 waiting for the read) | 4.6 s (4.1) | 5 (2) |
  | 2,069 | 0.8 s (4.9) | 5.6 s (5.0) | 7 (2) |
  | 62,020 | 0.8 s (10.1) | 43.9 s (53.3; alone 29 to 34) | 12 (11) |

- **Between requests:** with two or more slots a request also goes on from a checkpoint in another slot, even while that slot writes:
  the cells before a checkpoint never change, and the card copies them (2 to 5 ms for 500 to 9,000 rows, longer when a running window is waited for). With the experts held in place a
  copied start gives the same bits as going on in the slot that read it.
  On the N1X laptop at the shipped preset (1.3.0, 25 December 2026), seconds to the first token, for a first question about a document and a
  second one in a new chat:

  | Document, tokens | First question | Second question |
  | ---: | ---: | ---: |
  | 635 to 638 | 3.5 to 4.3 | 0.6 to 0.9 |
  | 980 | 3.6 | 0.6 |
  | 2,145 | 4.6 | 1.0 |
  | 9,130 | 6.2 | 1.1 |
  | 39,144 | 15.9 | 0.8 |
  | 58,533 | 17.6 | 1.2 |

  The second question had fewer than 64 tokens here. A longer one starts from the second checkpoint and takes a pass, 2.5 to 3.3 s (a build of 23 December 2026).
- **Decode:** windows of up to 16 rows. The projections read their weights once a window, the experts run grouped by
  expert, the attention splits each row's chosen keys in chunks and merges them, so a row's result does not depend on the
  rows beside it: drafting gives plain decoding's tokens.
- **Repeatable text:** on an integrated GPU (the RTX Spark N1X) the card computes every expert, wherever it is kept, so an
  expert that changes its place changes no text. At temperature 0 the same request, read from its start, gives the same text. Checked with
  `reasoning_budget_tokens: -1`: prompts of up to 1,616 tokens alone, again and beside four others, also after another start with 100 instead of 257 of
  512 experts a layer on the card; two prompts of 8,400 tokens alone and, after another start, beside three replies being written. Not checked:
  longer prompts, and a card so short of room that a prompt is read in narrower chunks or in decode windows (the log then says "short for wider" or
  "reading in decode windows"), which can round differently.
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
  For sustained drafting on one discrete GPU with a single slot and automatic placement, spare VRAM can
  temporarily hold the drafter's remaining RAM experts, then those of up to four early routed layers.
  Each layer switches over after its copies finish. Prompt staging, KV pressure and sleep return the space.
  Fixed expert placement, file-backed experts and `--reproducible` disable these copies.
- **Beside the homes, on one memory with experts on the SSD:** the card's room that a prompt will need for its buffers and the caches for
  their cells holds experts while the model writes: about 54 a layer more than the 259 to 264 homes on the N1X laptop at the shipped preset. An
  expert with such a copy gives its RAM place to the next one the SSD brings, so card and RAM together hold up to 378 of 512 a layer. A
  prompt, a picture or a growing conversation closes as many of these slots as it needs, the same number in every layer: about 30 for a
  read in one chunk, 45 for 8,500 tokens. The experts looked up most keep theirs, and the slots open again behind the read. The log says so:
  `keeps 27 of 54 slots a layer beside its homes`, `27 opened again`. The experts that the end of a prompt chose most and that only the SSD
  holds take the RAM places of those it chose less, so the answer finds them in memory; not while other requests write beside the read.
  640 MiB beside `--vram-reserve-mib` stay free: another program can then take 1.5 GiB of the card before Windows' RAM gives any, and what
  it took is free again within a quarter of a second while the model writes, half a second between requests. A minute after the last
  request the slots close, and the next request opens them again. Windows charges them to RAM plus page file: they open only while that
  leaves 10 GiB, and close when less than 6 GiB are left. The first 23 a layer do none of this. They close for the model's own needs
  alone, so that the next request finds room beside other programs. With `--diag-tier-frozen`, a second card or a GPU with memory of
  its own the copies are the RAM tier's, 23 a layer here, and close as a whole.
- **Prompt:** a chunk reads every expert on the card. Each layer's off-card experts are copied to staging on the card
  two layers ahead of the products. Those only the pack holds are read around the file cache into 204 MiB of page-locked RAM first,
  neighbours in the file as one read, because Windows runs such reads of a mapped file one at a time (`core::BankReads`): 3.4 to
  3.6 GB/s here. A pass of several chunks reads all of them ahead, 17 GiB in 5 to 6 s; a pass of one chunk waits for each layer's router and reads
  the experts it chose, the likeliest already on their way. The log says what a pass read. Experts on a second card travel directly when peer access and a test copy succeed,
  otherwise through a page-locked host buffer. When direct peer copies are active, staging uses `cudaMalloc` memory outside   the borrowed arena when free memory above the tier floor allows it, falling back to the borrowed arena when memory is tight.
  The expert hidden rows reuse the mixer's projection buffer, and DeltaProduct and
  sparse attention share scratch because only one runs in each block. The buffers and staging can borrow VRAM from
  cached copies until decode starts. Expert homes stay in place. If even a 512-row chunk cannot fit, the engine
  returns the borrowed memory and reads the remaining rows in smaller decode windows. This is slower and logs a warning.
  When experts keep homes on the main card, the tier reserves room for at least an 8,192-row chunk plus the staging of
  the experts off the card (two layers' copies ahead), as DeepSeek41 and ERNIE55 do for their homes, and
  elastic KV growth tries to leave that room free above `--vram-reserve-mib` (less what an open prompt's buffers already
  hold), shrinking cached copies first, and uses that room down to `--vram-reserve-mib` rather than refusing a
  conversation when no borrowable copies remain. Beside other conversations a running reply does so once no idle one is left to move
  out: beside a program that holds GPU memory it writes on, and the next long prompt is read in narrower chunks or decode windows;
  16,384-row chunks run when more free memory is available. On a card where the reserve does not fit beside every
  expert, fewer experts keep VRAM homes and the rest move to RAM or the file tier; `--expert-cache` still caps the homes
  exactly. A card holding only copies keeps no such room: a prompt borrows the copies.
  For text-only loads with one GPU and one running slot, if even two layers of staging cannot fit after loading the weights,
  the planner skips the prompt reserve and can keep expert homes for decode. Prompts then use decode windows.
  The context budget and VRAM floor still apply. With `--vision dynamic`, the planner keeps the staging reserve
  because the image encoder can borrow VRAM from expert copies but cannot borrow it from fixed homes.
- **Repeated documents** can use one extra checkpoint in a single text session with room for at least four checkpoints
  (`--prompt-cache` at least 4) and `--prompt-cache-root` from 1 to 256. On the first read of a single user turn, the
  server saves the prefix through the newline before a final line of 4 to 64 tokens that contains `?` or starts
  with `Task:`, `Query:` or `Request:` followed by one space and text, as in `Task: Return the invoice total.` The prefix must
  span at least 384 tokens from the user marker and the newline must end a token. After restoring a system prompt of
  at least 256 tokens, the server saves a repeated prefix of at least 256 more tokens when the changed suffix is
  1 to 128 tokens long. A later question can reuse that prefix if the tokens match exactly. This uses an existing cache slot and can change
  prompt chunk boundaries, so reproducible mode skips the extra checkpoint.
- **Edits near the end of a document** can reuse an earlier pass with `--late-edit-checkpoint` (off by default).
  This requires the repeated-document settings above, a spare checkpoint block, no separate system checkpoint
  and no RAM or disk conversation tier. On a first read from the start, the server can save one completed pass
  covering at least 32,768 tokens with 8,192 to 49,152 tokens left before the question. This adds a synchronous
  copy of the running state to host memory even if the document is never edited. The server also keeps the
  prefix IDs. After an edit beyond that point the unchanged prefix can be restored and the revised document
  reused for another question. With the option off, ordinary document checkpoints work as before.
- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer (the MTP block's too) keeps
  one FP8 row of 528 bytes and one indexer row of 132 bytes a position. The pool's cells take about 6.4 KB a position:
  16,384 positions 106 MiB, 262,144 positions 1.6 GiB, 1,048,576 positions 6.4 GiB, besides 201 MiB of state a slot.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8. With one slot on one card
  or in tensor mode, automatic expert copies can use the space for cells beyond the default context until the conversation
  needs it. The engine checks that the full context fits at startup. Fixed placements and expert homes still reserve the
  full amount.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs. When RAM holds all experts and only some copies fit back
  after a prompt, the tier leaves room for kernel modules without reserving the session a second time.

### Lending VRAM

With one running slot and a segmented, unfrozen expert cache, the server advertises `vram.elastic` in
`GET /v1/status`. Send `{"reserve_mib": 5376}` to [`POST /v1/vram`](../running.md#lending-vram-post-v1vram)
to ask for 5376 MiB of free space on the main card. Wait for the resize to apply before starting the other
workload. Send `{"reserve_mib": null}` after it finishes to return to the startup reserve.

Raising the reserve above the startup value first backs the slot's full context. A large context leaves fewer
expert copies to lend and can make the request too large. While the reserve is raised, prompt staging borrows
from the remaining copies one layer at a time. Long prompts can slow down or fall back to decode windows.
The reserve is a free-memory target at resize time. Other processes can use that memory.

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
- `[THINK]` and `[/THINK]` open and close the reasoning only as the model's own tokens. A reply that quotes them as ordinary
  characters keeps them as text, in the answer as in the reasoning, and a limit on the thinking counts past them.
- Tool calls: one `[TOOL_CALLS]name[ARGS]{json}` per call, several in one reply; the reply's thinking comes back as
  `reasoning_content` and the calls as `tool_calls`, whole or streamed. `tool_choice` `required` or a named function opens the
  call for the model; `none` keeps the tools in the prompt and asks for an answer without them ([API](../api.md)). When the request offers no tools, a call stays in the
  thinking or answer as text. In a stream, each call is sent when the next call
  starts or the reply ends. At a normal stop, missing or malformed arguments, including non-finite numbers and a key
  repeated in one object, fall back to answer text, as does a call naming no tool of the request. If all calls were
  rejected and one swallowed a second `[TOOL_CALLS]` and `[ARGS]` control-token
  header, the server leaves the rejected calls out of the retry prompt, keeps the preceding reasoning and prose,
  and asks the model to try again once. Neither fragment runs. A valid call anywhere in the reply prevents the retry.
  The retry needs room for the note and at least 64 more tokens, with no forced call or stop strings.
  If the retry stops or hits the token limit without an answer or a call, the original rejected text appears once.
  If the server already closed the thinking block, it keeps the text fallback. Quoting the same characters
  as ordinary text is fine.
  The server drops a call cut short by the token cap. A call with no parameters needs an explicit `{}`.
  While a call is buffered, Chat Completions sends empty deltas and Messages sends `ping` events to keep the stream alive.
- A call without its opener: behind a late system message (hook output, token counts), the model sometimes writes
  `name[ARGS]{json}` and leaves `[TOOL_CALLS]` out. It writes the same tokens for a call it means and for one you only asked to see
  or told it not to make. So such a reply never runs as it stands. When it is the whole answer, the name is an offered tool, `[ARGS]`
  is the model's own token and the object is valid and has every required argument, the server asks the model once: call the
  tool now if you mean it, answer in words if not. You get the second reply in its place, a call or words. Its thinking follows
  the thinking of the first in `reasoning_content`.
  - Without a second reply you get the first text, as in 1.3.2: with stop strings, a forced call or too little room, when the server
    has closed the thinking, and when the second try brings no answer and no call.
  - Streamed on an N1X, four requests at a time: a short example lost its call as text in 2 of 60 replies before and in none of
    60 now, and one with a JSON system message in 8 of 8 before and none of 8 now. The second reply took 18 to 39 s in the first
    example and 8 to 45 s in the other, because the model thinks again. The question names a system message that stands right before the
    reply: with it the call kept the index which that message asks for in 11 of 11 replies, without it in 1 of 11.
  - When the user had forbidden the call or only wanted to see it (72 replies, a JSON system message last), the model was asked in 3
    and answered in words each time. In 3 others it wrote a proper call by itself, which runs in every version. When a system message
    right behind a tool's result forbade every tool, it called one in 12 of 21 replies by itself, and in 5 of 20 after it was
    asked. The question is no safeguard: keep your program's confirmation on for tools that change things.
  - With anything behind the object, another call included, nothing is asked: it stays text, and only the proper call runs. So when
    several calls come at once and only the first lacks its opener (2 of 60), that first one still arrives as text.
- Behind a system message that follows a tool's result, the model often skips its thinking (19 of 60 replies) and follows the
  message less: it kept to an operator's policy sent there as a system message in 4 of 20 replies, and in 17 of 20 when the same
  words were the user's text.
- Claude Code sends hook output and token counts as such system messages. This makes it send them as the user's text in
  `<system-reminder>` tags (tried with 2.1.358): a file `mistral5.json` with
  `{"modelPicker": {"options": [{"model": "Mistral-5-Nano-Preview", "behavesAs": "claude-opus-4-7"}]}}`, then
  `claude --model Mistral-5-Nano-Preview --settings mistral5.json`. In that form 30 of 30 replies to the short example began with
  their thinking and made a proper call. The setting also makes Claude Code's own system prompt four times as long (29,000
  characters; `CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT=1` keeps it at 7,000) and its default effort `xhigh`, which is `max` here; `--effort high` sets it back.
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

A picture is read in one pass with the text around it, and so are several pictures. On the N1X laptop, seconds to the first word of the reply
(1.3.0, 25 December 2026, the shipped preset with `--vision dynamic`; the rows marked * are of a build of 23 December with
`resident-budget-gib` 2, one run each):

| New in the prompt | Tokens read | Seconds |
| --- | ---: | ---: |
| the first request after a start: a system prompt and a picture of 1,024 x 640 | 3,329 | 7.5 to 7.6 |
| a picture of 1,024 x 640 alone | 902 | 3.5 |
| a picture of 1,024 x 640 behind that system prompt * | 889 | 4.7 |
| a picture of 1,920 x 1,200 behind it | 1,977 | 5.3 to 5.5 |
| a picture of 1,920 x 1,200 alone | 1,983 | 5.1 |
| three pictures of 1,024 x 640 * | 2,652 | 7.1 |
| another question about a picture already read * | 9 | 0.7 |

On the build of 23 December a large picture took 6 to 7 seconds: the encoder 1.1 to 1.2 of them, the experts from the SSD about 4.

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

`--gpu-mode peer` puts the experts on up to five peer cards beside the main one; the speed tables below use one peer. With
one peer it holds every layer's experts it has room for. With two or more, each peer holds a share of every layer's experts, the
bytes it would hold in a block of layers, so a layer's work runs on all the peers at once. A layer split (`--gpu-mode split`) is not available, and a start that asks for it or for a seventh card is refused.
A peer trades activations with the main card over PCIe on every token, so its link sets what it adds: the tables below have
both cards on PCIe 5.0 x8, where the peer adds about 7% to conversation decode, and a [community run](../community.md) with the
peer on PCIe 4.0 x4 (6.8 GB/s) decoded 17% slower than the main card alone.

`--gpu 0,1 --gpu-mode tensor` splits every layer between two cards ([tensor mode](../configuration/gpus.md#tensor-mode)): half
the DeltaProduct heads and half the sparse attention's query heads on each (the KV and indexer rows whole on both), half the
MLP and shared-expert rows, the latent up-projection by its inner dimension, and the output head in 128-row stripes. The
draft head is split the same way, its spare context rows on the second card. Each routed expert lives whole on one card or
the other (the hot ones, half the drafter's layer on each), every expert stays in pinned RAM, and the first card's CPU pool
computes the ones neither card holds. Both cards read every token; the sums cross over P2P, or pinned host memory when CUDA
reports no peer access (`--diag-tensor-link host|p2p` picks one). It runs one slot (`--max-running 1`), no batch windows,
no `--vision` and no `--kv-pool`; with the drafter it needs the subset draft vocabulary (not `--draft-vocab none`).
`mistral5_tp2_parity <pack>` checks it against one card (it skips without two GPUs).

On Windows the RAM experts are pinned through host VMM, and the shared mapping's limit follows the cards' free memory
(`(free - 512 MiB) x 24`). A peer filled to its reserve leaves room for only part of the RAM tier, and the layers left pageable
are copied to the main card at about half the rate in every prompt chunk and keep their experts on the CPU in decode. So with
one peer and the default `--peer-reserve-mib`, the start leaves the peer enough extra headroom for the limit to cover the RAM
tier, or as much of it as the host budget allows (the log line `peer headroom for prompt copies: N MiB extra`). On two 16 GB
cards that is about 550 MiB, 174 fewer experts on the peer. An explicit `--peer-reserve-mib` is used as given.

With ample RAM the main card holds copies only, made from RAM. Beside a peer, RAM also holds the hottest experts the peer homes, as many a
layer as the main card has copy slots and the free RAM at the start has room for, so every copy slot fills and the main card serves more
lookups itself. That takes more RAM (the start line "RAM expert tier" gives it); a start with less free RAM holds fewer, and says so.

## Flags

- `--max-context N`: default 32,768, 1,024 up to 1,048,576 (the model's training length; there is no scaling to go past it).
- `--spec N`: the verify window with the MTP drafter (default 4: the anchor and three drafts); below 2 the drafter is off
  and not loaded. With one slot and three drafts, greedy lookup can use a longer window when the KV pages are
  already mapped. On one card it can propose up to 31 tokens from a matching suffix or a repeating sequence in
  the reply, including cycles and numbers that advance by a constant step. Unless `--reproducible` is set,
  a repeating row can also follow the numeric tokens in the last 2,048 prompt tokens when the previous
  three identify a unique next numeric token. For a table with several changing fields, three completed
  rows can identify the input columns in the last 4,096 prompt tokens. The mapping must be unique and
  agree with the start of any unfinished row. The model verifies every token and keeps only the matching
  prefix. Sampling and grammars keep the ordinary window.
- `--kv fp8|int8`: the attention cache's rows (default fp8). A chat saved on disk in the other format is read anew.
- `--diag-tensor-link host|p2p`: with `--gpu-mode tensor`, the link the two cards' sums use (default: P2P when both cards
  have peer access, else host memory).

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, the default `--max-context`, one request at a time, each row a cold engine (the mean of
two runs). RTX 5090 at 400 W alone, and with an RTX 5060 Ti at 180 W as a peer (`--gpu 0,1 --gpu-mode peer`).
Decode, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Cards | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| 5090 | off (`--spec 0`) | 269 | 269 | 271 |
| 5090 | MTP (`--spec 4`, the default) | 401 | 1,770 | 372 |
| 5090 + 5060 Ti | off (`--spec 0`) | 255 | 255 | 252 |
| 5090 + 5060 Ti | MTP (`--spec 4`, the default) | 366 | 1,222 | 367 |

Prompt read, tok/s (the same tool and flags, the default drafter, `-p 16384` and `-p 65536`):

| Cards | 16K tokens | 64K tokens |
| --- | ---: | ---: |
| 5090 | 14,565 | 15,986 |
| 5090 + 5060 Ti | 13,730 | 15,894 |

The 5090 alone is the faster choice on this PC, whose RAM holds every expert: the smaller second card slows decode and the 16K
read. Drafted conversation rows move by about 5% between two runs.

The 5060 Ti alone (`--gpu 1`, same flags) decodes 87 / 86 / 87 tok/s without the drafter and 115 / 503 / 109 with it, and reads a
16K prompt at 5,627 tok/s.
