# Continuous batching

How a model's requests share the card without fixed slots, for engine contributors: requests are admitted as the KV pool
has room, prompts read beside running requests' windows, and a short pool preempts the newest request instead of ending
one. It builds on [batched decoding](batching.md): the rounds, the driver and the row-tagged window are those.

## What changes for a model

- **Slots are state slots.** A model whose sessions back their cells from a pool (`ModelSession::kv_back`) has slots that
  cost their recurrent state and small buffers alone. Such an engine says `continuous=1` and runs every request in a slot,
  a lone one too (its window is the solo window), so no request moves between the solo session and a slot.
- **A slot costs nothing idle.** A session's own device buffers (the dense stack's recurrent state, Gemma 4's window rings
  and logits) are a fixed region of the pool (`core::PooledKv::add_fixed`), mapped with its first position and given back
  with its last; its window graphs go with them and are counted in the pool's budget meanwhile (`PooledKv::set_unmapped`).
  Rows that live only until a window's commit (the dense stack's GDN rows) sit in the model-wide window scratch.
- **Cells in one range.** The dense stack lays a session's per-position caches out side by side in one range
  (`PooledKv::add_cells`): every KV kernel takes the cell stride (`kernels::KvInt8::cs`, `kv_cells.cuh`), and the range maps
  one allocation granule for every granule's worth of positions, not one granule of every cache. A running slot costs its
  region and one granule.
- **Slots from `--max-running`.** A served start runs `--max-running` slots (vLLM's `max_num_seqs`), one when it is not set,
  up to the model's `max_slots`; a model whose slots come from its pool says so (`ModelAdapter::pooled_slots`) and runs even
  one slot over the pool. The engine makes them on one card or several alike while the pool still holds one conversation of
  the whole context: single-stream context never shrinks for slots. Requests past the slots, or past the pool, queue. A slot's own memory comes
  from the pool when it first holds a position, never at start, so a start's placement (the expert tiers, the RAM floor) is the
  one-slot placement. A frozen expert tier (`--diag-tier-frozen`) cannot lend its slots to a slot that starts later, so Mistral 5 keeps
  every slot's state free at the start of a frozen tier instead.
- **Batch windows sized by the slots.** Every model sizes its batch windows, and the buffers that hold a window's rows (the
  layers' scratch, the expert staging and its pinned rows, the head's logits, a second card's hand-off), from one rule,
  `model::batch_window_rows(slots, window, cap)`: every slot's whole draft window side by side, at most the model's widest
  window. A start of fewer slots reserves less and leaves the rest to the expert cache or the KV pool; rows never fall below
  what the slots need (a window narrower than the running slots' rows splits each round into several windows and costs more
  than it frees). Several slots of a model that reads beside windows load every kernel at start (a lazy load on the
  read's thread can wait on a window kernel); a model that reads between windows or alone says so (`ModelAdapter::reads_beside`)
  and keeps lazy loading.
- **Admission by pages.** A request is admitted when the pool backs its whole prompt and first window (`admit_room`, vLLM's
  full-prompt check); otherwise it waits (`BWAIT`), as does one whose prompt read finds no room beside the running slots (a
  refused chunk: its prompt workspaces). The server's lines are first come, first served (vLLM's FCFS): once a
  request waits for room only the oldest asks again, and no request passes an older one for a slot. Idle conversations
  leave VRAM for it first, to RAM or disk.
- **Swap preemption.** When the pool cannot back a running slot's next window, the newest running slot is preempted: its
  cells (`save_cells`) and its running state (`running_state`) go to RAM and its pages back. A new request that the pool
  cannot back waits for a running slot's end when the pool's free room plus that slot's backing would cover it
  (`kv_fits_after`); only a request that no single running slot's end can make room for preempts the newest running slots.
  Preempted slots resume oldest first once the pool backs them (`restore_cells`, the state written back and
  `running_restored`), and an admission takes no free room while one waits (it may still preempt running slots through
  `preempt_for`). A resuming slot parks only the idle conversations it needs for the room: if the pool already backs
  it, none moves; otherwise eligible idle conversations leave VRAM one at a time until the back fits. A younger swapped
  slot still tries to resume when an older one cannot fit. A swapped slot that cannot resume when none other can run
  ends its request with `room` (its conversation goes to the RAM tier, like a running slot's cached conversation),
  after a bounded 2 s grace so a pending `PFREE`/release of a partial or idle holder can free room first; if there are
  several swapped slots they are still retried during the grace and only then end newest first. When the last active
  slot leaves, the grace timer resets so the next batch starts fresh. While no slot can run beside a disk write a
  bounded `WAIT <slot> <positions>` heartbeat keeps the server's silence watchdog informed. A swapped slot's tokens are the ones it gives unpreempted: the cells and the state come back as
  they were, and nothing is read again. One whose request is stopped before it
  resumes leaves its conversation in the RAM tier.
- **A reply without room beside a read.** While another request reads its prompt no running request ends for want of room: it
  came first, and once the reader runs it is the newest and gives way to one that still has its cells. Inside a chunk nobody is preempted either and
  no cells come back; the slot waits for the chunk's end, where the read can give some room back, and is asked once there.
  A preempted one is asked there too, and comes back between two chunks as soon as the pool backs it.
  A round in which every running slot waits says so (`round_stalled`), and the loops around a read or a disk write stop at it
  instead of repeating it until their time is up. A stopped request needs no room: it ends at the next turn,
  before anybody is asked for any, whichever other slot lacks some.
- **A reply without room beside a read that gave way.** Such a read keeps its part in its slot, and the pool may not move that out.
  When no slot can run and a reply would end for want of room, the part becomes an idle conversation first: it goes to RAM or
  disk, and the read continues from there. Only when that is not enough does the newest reply end.
- **Room kept for a next prompt goes to a running reply last.** A model that keeps such room (Mistral 5) refuses `kv_back`
  while other sessions hold cells, so that idle conversations leave first. When none is left, `pool_back` with `last_resort` asks
  `kv_back_last` before a running reply waits or a newer one is preempted for it. An admission does not ask, nor a lone slot's
  wider window, nor a preempted slot while a prompt is read; a chunk of a read and a disk write are waited out first.
- **A parked conversation the pool has no room for.** The admission backs the request's own prompt, and the conversation it
  continues can be longer. Where the pool refuses the whole of it and the prompt leaves it at a checkpoint, the cells up
  to there are restored alone. A copy the pool still refuses stays parked, and the prompt is read; one this build cannot
  mount is dropped.
- **Counts.** After each round the engine says `INFO running=N preempted=N preemptions=N preempted_slots=...`; the server
  shows running, queued and preempted in `/v1/status` and marks a preempted slot in `/slots`.

## Where it differs from vLLM

The scheduler follows vLLM's v1 scheduler (FCFS, whole-prompt admission, a 2048-token step with running requests first,
newest-first preemption with preempted requests resuming before new ones) with three exceptions:

- **Bitwise batch invariance.** A request's tokens are the same alone, batched, drafted or not: row classes (below), the
  canonical prompt grid and row-invariant kernels. vLLM's batch-shape-dependent kernels give no such guarantee. It holds when
  every routed expert is computed on one side, all on the GPU or all on the CPU; with experts split between VRAM and RAM (an
  expert cache, the CPU pool, the PCIe share) a token's bits can depend on where its experts ran, which depends on the cache's
  history, so outputs can differ in the last bits between runs and between alone and batched
  ([batching.md](batching.md#lossless-identity)).
- **Single-stream full context.** The pool always holds one conversation of `--max-context`; slots are only made beside it,
  and their memory gives way to a request the pool cannot otherwise hold (preemption), never the reverse.
- **Skip-ahead.** A long prompt read can give way at a chunk boundary (`BYIELD`) when its
  [model and placement use a chunked read](#what-a-model-keeps-behind-the-hooks) and a slot is free for a waiting
  request with at most half as much left to read. What a slot or the conversation cache holds of a prompt does not count,
  so a long chat with a short new message goes ahead. A read may give way twice, and a waiting request is passed only until
  the prompts let ahead of it add up to its own. Other requests wait for a read that gave way to finish.
  A reply whose thinking has reached its limit goes on as a second admission of a few tokens. It is before all waiting
  prompts, a read gives way to it however often it did before, and its slot stays its own in between (`keep_slot`),
  with the place its prompt has among the engine's held prompts.
  A group of pictures for the encoder stands in the same line. It reads no prompt and goes before the prompts, and counts as
  16,384 tokens against those it passes, so that several requests with many pictures cannot keep a prompt waiting.
  When the pool cannot hold the shorter request beside it, the read keeps the cells of the part it read and backs the rest
  again when it goes on; with no slot running that part too can leave VRAM, as an idle conversation does.
  When its request ends before the read goes on (the client left), the part read stays in the slot as an idle
  conversation, which the KV pool and `--conversation-idle-seconds` can move out like any other.

Swap preemption stands in for vLLM's recompute: the tokens are the same and nothing is read again.

## Experts in RAM

A model whose experts spill to RAM computes a routed expert on the card when the card holds a copy of it and on the CPU
otherwise, and the two round differently. Inkling 2 is such a model: a batch window's rows take each expert where a window of
their own would at the same placement, so a request's tokens are the same alone and batched while every expert its decode
routes to has its card copy in both runs. That is where invariance ends. Copies give way to KV cells: a conversation's cache
grow sends the lowest-ranked copies back to RAM, so beside conversations long enough to evict copies a request routes to,
those rows run on the CPU where they ran on the card alone, and its tokens can differ
(`tests/program/copy_eviction_test.py` shows it). The console's decode hit rate says which case a request was in: 100 % is
no CPU lookup.

The placement changes only between windows: `InklingModel::placement_mu` is held over every move of a copy and every grow or
trim of the caches, and by each window from its admission to its closing sync. A prompt chunk read beside the windows holds it
while it settles its own caches, then reads without it and stages its RAM experts from RAM, never from the copies a window's
grow may move meanwhile; it never widens its chunk (the wider chunk takes its memory from the copies). A slot's window
rings and convolution rings are a fixed region of the pool, mapped with its first position, so a served pack's
slots cost their counters alone while idle; a lone conversation's placement is the one-slot placement.

DeepSeek-V4.1-Flash keeps most experts in RAM and in the file, and its tier adapts as windows run: a window's CPU experts take
a kernel by the window's rows and a batch's rows reach other experts than one slot's, so its requests are not the same alone
and batched, before this scheduler as after it (with `--diag-tier-frozen` too). It keeps that behavior: its compressed caches
come from a per-card `core::SharedKvPool` (a layer's `core::PooledKv` counts rows), sized from what the weights and the
first session leave; the tier keeps room for one conversation's caches and gives its copies way to the caches as they grow.
What a window uses lives once a card (the windows run one at a time); a slot keeps only its conversation's rings, compressor
state, logits and drafter rows, one fixed region of its card's pool mapped with its first position, so an idle slot costs nothing
and the start's placement is the one-slot placement. One session at a time keeps a short read's prompt workspaces, the set the
tier plans room for. Its prompt path shares the tier, the CPU
pool and the second cards' shares with the windows, so a slot's read takes the canonical grid on the serving thread and the
windows run between its chunks (`PrefillRequest::between`): such a chunk gives the tier back at its end, so the windows run on
the whole tier, and the next chunk opens the prompt path as the read planned it.

Qwen3.8-Flash-Next keeps its experts in the card's tier and in RAM, and a window's missed experts go to the CPU or, as a
copy over the bus, to the card. The device can plan up to 25 rows of ten experts each. Wider windows use the
host, where the missed experts carrying the most rows go over the bus (their weights once, computed on the card for all their
rows) until the bus's time would pass the CPU's for the rest. So a request's tokens are the same alone and batched while every
routed expert is on the card, and for windows up to the device tail; once experts spill, a row's expert can run on the card in
a wide window and on the CPU alone, and the outputs can differ, as for DeepSeek. `--diag-batch-check` is the bitwise gate for
a fully resident setup or with `--diag-fixed-experts` (a placement that does not depend on the window), not for a spilled configuration.

## What a model keeps behind the hooks

The scheduler is one for every model; a model states only what its kernels and memory allow, through the hooks below.
These are the limits a model states today, and why:

| Model | What it states | Why |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | prompt chunks between windows (`prefill_beside_rows` past its grid) | the prompt path takes the expert tier's copies, the CPU pool and the second cards' shares that the windows use; a chunk gives them back at its end |
| DeepSeek-V4.1-Flash | windows of 8 rows a slot up to 64, a slot's at most 8 (`batch_rows`); rounds priced by measurement (`measured_rounds`, `routed_experts`) | the projections run over every row and each slot's ring, compressor, indexer and sparse attention over its own rows (`kMaxT`); a wide window's cost is its missed experts' bytes, so `DraftCost` prices each draft row in one unsplit batch window |
| Gemma 4 26B A4B, experts off the card | windows of 16 rows, prompt chunks between windows | the host hand-off of a window's expert pairs holds 16 rows (`kMoePairs`); a chunk's staging shrinks the tier (`PromptPath::begin`) |
| Qwen3.8-27B with a peer | reads alone (`prefill_window_rows` 0) | the prompt split reads a whole prompt as a pipeline over both cards (two chunks in flight); a grid chunk a call leaves the second card idle |
| Qwen3.8-27B layer split | no pool: `--max-running N` slots, each with the whole context | each card's sessions hold their own layers' cells; the pool is one card's |
| Inkling 2 Mini on two cards | reads alone | under a peer a chunk's rows cross to the second card beside the windows' own; the split reads its chunks as a pipeline |
| Hy4-flash | windows of 8 rows a slot up to 64 (`batch_rows`); reads alone (`reads_beside` false, `prefill_window_rows` 0) | a window of more rows than a session's own (8) runs on the card's wide buffers, its products in tiles of 8 columns (each row bitwise what it is alone) and its experts asked of the tier once for all its rows (`start_cpu_rows`, `fetch_rows`); the prompt path lends the expert tier and the CPU pool that the windows use |
| Hy4-flash | a batch window's graphs keyed by a row bucket (multiples of 8) | its layers' graphs are the card's, shared by every slot; the rows past a window's own run the graphs' row-wise kernels and are never read |
| Qwen3.8-Flash-Next | windows of 8 rows a slot at the default `--spec` and 16 with a wider one (`verify_segment_rows`; a solo window up to 32, 64 with a `--spec` above 32, `kVerifySegMaxT`) up to 64 (`batch_rows`); a window of more rows than the device tail holds plans its experts on the host | the device-planned MoE tail (`dec_moe`) holds every row of a window the verifier takes, up to `kDmCap` entries (32 rows at k = 8, 25 at k = 10, one thread an entry); the kernels of 8 columns (`hc_fused`, `dense_tc`, the heads) run a wider window in tiles of 8, each row bitwise what it is alone |
| Qwen3.8-Flash-Next, Qwen4-35B-A3B | while other slots decode, prompt chunks of 8192 rows between windows (`prefill_beside_rows` past its grid); a read of two chunks or less stays one part (`prefill_between_min_rows`); an alone read on one card with every expert resident and room for its own prompt buffers goes in parts of 65536 rows (`prefill_alone_rows`), none under 16384 (`prefill_alone_min_rows`); other alone reads stay one part | the prompt path lends the expert cache's tail and the CPU pool, which the windows use, so a chunk gives the borrowed slots back at its end; a read of 16K is not worth a cut, since the slots' windows also run between a chunk's layers (`others_turn`, below); a peer's prompt split reads a whole part as a pipeline over both cards, which a grid cut for windows between its chunks would restart a chunk at a time |
| Mistral 5 Nano with experts on the SSD | parts from where a read starts (`prefill_rest_rows` 96): 32768 rows alone (`prefill_alone_rows`) and beside running slots (`prefill_between_rows`), or the fewer the card has room for in one pass (`sweep_rows`); a slot admitted just before a read goes ahead of it (`prefill_first_turn_rows` 97), and the running slots write inside its passes (`others_turn`, below) | a pass reads the experts the card and RAM lack from the file once, 5 to 6 s, and takes up to 13 s for 32768 rows, so each cut more costs a reading |
| Qwen4-35B-A3B | windows of 8 rows a slot at the default `--spec` and 16 with a wider one (a solo window up to 32, 64 with a `--spec` above 32), up to 64, as Flash-Next | its hyper-connection reads (`hc8`, at the 2048 widths) run a wider window in tiles of 8 rows, each row bitwise what it is alone |
| Qwen3.8-Flash-Next, Qwen4-35B-A3B, `--kv` k8v4 or streamed fp16 | every slot runs the verifier's solo windows, the slots taking turns (`batch_rows` 0, no `init_slots`) | the segment attention of batch windows reads unrotated INT8, K8V5, NVFP4 (resident or streamed) or resident FP16 K/V; k8v4 and streamed FP16 have no such kernel, so their rounds are one window a slot, not one window for the round |
| Qwen3.8-Flash-Next, `--kv-resident`, `--vram-elastic` or a context the elastic base covers | no pool: `--max-running N` slots, each holding its whole context (or its resident K/V budget) | the elastic KV maps cells from a shared pool; a resident budget is a fixed per-slot K/V window |

`--diag-batch-check`'s mixed-step check (a read beside a round) runs only for a model that reads beside windows. A lone slot
takes the solo loop's lookup rules (a long match taking the window, no drafter pass behind a reliable match) for every model:
`batch_round.cpp`'s `lone_round`.

## Row classes

A step holds two classes of rows, and each class keeps one arithmetic whatever the rows beside it:

- **Prompt rows** run a prompt chunk's path (the model's prefill kernels), in chunks of the **canonical grid**: a chunk ends
  at the next multiple of the model's chunk (`prefill_window_rows`) of the absolute position, or at the read's end. A
  prompt's chunks are the same alone, beside other requests, after a yield or a resumed read. Mistral 5 with experts on the SSD is the
  exception: its parts and chunks start where the read does.
- **Decode rows** run the window path (`decode_window`, `decode_batch`): row-invariant products, per-segment attention and
  recurrences.

A kernel never picks its arithmetic by row count when that would change a row's bits: the dense stack's routed experts run
grouped FP4 products for prompt rows and W4A16 tensor-core products for decode rows at any count. Gemma 4 reads a prompt in
pieces of the grid in one call or one call a piece: a piece of a decode window's rows (16) runs decode windows, a longer one
the prompt path.

## Reading beside decode windows

A batch admission reads its prompt one grid chunk at a time on a worker thread while the serving thread runs the other
slots' rounds. The model's `prefill_chunk` makes its card current itself (`PrefillRequest::beside` says windows run beside
it) and shares no scratch, stream or session with decode windows. The step policy is vLLM's chunked prefill: after each
round of `rows` rows the chunk may read `model::step_tokens` = 2048 less those rows (never less than a quarter of it) of prompt
tokens' worth of its layers (`model/beside.hpp`), then the next round runs. A slice costs more the deeper it lies in the
conversation (`model::beside_slice_cost`), what a round leaves unspent is capped, and the next round runs after twice a round's
time (20 to 240 ms, counted over the ends of the chunks) even when the chunk still has budget, so a reply's pauses do not grow with the text that is read. While every
running reply waits for memory the chunk runs on unpaced (`beside_unpaced`), and the replies are asked again every 100 ms. A read gives way at a chunk boundary to a much shorter waiting
request when the server asks (`BYIELD`): its slot keeps the part read, and the same request goes on from there. The windows run at the greatest stream priority and the chunk at the lowest; the chunk holds its next layers
while a round's drafts run (`beside_yield`), so short launches never queue behind its long blocks. The rounds go on whatever
waits in the engine's queue behind the read (the next request's command is taken once the read is done either way). A model
spends the budget between slices of its layers with `model::beside_take`; Gemma 4's short pieces beside windows run on a
side scratch of their own. A model that cannot read
beside windows returns 0 from `prefill_window_rows`, and its reads stay exclusive. A chunk shorter than the model's
`prefill_beside_rows` (one it reads as decode windows, on the windows' own scratch) is read on the serving thread between
rounds, as is every chunk of a model that returns more rows than its grid (`PrefillRequest::between` says the windows run
between its chunks). Those windows too go on whatever waits behind the read. A model keeps a read beside running slots
whole when it is shorter than `prefill_between_min_rows` (0 by default), decided once a read. A slot admitted just before a read
writes its first tokens first when the read has `prefill_first_turn_rows` rows or more (`prefill_between_min_rows` by default, and
without that `prefill_window_rows`): Mistral 5 says 97 here, because from there on a read costs a pass over the experts on the SSD.

Such a chunk need not hold the running slots to its end. A model that can stop between two layers calls `PrefillRequest::others_turn`
there: after each 60 ms of reading the running slots get windows on the serving thread, for half of that time in a read that goes in
chunks between their windows and a quarter in one read whole or with pictures (`ReadTurns`; what a turn takes past its share comes off
the next one; `--exp read_turn_ms=N` changes the time, 0 leaves the windows between chunks). The chunks stay as they are, so a prompt's rows keep their bits. Qwen4-35B-A3B
and Qwen3.8-Flash-Next do this on one card while every expert is in VRAM and the chunk's buffers lie in memory of their own
(`Engine::chunk_can_wait`). Inside a chunk the expert cache keeps its slots: a trim waits for the chunk's end, and a slot whose next
window needs room that something else must give waits for it too (`chunk_window_ready`).

Mistral 5 does this on one card that keeps homes for experts, after every chunk of every block, and while the SSD
reads the experts a short prompt's rows chose. The windows have scratch and states of their own; the pass keeps its buffers, its staging
and its tables, which name the experts' places, so no expert moves until it is over (`TierExperts::hold`). `prefill_between_rows` gives such a model its
own grid beside running slots, and after a part with turns in it no window runs before the next one: it would close the prompt path.

With no slot running, an admission reads in parts of `prefill_alone_rows`, and can give way to a shorter request between two.
A first or last part shorter than `prefill_alone_min_rows` (0 by default) is read with its neighbor: Qwen3.8-Flash-Next and
Qwen4-35B-A3B compute a chunk of fewer than 2048 rows on another expert path, with other rounding, so a short part would
change the read's bits. A model whose pass costs the same whatever its rows and starts where its part does (Mistral 5 with experts on the
SSD) sets `prefill_rest_rows` instead: parts of the grid's size from where the read starts, alone and beside running slots, a rest of at
most that many rows with the part before it. Such a model also names the fewest rows from which a read stops at no checkpoint
inside it (`prefill_keep_rows`, Mistral 5): the server lists the end of the system prompt and the last picture's edges
(`PrefillRequest::keep`), the model keeps the running states there as it passes them, and the server saves them after the part
(`tail_kept`, `tail_state`). A model that stops at those and can still keep a state on its way (`keeps_states_inside`, Qwen4) gets
only the point where an older message was changed (`Request::edited_at`) that way. Mistral 5's pictures are read with the text around them (`prefill_mixed_images`), in parts of at most
`prefill_mixed_part_rows`. The two Qwen models only advertise the alone grid on one card when the current residency table and verifier
hold every expert, and the prompt can keep its buffers in its own memory. A partial-residency or loaned read retains its
one-part behavior.

A model whose cost a row is not smooth in a window's rows has its rounds shaped by what they measured (`measured_rounds`,
`batch_plan.hpp`); every other model keeps one group up to its row limit and drafts every round. When the model also reports
its routed experts (`routed_experts`), `DraftCost` fits `t(R) = a + b R + c U(R)` (where `U(R)` is expected unique experts
across `R` rows) plus the drafter pass time and picks draft rows across slots in descending order of acceptance probability
while expected tokens per millisecond rise, running one unsplit batch window (superseding `GroupPolicy` and `SpecPolicy`).
DeepSeek-V4.1-Flash, whose wide window costs its missed experts' bytes, uses this path; Flash-Next drafts every round
(`full_draft_windows`), and a dense or resident model keeps the default. For a `measured_rounds` model without `routed_experts`,
`GroupPolicy` cuts a round's windows into one to four near-equal groups by measured rows/ms per row-count class, and
`SpecPolicy` toggles drafts per slot-count class by measured tokens/ms. A pool admits a slot only with the VRAM for its state
above the reserve and a few window graphs' room, so the requests past what memory admits wait (BWAIT) instead of failing.

Every round runs every ready slot (vLLM's scheduler): each live slot gets a row before any slot gets draft rows, and no
slot waits for another's turn.

## Beside pictures and video

An `ENC` or `ENCV` command gives the running slots turns too (`enc_turn`): while a video is decoded, between two of its pairs of
frames and between two pictures, for half of the time the encoder had before (`kEncodeShare`), a third of the whole. What they have
not had at a command's end comes before the first picture of the next (`ReadTurns::owe`) if one of them still runs, so pictures that several requests send one
by one leave them the same share. Inside a picture nothing else runs. The encoder works in memory that the windows need (the prompt path's buffers on Muse Glimmer 1.5, slots
of the expert cache on Qwen4-35B-A3B), so it gives everything back before a window with `images_done`, as at the command's end, and
borrows again for the next picture. The more a give-back costs, the rarer the turns: the encoder works three times as long before
the next one, 60 to 400 ms. With no slot running it keeps its memory. When every slot waits for KV room, the next turn comes
after three seconds, or at once for a stop; such a slot waits for the command's end, as beside a read (`InRead`).

A window that fails there ends the engine as elsewhere and is no refusal of the picture. When the prompt path's buffers do not come
back from Muse's encoder within five seconds, no window may run any more (`images_lost`): the engine writes the idle conversations
to disk and ends, and the server starts it again.

## The hooks a model provides

| Hook | What it does |
| --- | --- |
| `kv_back(positions)`, `kv_trim(positions)`, `kv_pool_line()`, `kv_fits_after(positions, freed)`, `kv_bytes()` | the session's cells from the model's pool; `core::PooledKv` (`add_cells`: every per-position cache in one range, the kernels reading cells `KvInt8::cs` apart; `add_fixed`: the state) and `core::SharedKvPool` do the work |
| `save_cells(kv, positions)`, `restore_cells(kv, positions)` | swap preemption, the conversation cache. `restore_cells` takes the first `positions` cells of an image that may hold more, and answers `Refused` when the pool has no room for them |
| `copies_cells()`, `can_copy_cells_from(from, positions)`, `copy_cells_from(from, positions)` | with two or more slots, a request can start from another slot's checkpoint, even while that slot decodes. A source missing the checkpoint's draft window is skipped before comparing it with the request's own prefix and the RAM/disk tiers. The chosen source's cells are copied device to device, then its running state. |
| `idle_copy_limit()`, `copy_idle_end(from, positions)` | Optional extension of the selected checkpoint through a completed text reply. The source must be idle, its committed IDs and next pick must match, and its draft window must still be available. The whole original suffix must fit the model's short read so the extension does not switch from batched prompt arithmetic to decode arithmetic. The destination gets independent state, not shared writable pages. |
| `running_state(pos, save, rs)`, `running_restored(pos, head)` | the recurrent state's checkpoints |
| `prefill_window_rows()`, `prefill_beside_rows()`, `prefill_between_rows()`, `prefill_between_min_rows()`, `prefill_first_turn_rows()`, `prefill_alone_rows()`, `prefill_alone_min_rows()`, `prefill_rest_rows()`, `prefill_chunk(r)` with `r.beside` and `r.others_turn` | the canonical grid, the shortest chunk read beside windows, a grid of its own for a read with windows inside its chunks, the shortest read split between windows, the shortest read a slot admitted just before it goes ahead of, the grid with no slot running and its shortest part, parts from the read's start with the longest rest read with the part before it, and reads beside windows |
| `batch_rows()`, `round_rows(slots)`, `ModelAdapter::max_slots()` | the rows a batch window holds, the draft rows a round of that many slots fills, the most slots |
| `measured_rounds()`, `routed_experts()` | when `measured_rounds()` is true with non-zero `routed_experts()`, `DraftCost` prices draft rows in one unsplit batch window from measured window timings; without `routed_experts()`, `GroupPolicy` and `SpecPolicy` shape groups and whole-round drafting |
| `BatchSession` hooks (`batch_stage`, `batch_forward`, ...) | the decode rows, as in [batched decoding](batching.md) |
| `round_begin(slots)` | the model's work before a round's windows (an adaptive tier follows what the slots route); runs also when a model's rounds are sequential windows (`batch_rows` 0) |
| `slot_logit_bias()` | true when each slot's own `logit_bias` applies to its windows (Qwen4, Flash-Next and Gemma 4, including shared batch windows) |
| `draft_batch(peers, anchors, pos, n, count)` | every slot's drafts in one pass where the drafter can |

## Porting a model

1. Back the per-position caches from a `core::PooledKv` (one `add` per cache over the whole context) and implement `kv_back`
   and `kv_trim` on it; size the pool at start from what the weights, the slots' own state and the scratch leave.
2. Make `prefill_chunk` read on any thread: its own scratch, streams and product contexts; `core::OnDevice` at its entry.
3. Cut prompt chunks on the canonical grid and pick prompt-row arithmetic by class, not count.
4. Pace a beside read: between slices of layers, wait on `beside_credit` and `beside_yield` (`model/beside.hpp`).
5. Batch the drafter's steps across sessions (`draft_batch`).
6. Size the batch windows and every buffer that holds a window's rows from `model::batch_window_rows` over the start's
   sessions (`LoadRequest::sessions`, which is `--max-running`), never from the model's widest window; say whether the slots
   come from the pool (`ModelAdapter::pooled_slots`).
7. Run `--diag-batch-check` (it runs the mixed-step check too: a prompt read beside rounds, every window bitwise its solo run)
   and the serve identity with prompts arriving mid-decode.
