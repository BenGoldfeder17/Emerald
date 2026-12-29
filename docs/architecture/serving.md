# Persistent serving

`Runtime` (`state.hpp`) holds what every model shares: the input, the conversation chain, the slots. `Request`
(`request.hpp`) runs one request's phases in order. A model answers through their virtual calls, which run per request,
per command or per batch window; `Request::decode_loop` (`decode_loop.hpp`) is instantiated once per model, so a window
pays no indirect call. `Flow::next` returns to command dispatch; `Flow::error` ends serving; `Flow::quit` runs shutdown.

| Concern | Implementation |
| --- | --- |
| Lifecycle and shutdown | `runtime.cpp` |
| Command dispatch and scheduling | `commands.cpp` |
| Input framing, tokenization and watchdog | `protocol.cpp` |
| Request order | `request.cpp` |
| Request keys, token ids and grammar | `request_parse.cpp` |
| Prompt limits | `request_image.cpp` |
| Which source holds the prompt's start, and the model's own pieces for the same bytes | `request_restore.cpp`, `prefix_anchor.hpp` |
| Prompts held by handle and what each slot holds of them | `prompt_handles.cpp` |
| Sampling setup, turn and root parts | `request_prefill.cpp` |
| The window's order | `decode_loop.hpp`, `reply_rows.hpp` |
| The batch slots' rounds: windows, shared rows, groups, accept, drafts | `batch_round.cpp`, `batch_plan.hpp` |
| Completion, slot admission and reports | `request_finish.cpp` |
| A model that offers only sessions | `session_engine.cpp` |
| The console's figures once the server sends `STATS` (XSLOT, XMAP, INFO cards=) | `console_stats.hpp`, `commands.cpp` |

A model with its own serving derives from both classes in its own folder; see `src/models/qwen4exp/serve/`.

The protocol text and error paths are shared contracts with the Python server and the benchmark client. A structural
change preserves those contracts and is checked against a frozen engine with fixed expert placement, including batch
slots, cancellation and conversation restoration.

On the Python side, `ProcessEngine` keeps the admission queue and its locks across restarts.
Each launch gets an `EngineRun` with its own pipes, write lock, reply queues and telemetry.
Readers and outstanding solo requests stay attached to that run through shutdown. If a pipe
is still blocked when shutdown stops waiting, the last reader closes the streams when it exits.

## Shared prompt admission

An engine with several slots, at least two prompt checkpoints, and a transferable slot-copy path (either direct adapter `copies_cells()` or an enabled RAM tier via `--conversation-cache-mib`) advertises `INFO prefix_min=N`; otherwise it advertises `INFO prefix_min=0` so followers do not wait.
The minimum is the larger of the configured root boundary and its default. Shorter prompts retain ordinary admission.
`PHEAD` compares immutable held token arrays on the input thread, independently of the model's control lines.
`PFREE` also frees the held prompt handle there so freeing precedes the next hold even while the model reads a prompt; slot partial-owner release still runs on the main loop.

The Python scheduler records pending prefixes in handle order. A request waits only for an earlier compatible request
with a longer reusable prefix than any already ready one. Compatibility includes the session and pinning boundary,
adapter and thinking keys, and the immutable media bytes. A request at most half its leader's length keeps the
ordinary shorter-prompt yield priority. Waiting followers own no control lock, busy slot or admission ticket, emit
keepalive heartbeats, and wake on cancellation, failure, readiness or a new engine generation. A yielded leader keeps
its prefix claim while unrelated work runs. The first output token marks readiness; deferred prompt windows can still
be pending at admission. Restarting registers fresh leaders before acquiring control again.

Held-prompt permits use the engine's existing handle-table bound. They last until the owning process receives `PFREE`,
including retries and restarts. A request waiting for a permit remains cancellable without holding control or a slot.

Long prompt reads keep the exact common boundaries of other prompts already held when the read starts, leaving lone requests
unsplit so ordinary prompt chunking stays unchanged. Periodic sharing cuts use the stride checkpoint budget without displacing a declared system root or turn ends.
Folded tails restored from a shared prefix stay within `round_rows(1)` when that width is below `batch_rows()`. Boundaries never split an
image. A late arrival may therefore reuse a shorter checkpoint than its full common prefix, but never an approximate
token or media match. Checkpoint eviction and insufficient memory remain ordinary cache misses.

Session adapters copy positional cells through `ModelSession::copy_cells_from`; the matching running checkpoint then
restores rings, recurrences, position metadata and draft context, followed by token history. Eligibility is a pure check
of owner, geometry, devices, valid extents and mode. A shared copy plan drains both owners, backs the destination before
writing, and drains every queued transfer before returning. Host-authoritative streamed cells use the RAM path.

The existing `--diag-batch-check` also checks native session copies. One source reads the prompt; every other slot copies
its current checkpoint and then the same checkpoint after the source continues. Each copy must reproduce the running
checkpoint, greedy picks, full float logits and native logprob bits. Outputs are read before the next session can replace
shared head buffers. The report names both cases and the maximum logprob difference; an unavailable native logprob hook
fails this phase. A mode without positional copies reports that the phase did not run.

Adapters implementing `copies_cells()` share prefixes directly across slots with no extra flag. For adapters or modes that cannot copy directly (for example host-streamed cells or models without direct slot copy), enabling `--conversation-cache-mib` lets the RAM tier capture an active checkpoint once and share that image.
Parallel restores return borrowed RAM images, including deepest-checkpoint and live matches. The return uses the usual
global byte budget and slot accounting; an existing image replaces the loan only if it covers every restorable boundary.
Returning a loan preserves displaced branches sharing only a shallow root. New captures still remove superseded turns.
Borrowed buffers never become a receiver's retained capture buffers. A sole slot keeps its existing
exchange policy. Disk readers retain their existing ownership and lifetime, and incompatible running-state layouts are
discarded before use.

A prompt with multiple media blocks also checkpoints immediately before the final block, alongside the existing
checkpoint after it. Changing that block can resume from the earlier boundary; changing only the following question
can resume from the later one. Image keys include both content and token position. The checkpoint uses the model's
ordinary running-state save/restore, while positional KV cells below it remain unchanged.
A batch slot may retain this one extra media boundary through turn rotation. It shares the existing checkpoint pool
and count limit; neither reservation grows. Pool pressure can evict it, and restoration then uses a shorter valid prefix.
Media boundaries do not change text-only retention. An image block is never split by either boundary.

`ModelSession::prefill_yieldable()` opts an adapter into cooperative prompt reads. `PrefillRequest::yield`
asks for a return before another chunk is queued. The adapter fills its committed token count only after all queued
work, running state and draft context have landed and shared prompt workspaces have been returned. A cancellation's
`stop` callback does not provide that guarantee. The resumed part keeps its original chunk partition.

The session driver parks a solo read in its own slot with the prompt cache enabled. A projected image block runs
to completion before a yield, including a checkpoint that ends at its boundary. The parked prefix carries the image
keys for committed rows, and the chunk partition is reused only when all image keys and token IDs match.
Batch slots retain the checkpoint at the final media block's end alongside the root and recent turn ends, so a
changed text suffix can reuse the projected rows. This anchor shares the ordinary checkpoint pool and may be evicted
under pressure. Text-only requests use the shared-prefix policy above.
`INFO prefill_yield_media=1` allows the Python scheduler to request a yield for a prompt with embeddings.
A resumed image admission can yield again if the first turn went to the image encoder.
Before the parked read continues, newly admitted slots with zero or one output token get a turn of up to sixteen tokens, so framing tokens
can pass through the server's stream parser too. A parked partition belongs to the exact
prompt; a changed suffix can reuse its valid prefix but does not inherit the partition. The extra turn runs at most
sixty-four batch rounds, applies leading active-slot stops, and gives pending control commands their place. It is
best-effort when a slot waits for KV room. Only single-GPU Inkling reads opt in; other adapters keep their
existing prompt scheduling.

## Restored conversation buffers

When a single slot switches to a different text conversation with the disk tier off, it can transfer its
checkpoint buffers to the outgoing RAM image. The save finishes first. The image takes the buffers only
after capture succeeds and returns them if the RAM cache refuses it. The cache charges the same bytes as
for a copy. The free RAM check adds the new checkpoint entries to the capture cost and excludes the buffers
already in RAM.
A request resuming part of the live chain keeps that chain in the session.

Qwen4's outgoing conversation capture can retain host K/V buffers physically restored into the same session.
Capture reuses complete pages and index rows before the first rewritten token and copies the moving tail and draft.
The retained buffers count against the conversation RAM budget, and capture admission includes their allocation peak.
Retained captures reserve at most 256 KiB of spare payload per buffer when extending a loaded tail.
Other capture paths save fresh buffers. Disk snapshots keep the same format. After a successful restore, the loaded
image becomes reusable with the restored token extent as its initial unchanged prefix.

### Pictures and videos a conversation has read

Clients send a conversation's pictures and videos with every turn. A request's embeddings file (`GENI`) holds a head per
picture or video, with its identity (from the digest of its rows), and behind it the encoder's records. The identity stands
for the rows in the conversation's picture keys, so a picture the engine has read in an earlier request goes as its head
alone: the server neither encodes, reads nor writes its rows, and the engine allocates none. A turn then costs its new
pictures, however many the history holds.

The engine looks for the longest start of the prompt it holds before anything moves. When a picture past it came without its
rows (the conversation was dropped, or the history changed ahead of it), it answers `ERR media rows needed <place,...>`,
and the server sends the request again with those rows, from its cache or encoded again.

### Pictures on their way through the encoder

The server first looks up what it has: a picture or video whose rows are cached, or that the engine has read, needs no encoder,
and a request with nothing left to encode waits for nobody. The rest goes to the encoder in groups
(`serve/engine/encode_groups.py`), each an `ENC` command of its own. The engine says `ENC AT <done> <total>` once a second while
it reads; 300 seconds without that line end the engine. (An engine that does not know the line has 300 seconds for the command.)
The replies that run write on meanwhile ([turns beside the encoder](continuous.md#beside-pictures-and-video)). A group is about 30 seconds of estimated work, some 13 to 18 scanned pages at 150 dpi or one A1 plan of 16,384
tokens, since a new request may have to wait for a group's end. A further command borrows the encoder's room on the card once
more: 0.05 seconds on Muse Glimmer 1.5, 0.15 on Qwen4-35B-A3B, nothing on Mistral 5 Nano. On Mistral 5 Nano and Muse Glimmer 1.5
a picture counts with at least 1.2 seconds: when their encoder's weights find no room in RAM they are read from
the file for each picture, and then the smallest takes about a second. A picture of a size not seen before counts with the
most rows that the model may make of it (3,080 on Mistral 5 Nano, 4,096 on Muse Glimmer 1.5, 16,384 on Qwen4-35B-A3B).

The locks, in the order they are taken:

1. The service's turn (`fifo`). An encode holds it for one command, so nobody loads, ends, resizes or puts the engine to sleep
   meanwhile. Requests that run in slots do not wait for a turn that an encode holds (`Service.encoding`): the engine is loaded
   then, and stays so for a request that is among the running ones (`live_reqs`). With one place, and with the separate encoder
   process, they wait. The turn goes to whoever has waited longest (`serve/util/turn.py`), also to one that looks at its client
   meanwhile, as a picture, a load and a queued resize do.
2. The engine's control lines (`ctl`). Whoever holds them never waits for the turn. Here the shorter request goes first
   ([continuous batching](continuous.md)). A picture the engine asks for again is encoded for a request that runs already: it takes
   the lines alone.
3. The separate encoder's pipe (`Vision.work`), for one command and its answer.
4. The encoder's bookkeeping (`Vision.lock`), for a few lines each time: nothing is encoded, read or digested under it.

Every one of these waits looks at the client twice a second and sends its stream a keep-alive after ten seconds of silence
(`Wait` and `Beat` in `serve/engine/beat.py`), also while the client's own pictures are read, and before that while pictures, clips
and documents named by a URL are fetched and the pages of a PDF are read and drawn. A refusal before the first keep-alive
is a plain 400, one after it is the stream's error event. When the client leaves during its encode, the server sends `STOP` and
reads the answer to its end: at the next decoded frame, pair of frames or picture an `ENC OK` line for each picture that was finished,
which stays in the cache, then `ENC ERR stopped`. A video leaves nothing. A client without a stream hears nothing while it waits, so
it often gives up by its own clock and asks again: its encode goes on for that. It ends when somebody else needs the engine
(`EncodeTurns.gives_up`): a text, a request or token count with other pictures, a queued resize, a request that waits for another model in
its place, or an unload, sleep or pause, which may be answered "busy" the first time. It has a second for its client to come back, and
goes on while a request for the same pictures waits. For a text, other pictures or a resize it ends once: when the same picture or clip is
encoded and left again, it goes on to its end, so that two programs which rest between their tries cannot end each other's for ever.
A request that waits while the engine ends has had nothing sent, so it starts once more on the next engine (`NotSent`), also one whose pictures waited for the lines;
when that engine cannot start, all who waited for it get the error of the one try (`Service.load_failures`);
the one whose pictures were being read gets a 503.

A request's rows are written to its file from the cache, a megabyte at a time and checked against the digest taken when they were
encoded: a scanned page has 56 MB of rows on Muse Glimmer 1.5, a clip of five minutes 1.9 GB. The pictures stay cached until the file is written.

When more than eight pictures may not fit the context, the first group is eight. Before it and after each group the server
adds up the rows that are certain: pictures the cache or the engine holds, pictures encoded so far, and those still to come
that have the format, mode and size of one encoded before (a picture's rows follow from its size) and can be read to their
end. Once these leave no room in the context the request is refused with `prompt (at least N tokens)`. Token counting
encodes in the same groups and to the end; of pictures that make more than one group it keeps only the numbers, since the rows
of 600 pages are 10 to 16 GB.

### Image embedding handles

The server's opt-in diagnostic `--media-cache` reuses immutable image embeddings with
`--vision dynamic`. `INFO media_cache=1` advertises `ENCM`, which writes the same
verified SVE output as `ENC` and adds an opaque `media=<handle>` to each reply.
`GENI` also accepts an `SVM1` file: its first line is `SVM1`, followed by one
handle per image in prompt order. The engine retains up to 256 MiB in an LRU.
Active requests share ownership of the rows independently of that budget.

A missing handle returns `ERR media cache miss` before prompt evaluation. The
server retries once from the immutable bytes verified when the encoder published
them, then drops the affected handles so later requests use those bytes directly.
Attaching another engine also drops handles. The verified Python bytes share the
existing image cache budget and eviction lifetime. Engines without the capability,
sidecar vision and videos retain the SVE protocol. Mixed image/video requests use
SVE for every record. With the option on, no picture goes by its identity alone. The
existing KV checkpoint policy applies.
