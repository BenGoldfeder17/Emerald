# Models and the router

Several models share one server. A request's `model` field picks one, and one is loaded at a time unless
[`max-loaded-models`](#several-models-loaded-at-once) allows more. A swap ends one engine process and starts the next, or
[parks](#parking-models-in-ram) it.

```json
{
  "version": 2,
  "engine": { "conversation-cache-disk-mib": 32768, "conversation-cache-disk-queue-mib": 16384,
              "idle-sleep": 300, "vram-reserve-mib": 500 },
  "models": [
    { "alias": "Flash-Next", "model": "flash-next.basalt", "gpu": "all", "gpu-mode": "peer", "kv": "int8", "max-context": 262144, "max-running": 4,
      "vision": "dynamic" },
    { "alias": "DeepSeek", "model": "deepseek.basalt", "gpu": "all", "gpu-mode": "peer", "max-context": 1048576, "vision": "dynamic",
      "conversation-cache-disk-queue-mib": 4096 }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

- `models`: each entry has a `model` (relative to the file) and an optional `alias`, the name the API reports. An entry with a
  `base` in place of a `model` is an [adapter](adapters.md) on another entry's model, under a name of its own.
- `engine`: applies to every model that takes it. An entry's own value wins. Here both models have a 32 GiB disk
  budget. Flash Next inherits the 16 GiB [write queue](../running.md#conversations-on-disk---conversation-cache-disk-mib)
  limit and DeepSeek overrides it with 4 GiB.
- `server`: shared by the whole server: `host`, `port`, `listen-fd`, `web-host`, `web-port`, `allowed-host`, `cors-origin`,
  `image-url-host`, `image-dir`, `image-remote-only`, `max-payload-mib`, `model-cache-mib`, `max-loaded-models`, `max-queue`,
  `queue-timeout`, `lazy`, `open`, `debug`, `request-lines`.
- An entry takes engine flags and these server options: `gpu`, `vision`, `max-running`, `kv-pool`, `idle-sleep`,
  `idle-unload`, `min-free-vram-mib`, `fit-max-tokens`, `grammar`, `video-max-tokens`, the reasoning settings and the sampling
  defaults.
- `version` is `2`. A file in the old shape (no `models`) is refused.
- The command line wins for every model.

## Checks at start

Each entry is checked before anything loads, by the engine's own rules:

| | Model entry or command line | Top-level `engine` |
|---|---|---|
| Flag the model does not have | stops the start | left out for that model; a start line says so |
| Value the model refuses (`max-context` past its maximum) | stops the start | stops the start |
| Unknown name | stops the start | stops the start |

`kv` takes each model's own values (`fp8` or `fp16` for DeepSeek); another value stops the start with the model's accepted values named. Two aliases that are the same, or two entries sharing a cache
directory, stop the start too.

What the settings alone can say (a malformed file, a missing model file, a taken port) is checked first and exits at once. The server then
listens, and the checks that ask the engine run in the background, all models at once. Until a model is checked, `/v1/models` lists it
from the config with the status `starting`, `/v1/status` has a `startup` object (`state`, `total`, `checked`, `failed`) and the page shows
how many models are checked. A request for a model not checked yet waits for it, up to a minute, then gets a 503 with `Retry-After`. A
model whose check fails is left out: it is named in the log and listed as `failed` with the reason, requests for it get a 503 with that
reason, and the others serve. The server exits with status 2 only when no model passes. The table above says which checks stop a model.

## Requests and turns

A request's `model` is the alias or the file's name on every API, in any case as long as only one model matches that way
(`qwen4-35b-a3b` finds `Qwen4-35B-A3B`; an exact match always wins). What another name does depends on the models configured:

| | A name no model answers to | No name |
|---|---|---|
| One model | that model answers | that model answers; an empty name is a 404 |
| Several, with a [home model](#a-home-model) | the home model answers, and the console says once per name `[server] model 'gpt-4o' is no model's name: served by home Qwen4-35B-A3B` | the home model answers |
| Several, without one | 404 | 404 |

Where another model answers for it, a misspelt name does not fail: the reply's `model`, always the name of the model that answered,
and the home model's console line are the only signs. The installer's names are `Qwen4-35B-A3B`, `Qwen4-35B-A3B-abliterated`, `Muse-Glimmer-1.5-30B`, `Mistral-5-Nano-Preview`
and `Nemotron-Labs-Cascade-3-30B-A3B`; `/v1/models` lists those a server has.

`/v1/models` shows `loaded`, `loading`, `unloaded` or `failed`. A checked model's row also names its context as `context_length`
(beside `meta.n_ctx`) and the reasoning effort tiers its template takes as `reasoning.supported_efforts`, the two fields following
OpenRouter's /models shape: the tiers run highest first and `none` (thinking off) last, so a client already parsing OpenRouter's
listing reads the row as is. The tiers are read from the model's own template: client tiers it renders the same are one level,
named by the dialect's own tier name where it is a client tier (a Qwen4 row lists `xhigh`, `high`, `low`, `none`, a Muse
Glimmer 1.5 row lists `xhigh`, `high`, `medium`, `low`, `none`, and an ERNIE 5.5 row lists `high`, `medium`, `low`,
`none`; aliased tiers like `max` or Qwen4's `medium` are still accepted on requests), and `minimal` is listed only
where the template has that level. `reasoning.default_effort` is the level a request naming no effort gets, one of the listed tiers
(`--reasoning-effort` when set, else the template's own default), `none` when thinking is off by default and `null` for a model with
no effort levels, whose only tier is `none`. The KV cache formats the model takes for `kv` are the row's `kv` object: `supported` lists them
with the default first, `default` names the default and `experimental` lists the supported ones that are experimental (empty for none), as in
`"kv": {"supported": ["fp16", "int8", "k8v5"], "default": "fp16", "experimental": ["k8v5"]}`. A model that takes no `kv` has no such
field. Each model declares its list once in the engine, and the `kv` row of [the settings table](index.md#context-and-kv-cache) matches
it. A row of a model not checked yet carries the config's context alone.

Clients wait through a swap; they do not get a 503 for it. A streamed response sends keep-alive comments every 10 s while it waits.

- A request for the loaded model runs at once while nothing waits.
- While a request waits for another model, later requests for the loaded one still go first if the model has a free slot and its last
  replies were short: at least 3 replies since the server started, and none of the last 8 longer than 15 s. At most 8
  go ahead of a waiting request, and only in its first 15 s, counted from the load of the model in its way. The rest queue behind it.
- A reply that went ahead is finished first, however long it gets. Nobody knows that length beforehand, so after short replies one long
  reply can still make the other model wait for its whole length. After that, none goes ahead until 8 short replies have followed.
- When requests for the loaded model follow each other closely, the change waits up to 1 s after a reply for the next one, within
  the same limits. So two programs with short replies and two models do not cost a load for every request. A load asked for with `POST /v1/load` is not held up like this.
- The head of the queue picks the next model; its swap starts when the running requests finish. A model that has loaded takes every
  request queued for it at that moment, in one batch.
- With [several models loaded at once](#several-models-loaded-at-once), a request waits only behind a request that needs its
  model gone, with the same limits.
- A failed load answers its batch with a 503 naming the model, and the queue goes on. A load tries twice. With one model, a failed start
  load ends the server. With a [home model](#a-home-model) and nothing else waiting, that one comes back by itself, as the swap had
  ended it; if it fails too, it waits for the next request.

## A home model

`home-model` (server section or command line, an alias or a model file's name; off by default) names the model the server
comes back to, for a setup like "one model for chat and quick calls, another for the hard tasks, one in GPU memory at a
time".

```json
{
  "version": 2,
  "models": [
    { "alias": "Qwen4-35B-A3B", "model": "Qwen4-35B-A3B-NVFP4.basalt", "gpu": "0", "kv": "int8", "max-running": 4 },
    { "alias": "Muse-Glimmer-1.5-30B", "model": "Muse-Glimmer-1.5-30B-NVFP4.basalt", "gpu": "0", "kv": "int8",
      "max-running": 4, "idle-unload": 120 }
  ],
  "server": { "home-model": "Qwen4-35B-A3B" }
}
```

`basalt_config.qwen4-muse.json` is this setup with Emerald's shipped settings for both models. Measured on an RTX Spark
N1X (37.4 GB GPU share), one model loaded at a time (1.3.0, 25 December 2026): Qwen4 holds 23,446 MiB of GPU memory, Muse
19,158 MiB; a swap to Muse takes 8.5 to 9.2 s to its first word and one back to Qwen4 10.1 to 11.0 s. With Mistral 5 Nano in
Muse's place (25 December 2026, the build of 1.3.1, two changes each way) a swap to it took 16.6 and 17.8 s, one back 11.3 s; a conversation under the disk tier's floor
(`conversation-cache-disk-min-tokens`, 2,048 in that file) is read again after a swap, a longer one comes back from disk.
A lower floor gains next to nothing: Qwen4 reads 719 tokens in 0.31 s and gets 715 back from disk in 0.28 s, and the swap before
it takes 0.1 s longer for each conversation written (about 75 MiB for Qwen4).

- The home model loads at the start (in place of the first entry).
- A request naming no model, or a name no model answers to, goes to the home model instead of a 404, as a server with
  one model serves any name. The other routes (`/v1/load`, `/v1/unload`, `/metrics?model=`, ...) still want a listed name.
- When another model ends on its `idle-unload`, the home model loads again at once, so the next chat request finds it in
  place and does not pay for the swap. A request for another model that arrives before that load starts goes first. An
  unload asked for (`POST /v1/unload`) and the home model's own `idle-unload` load nothing. When no model had a request for as
  long as the home model's `idle-unload`, it is not loaded again either: with nobody there, nothing stays loaded, also after
  a night in which the laptop slept.
- Without `idle-unload` on the other models, the home model comes back only with the next request for it, as without the
  setting. Clients that take the first row of `/v1/models` see the first entry: list the home model first for them.
- It needs two or more models; a name no model has stops the start. A home model that fails its checks leaves the
  setting off, with a warning.

## Several models loaded at once

`max-loaded-models` (server section or command line, default `1`) is the most models loaded at the same time.

```json
{
  "version": 2,
  "models": [
    { "alias": "Qwen4", "model": "qwen4-35b-a3b.basalt", "gpu": "0" },
    { "alias": "Gemma", "model": "gemma-4-31b.basalt", "gpu": "1" },
    { "alias": "Qwen3.6", "model": "qwen3.6-35b-a3b.basalt", "gpu": "0" }
  ],
  "server": { "max-loaded-models": 2 }
}
```

- A request for a loaded model runs at once, whatever the other models are doing, loads included.
- A request for a model that is not loaded loads it. The models on any of its cards end first (or [park](#parking-models-in-ram)).
  With the count still full, the least recently used idle model ends too. A busy model is never ended mid-request: when one has to
  go, its running requests finish first, and its new requests wait behind the one that needs it gone.
- Two loaded models never share a card, as no engine setting caps how much of a card's VRAM an engine takes: a second engine would
  take the room the first needs for its requests. A model's cards are its `gpu` cards (every card of a `pool`) and a numbered
  `vision` card. A setting above `1` with no two models on separate cards stops the start. `min-free-vram-mib` still applies to
  each load.
- One model loads at a time; the others serve meanwhile. The console prints `[server] swap A -> C (1 waiting)` for a load that ends
  `A`, and `[server] loading C` for one that ends nothing.
- `/v1/models` shows each model's own `status`, `running` (its requests granted, running or waiting for a slot) and `queued`
  (its requests waiting for a swap). `/health`, `/v1/status` and `/metrics` add `loaded_models`, the loaded models from
  the least recently used to the most; the rest of `/health` describes the model used last.
- `/metrics` describes the model used last, with `live.tok_s` the generation rate of every loaded model together (as a pool's
  is its replicas'); `/metrics?model=NAME` is that model's alone. The Console's decode figure is the combined one. The
  Prometheus series stay one per model. With two or more loaded, `/metrics` adds `live.models` (each loaded model's
  `state`, `tok_s`, `generated` and `elapsed_s`) and `loaded_requests` (their recent requests, newest first, each with
  its `model`): the Console's Requests table shows one Running row per generating model and a Model column.
- `POST /sleep` and `POST /wake` with `{}` take and return every loaded model's cards at once. With `{"model": NAME}` they
  sleep or wake that model alone, as `idle-sleep` does: its next request wakes it and the others keep serving (see
  [running](../running.md#one-model-post-sleep-and-post-wake-with-model-name)). `POST /v1/vram` applies the reserve to every
  loaded model; its answer is the model used last's, with each loaded model's in `models`.
- `idle-sleep` and `idle-unload` apply to each model on its own. `POST /v1/unload` ends the model it names and keeps the others.

## Queue limits

Requests that wait for their model's turn queue without a limit by default: for a swap, for a model that must finish first,
or for a free slot of a model that already runs its `max-running` requests (one, by default). With either limit set, all three
waits are in one queue, first come first served:

- `max-queue` (server section or command line) is the most requests waiting. One more is answered at once with a `429` and
  `Retry-After`.
- `queue-timeout` is the most seconds a request waits. Then it leaves the queue and is answered with a `503` and `Retry-After`. A
  streamed request that already got keep-alive comments ends with an error event instead. The seconds run on while other replies finish or
  [go ahead](#requests-and-turns) before the model changes, so leave room for a long one.
- A request that waits for a swap and then for a slot waits once: it holds one place in the queue, and its seconds count from
  its arrival. A request that has started is never ended by either limit.
- The error is OpenAI's shape (`"code": "rate_limit_exceeded"` or `"queue_timeout"`), and Anthropic's on `/v1/messages`
  (`rate_limit_error` or `overloaded_error`). The console prints `[server] queue    full: ...` or `[server] queue    timeout: ...`.
- `/v1/status` and `/metrics` show `queue_limits` (the limits, the requests waiting, and the requests each limit answered), and the
  Prometheus output `basalt_queue_refused_total{reason="full"|"timeout"}`.

When a request forces a tool call, thinking and making the call count as one turn even with both limits off.
Later requests can use other free slots, but cannot take that turn's place between the two passes.

## What a swap keeps

| | Across a swap |
|---|---|
| Conversations on disk | kept in each model's folder |
| Conversations in RAM and slots | written to disk at exit when `conversation-cache-disk-mib` is on; otherwise lost |
| Sleeping engine | wakes on the next request for it |
| `POST /v1/vram` | the machine's; applies to each model that can resize its tier |
| Metrics | per model (`GET /metrics?model=NAME`) |

`POST /v1/load` with `{"model": NAME}` swaps ahead of a request. `/health` and `/metrics` show the swap's progress. The console prints
`[server] swap Flash-Next -> DeepSeek (2 waiting)` when one begins and `[server] swap: DeepSeek ready in 14.2 s (2.6 s to end Flash-Next)`
when it is done.

## Parking models in RAM

`model-cache-mib` (server section or command line, off by default) keeps a model the router switches away from in RAM. Its engine is
put to sleep as `idle-sleep` does it: the VRAM is freed, the process, its RAM copy of the experts and its conversations stay, and the
driver holds the rest of its GPU state in RAM. Its next turn wakes it, a RAM-to-VRAM copy in place of a load from the SSD, with the
same state it had. A swap pays for the model it parks (the driver copies its GPU state to RAM) and for the one it wakes (the copy
back), so parking gains most for a model that loads slowly, such as one with many experts to read, and little for one a fast drive
loads in seconds. The budget counts what each parked model holds in RAM (its process and the GPU state the driver moved), not the
size of its file.

- A swap parks the model it leaves when its state fits: within the budget, with 8 GiB of RAM still free once the state is held (as
  for `idle-sleep`), and above the floor, which is the highest `ram-reserve-mib` of any model plus 1 GiB. Otherwise that model is
  ended as without the setting, and the console says why (`not parked: ...`).
- Parked models over the budget end least recently used first. A model that alone holds more than the budget is never parked.
- While models are parked, the server checks the available RAM every 2 s; under the floor it ends the least recently used one
  (`unparked ...`). The engines' own RAM guard then never has to act for the parked ones.
- Ending a parked model drops the conversations it held only in RAM; those on disk (`conversation-cache-disk-mib`) stay. A parked
  model that is stopped with the server writes its disk conversations as an engine does at exit.
- Parked RAM is not free for the loaded model: engines size their RAM tiers from what is free when they load.
- It needs two or more models. Windows (and any machine whose driver cannot suspend a process) refuses the setting at the start
  (`idle-sleep` only warns there). The start prints `parking`; `/v1/models` shows `parked_mib` for each model when it is on.
