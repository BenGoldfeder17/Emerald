# The web console

The server's address opens the console. The live numbers and the tabs are on [the stats page](running.md#the-stats-page);
this page covers the rest: the top bar, the chat, Salty, the Benchmark, the Share card, pricing and totals and the Requests
page. With `--web-port`, the console and the Requests page answer on the page's own port, not the API's
([its own port](running.md#the-page-on-its-own-port---web-port)).

## The top bar

From the left: the version, the two pages (Console and Requests, with a count of the requests running), the model control, then
the icons: Chat, Share, the cogwheel and the `...` menu.

- **The model control** names the model, with its state as the colour of its outline; its menu lists every configured model with a power icon (load or
  unload) and a sleep icon ([start-up](running.md#start-up)). Each row has a facts line, the context, the cards and an icon
  for image or video input, with the KV type and slots in its tooltip; click the name to copy it. Unload and Sleep are off, with
  the reason, while the model has a request running or queued. With several loaded, the control counts them. On a device that
  [may not control the server](#letting-other-devices-control-the-server) both icons are off, and a line under the models says why.
- **The cogwheel** opens the [config editor](#the-config-editor). A yellow arrow beside it says that the config file sets something
  the server did not start with; it goes with the next restart, or when the file is changed back.
- **`...`:** the server's address, with a copy button, and the language, one of the console's languages. The choice
  changes every label, the chat's included, and nothing the model reads.
- **The API key:** a server started with `api-key` shows a lock screen until the key is pasted; the console keeps it for the
  browser tab and sends it in the `Authorization` header, never in the address.
- **A yellow line under the bar** says that replies run much slower than before, probably because the GPU's clock is stuck, and
  what to do. It goes by itself when the usual speed is back.

The footer has the totals (below) and a heart that opens Support Basalt: the project's sponsorship links, and a community
benchmark run as the way to help without money. It never opens by itself.

## The chat

Chat in the top bar opens a drawer on the right, a test bench for the loaded model: one conversation, streamed from
`POST /v1/chat/completions`. Enter sends, Shift+Enter starts a new line, Stop ends a reply, `+` starts a new chat and Escape
closes the drawer. The conversation and both toggles are kept for the browser tab, so a reload keeps them and a new tab starts
fresh. To keep a chat longer, save it as a file.

- **Save a chat:** the arrow beside `+` downloads the conversation as a Markdown file with the version of Basalt that Emerald builds on,
  the model of the replies and the date. Messages and code go in as they were written. Thinking goes in only where its row is open,
  and each tool call is one line without its result. The browser makes the file, and its name holds only the date and time.
- **A message that fails:** a request the server refuses or cannot finish before any reply text, for example one that is
  too long for the context, is left out of what is sent from then on, with its tool rounds. It stays on the page, greyed,
  with the reason, and your text goes back into the field. A reply that broke after some text stays in the conversation;
  one of Salty's that broke in a later round before any text goes whole, with what he wrote and looked up in the rounds before. When the
  browser's storage for the tab is full (about 5 million characters), a reload brings back the conversation without the failed messages.
- **A reply that was cut off:** a line under the text says so when the reply reached its length limit or the end of the
  context. What was written stays in the conversation. When the context is full, start a new chat. A reply that was still
  being written when the page was reloaded shows "Request failed: network error"; when the tab crashed, it shows "Stopped".
- **Thinking on or off:** sends `enable_thinking` to the chat template; off also sends `reasoning_effort: "none"`. A reply's
  thinking folds into a Thinking row above the answer.
- **Salty on or off:** the console's assistant (below). Off, a request carries no system message and no tools, only the
  conversation's user and assistant text.
- **Reply statistics:** when the server reports the prompt size, the line under the reply shows input and output tokens
  for the last request, alongside the generation rate and time to first token.
- **The context meter:** `~used / context`, a rough estimate from the characters of the conversation, the draft and, with
  Salty on, his prompt and tools.
- **Several models loaded:** the header is a menu of them. The chat talks to the one picked while it stays loaded, else the
  first one loaded and awake; an asleep model wakes for the request, and a model parked in RAM is not offered.
- Each reply ends with its tokens, decode rate and time to first token.

## Salty

Salty is the assistant built into the console: a little basalt wizard, a hexagonal stone with lava in its cracks, a
rune-banded hat and a crystal staff, who reads the running server and these docs before he answers.
His greeting calls him a Hexpert: a wizard's expert in hexes, and in hexagons, the shape basalt columns cool into. Ask him why a model is slow, which settings fit your cards, which KV type buys a longer context, or what a flag does.

He runs on the loaded model itself, so he is as good as that model is at calling tools. He has four, and none of them
writes anything:

- **`live_state`:** the server as the console sees it now. The version and commit; each GPU with its VRAM used and how much
  of it is experts and KV cache; every configured model with its status (loaded, asleep, parked in RAM, unloaded, failed), its
  cards, context, slots and own decode rate; the model the chat talks to; the shown model's context and slots, recent and best
  decode and prefill, the last prompt and its cache hit, and where the last request's expert lookups were served (VRAM, a
  peer card, CPU and RAM, the SSD); the last Benchmark run in this tab; and the `--config` file as written and the command line,
  with the value of every secret hidden (`GET /api/salty/config`), the machine's cards, in use or not, and the model files beside yours that the config does not use.
- **`search_docs`:** the best-matching sections of `docs/` for a query, each with a short snippet (`GET /api/docs/search?q=`). A
  section needs one of the words; one that matches more of them, or matches in its heading or file name, ranks first.
- **`read_doc`:** one page, or the section under one heading (`GET /api/docs/read?path=&section=`); a long one is cut.
- **`suggest_config`:** a change to one block of the config file, a model entry, `engine` or `server`, shown to you as a card
  ([below](#changing-the-config)).

His prompt has him check `live_state` before he answers about this server, its model or its speed, and search the docs before
he explains a feature or suggests a setting, never from memory. A config change comes as a card, never as JSON in the
answer. If the tools do not show it, he says he
does not know.

What he does not do: apply a change, load or unload a model, read the console log, or see other requests' text. He suggests;
you apply.

He gets a fixed number of rounds of tool calls per question, and calls several tools in a round when he can. After the last
round the request offers no tools and asks him to answer from what he has; a call he still writes is shown as text. His tool
calls fold into a Worked row above the answer, each with its argument and, opened, its result.

With Salty on, the header reads `Salty on · ~N tokens`: what his prompt and tools add to every request. He needs the `docs/`
folder the server ships beside `serve/`; without it his toggle is off and says why. With Salty on and the chat empty, he
waits at the foot of the drawer with a tip; click him for the next one.

### Changing the config

Ask for a change ("use both cards", "give Mistral more context") and the answer ends with a card, one per
block: the settings that change, old and new, and Apply. Its tooltip names the model, or the `engine` or `server` block, it
is for, and Salty says it in his answer. Apply opens the change in the [config editor](#the-config-editor), marked in its place in
the file, and nothing is written until you press Save there.

- **What Save does:** the server makes the edit in the file itself, so comments, order and formatting stay, after the checks a
  start makes. If the file changed since the card was drawn, the card and the editor show the change against the new file and wait for another press.
- **When it takes effect:** at the server's next start. The file is read at start only; unloading, loading, sleeping or waking a
  model keeps the settings the server started with. A flag on the command line wins over the file, and the card says so.
- **Going back:** the file from before is kept beside it as `basalt_config.prev.json` (the config's name with `.prev.json`), with the
  same permissions. Several changes in a row keep the version from before the first of them, and an edit you make by hand in
  between is what the next change keeps. If the server does not start with a change, put that file back.
- **What can change:** every setting of a model or of `engine`, the models themselves (add one, from the model files beside
  yours or a path you give; rename, move to another file, remove) and the ordinary `server` settings, also whether
  [other devices may control the server](#letting-other-devices-control-the-server). A value has to be of the
  setting's kind, a card has to be one the machine has, and a wrong name is answered with the closest real one.
- **What Salty can't change:** who may use the server (API keys, hosts, CORS, image access), programs, files that get written
  over, and debug or diagnostic flags: the flags marked `by_hand` in `data/flags.toml`. He tells you where to set those
  yourself. An API key's value is hidden from him too. He can't name a new [network path](#network-paths) either.
- **Who can apply a change:** the server's own page only. With an [API key](configuration/index.md#server), whoever has the key.
  **Without one, only the computer the server runs on**, in a browser that opens it as `localhost` or `127.0.0.1`. Every other device,
  one on the same network too, is refused with a message that says so, for reading the file as well as for changing it. So is a
  request that carries a proxy's headers (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`, `Via`).
- **Behind a proxy or a port forward, set an API key.** Many of them hide the real client: a plain `proxy_pass`, `ssh -R`,
  `netsh portproxy`, a TCP tunnel or some container networks make a visitor from outside look like a browser on this computer.
  **Without a key such a visitor can do everything the console can**, whatever `network-control` says: read the settings, the logs and the request monitor, change the config file,
  load and unload models, use the model.
- **No config file, or one the server cannot write:** the card shows what to add to the command line or the file.

The page calls `POST /api/salty/propose` (`target`, `changes` or `remove`; writes nothing) and `POST /api/salty/save` (the same and the
`revision` the proposal named; 409 when the file is another one by now).

## The config editor

The cogwheel in the top bar opens the server's `--config` file as text, over the console. A change is marked where it is made: the
new line with a `+`, the old one dim above it. Save writes the file, and the line beside it says how
things stand. The X, Escape or a click outside closes the editor, after a question when there is an unsaved edit.

- **Checks while you type:** the ones a start makes, each with its line, and the closest real name for an unknown key. In an entry you
  change, also what its model does not take, such as another model's KV format. Key names complete as you type them. Save is off while
  something is wrong.
- **Salty's changes:** Apply on his card opens the file with his lines marked, beside the chat where the window has room for both.
  Save writes them. Closing leaves the file as it is and the card in the chat. With an unsaved edit in the editor his change is
  put on that, and Save writes both.
- **The file changed meanwhile:** an unsaved edit is put on the new file. Where both changed the same lines, you pick which to
  keep. A save never writes over a file you have not seen.
- **Saving:** the file from before is kept as `basalt_config.prev.json`, by the same rule as [above](#changing-the-config), and the
  server uses the new one at its next start.
- **Who can edit:** whoever can apply Salty's changes. What Salty can't change, the flags marked `by_hand` in
  `data/flags.toml`, the editor can't change either, for anybody, with an API key or without: who may use the server, programs, files that get
  written over, debug and diagnostic flags. Change these in the file itself, with a text editor. `network-control` is not one of
  them: who can open the editor controls the server already. A value that may be a secret shows
  as dots, and a save keeps it.
- <a id="network-paths"></a>**Network paths:** the editor takes no new path on another computer, for anybody: not for a model, its
  adapters, draft vocabulary or expert profile, the n-gram table (`ple-file`), nor the folders for saved chats
  (`conversation-cache-dir`, `kv-disk`). It refuses every path that begins with two slashes or backslashes (`\\server\share`, also
  `\\wsl.localhost\...` and `\\?\C:\...`) or with `file:`, before anything looks at it. Write such a path into the file with a text
  editor, each backslash twice (`"\\\\server\\share\\model.basalt"`), and restart the server. One that is already in the file stays and keeps
  working, and you can edit the rest here. A mapped drive (`Z:\...`) counts as a drive of this computer.
- **A setting that is gone** (`relaxed-drafting`, `control-vector` and others): the line under the text shows the warning the start
  prints for it, and the file can be saved.
- **On a phone** the editor shows the file and applies Salty's changes; typing needs a wider screen.

The page calls `POST /api/config/read`, `check`, `merge` and `save`, all only from the server's own page.

## Benchmark

Share, then Benchmark, measures the loaded model's decode and prefill speed: fixed prompts, run once, with thinking off.

| Fixture | Prompt | Output |
| --- | --- | --- |
| Conversation | a technical explanation | decode rate, sampled |
| Structured JSON | a long JSON array | decode rate, greedy |
| Prose | an essay | decode rate, sampled |
| Prefill | a long fixed prompt and one question | the prompt read rate; the reply is a few tokens |

The order is fixed: the drafter's proposal width carries over from one request to the next, so a single fixture or another
order does not compare. The prefill prompt starts with a fresh nonce, so the prompt cache never serves it. The run needs an
idle server. A generation row reports decode tokens a second and, with a drafter, the acceptance and the tokens per
verify pass; rates come from the server's `timings`, else from the wall clock, and the panel says so.

It is one pass, a quick look at this machine. A number to publish comes from `basalt-bench`
([community runs](community.md)). The result stays with the tab; Salty's `live_state` includes it.

## Share card

Share in the top bar draws a share card, a PNG to post, of two kinds:

- **Best this session:** the best decode and best prefill since the server started, with the model, cards, CPU and engine
  build. It needs a loaded model with a measured speed.
- **Bench:** the Benchmark's results, with Run again.

Switch style flips a card to Salty's look, a trading card in one of his poses. Copy image needs HTTPS or `localhost`;
Download works anywhere. The card is always in English, whatever the console's language.

## Pricing and totals

The footer counts the work done: requests, prompt tokens and output tokens, and with prices set, what an API would have
charged for it. Its tooltip splits the prompt tokens into new and reused (from cache) and gives the time spent reading and
generating. A click opens Pricing and totals: type the API prices to compare against, in US dollars per million tokens
(input, output, and optionally cache write and cache hit), and the dialog shows the dollar figure as you type. Save keeps them.

The figure is new prompt tokens at the cache-write price, reused ones at the cache-hit price and output tokens at the output
price; an empty cache price charges like input, as an API without prompt caching would. It counts this server's tokens, so it
is what the same work would have cost at those prices, not a bill: roughly the money running it here saved against that API,
before the cost of the hardware and its power.

The counts and prices are kept in a totals file beside the config (with several models, one per model), so they survive
a restart, and an update into a new folder brings them along when the installer takes your settings (from 1.2.0 on);
with no config file and no `totals-file` they last until the server stops. Reset totals starts the count fresh and keeps the old file
as `.prev.json`. The same prices can be set at start, where the command line wins over the saved ones, or changed with
`POST /api/pricing`: the `cost-*` and `totals-*` [settings](configuration/index.md).

When one model becomes several, or several one, the counts and prices of a model go along: the server moves its file at the
start and says so. It goes by the model's name in the file, which 1.3.2 and older did not write; a file without a name gets it
at the first start with that model alone. What a file counts belongs to the model it names, and no other model reads or writes it.
A model that runs alone in the place of another begins its own counts or goes on with its own file, and the other's are kept under
its name, or, when a file of that name is there already, under a free one like it (`<config>.totals.<model>-2.json`). One model you
give another name (`alias`) goes on with its counts and prices: the file names its model file too. One of several begins new ones with
another name (its letters and digits count). When another program holds a file at the start, the server names
it and leaves it as it is, and the model counts in a file of its own. To move a file by hand, rename it before the start: no file is
ever replaced or added to another. One that names another model needs the new name in its `model` line too.

If access to the totals file is denied, the server warns once and tries again after each completed request.
The next successful save includes the counts accumulated while the file was unavailable.

## Who sees what without an API key

A server that listens beyond this computer (`host` `0.0.0.0`) and has no [API key](configuration/index.md#server) answers every
device that reaches it. What it answers depends on where the request comes from:

| | The computer the server runs on | Another device |
|---|---|---|
| The chat, the models' APIs, the docs, the live figures, model names and why a model did not start | yes | yes |
| Load, unload, sleep, wake, pause, lend GPU memory, write a trace, the prices and totals, clearing the request list and the conversation cache | yes | no, `403`, unless [`network-control`](#letting-other-devices-control-the-server) is on |
| The log, the recent requests with their texts (`/api/monitor`, `/status`) and the settings (`/api/salty/config`) | yes | no, `403` |
| Reading and changing the config file | yes | no, `403` |

With an API key the table does not apply: whoever has the key gets all of it, and nobody else gets any.

- **"The computer the server runs on"** means a browser or program there that uses `localhost` or `127.0.0.1`. Opened under the
  computer's network name or address, or through a proxy that adds its headers, the console counts as another device. Its Logs tab,
  its Requests page, the model menu and the prices then say so.
- **A page of another site** gets none of the page's data, on this computer either: a browser says which site a request comes
  from (`Sec-Fetch-Site`). Links to the console work from anywhere. Browsers leave that out for a plain network address such as
  `http://192.168.1.5:8080`: another site's page cannot read an answer there either, but it can take up the other devices' live streams.
- **Live view:** eight streams at once for this computer or the key's holders, and eight for all other devices together, so
  they cannot crowd out your own page.
- **Several tabs:** a tab of the console that is hidden for a few seconds closes its live streams and opens them again when you
  return to it; the log goes on where it stopped. A browser allows only six connections to one address at a time, and each
  visible tab holds two, so three windows of the console visible side by side can still make each other wait.
- **Folders:** when a model does not start or load, the reason that clients and the page get names the file without its folder. The
  log has the whole path.

### Letting other devices control the server

Without an API key, only the computer the server runs on has the controls: it loads, unloads, pauses and clears. A control that
another device sends changes nothing, and its answer says why. Another device can still use the models: a request for another
installed model loads it, and the one loaded before may have to make room. There are two ways to allow the controls:

- **The setting:** `"network-control": true` under `"server"` in the config file. Then **every** device that reaches the server has the
  controls. To change it, open the console on the server's computer as `localhost`, click the cogwheel, change `false` to `true` and
  save; or change the file with a text editor. It takes effect when the server starts again. On the command line it is
  `--network-control` or `--no-network-control`, and that wins over the file.
- **An API key:** then only whoever has the key controls the server, and only they use it. The setting changes nothing.

The setting opens the controls only: the log, the requests and the settings stay with this computer or the key's holder. The start's
warning about a server without a key says which of the two holds. With `--web-port` the controls are on the page's port alone.

- **`host` as a network address:** with `"host": "192.168.1.5"` nothing answers at `localhost`, and this computer counts as another
  device too. To control the server there, use `"host": "0.0.0.0"`, the setting or a key.
- **With `"allowed-host": "*"`:** do not switch the setting on without a key. Any name reaches the server then, and a page of
  another site, open in a browser that reaches the server, could control it under a name of its own.

## The Requests page

Requests in the top bar (`/api-monitor`) is the request monitor: the recent API calls, with a count of those running. Pick one to
read it:

- **Read:** the conversation as sent, then the thinking, the answer and any tool calls, with a line for its timing (time to
  first token, how much of it went to reading the prompt, the tokens from cache, then the decode rate).
- **Tools:** the tools the request offered, with their parameters.
- **Request:** the body as it arrived.
- **Response:** the JSON body the server replied with; a streamed reply has one only if it failed, and its text is under Read.

Keys: `j`/`k` or the arrows step through the list, the number keys pick the view, `c` copies it, `/` filters by id, path or model.
All, Active and Errors filter the list. The server keeps each model's recent requests in memory until it restarts, long
fields cut; Clear all empties it.

While Mistral 5 is writing a tool call, `GET /api/monitor?id=…` can include a `pending_tool_call` in the active request's
details. It shows the tool `name` (up to 240 characters) and the last 2,048 characters of `arguments`. When `truncated`
is true, the beginning of the arguments is missing. This text is **unvalidated** (`unvalidated: true`) and may be
incomplete or rejected. Never execute it. The preview disappears when the call ends and stays out of the request
list, history and client streams. Only validated calls enter `tool_calls`.
