# The API reference

The server answers its own API's OpenAPI 3.1 document at `/openapi.json`, and renders it at `/docs` (Swagger UI)
and `/redoc` (ReDoc). The pages ask a CDN for their UI and this process for the document, by a relative URL: a
server behind a proxy prefix serves all three, and an offline server still serves `/openapi.json` (the two pages
then have no UI to draw). The browser checks the scripts and stylesheet against the SHA-384 hashes in
`serve/api/openapi.py`. When updating a UI version, refresh its hashes from the matching npm package and
check that both pages still render.

- The document names the generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/completions/stream`,
  `/v1/messages` and `/v1/messages/count_tokens`, `/v1/responses`), the model list (`/v1/models`, `/v1/models/{model}`), the
  tokenizer (`/tokenize`, `/detokenize`), the server's own figures (`/health`, `/metrics`, `/props`, `/slots`,
  `/status`, `/v1/status`) and the controls (`/v1/load`, `/v1/unload`, `/sleep`, `/wake`, `/pause`, `/v1/vram`,
  `/v1/trace`, `/v1/cache/clear`, `/v1/answer_now`), with the llama.cpp and KoboldCpp compatibility routes
  (`/apply-template`, `/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount`).
- Without an API key, `/status` and the page's log, request monitor and settings answer only the computer the server runs on, and
  `/props` leaves out `model_path` for other devices ([who sees what](console.md#who-sees-what-without-an-api-key)).
- Without an API key the controls (all of them but `/v1/answer_now`) answer only that computer too: another device gets `403`,
  `error.type` `forbidden` with `error.code` `network-control`, and nothing changes. `"network-control": true` [lets other devices
  control the server](console.md#letting-other-devices-control-the-server); with an API key, whoever has the key may.
- An error comes in the form of the API that was called: `/v1/messages` and `/v1/messages/count_tokens` answer
  `{"type": "error", "error": {"type": ..., "message": ...}}`. A request whose pictures or videos cannot be written because
  the server's disk is full gets `507`.
- `POST /v1/cache/clear` answers `200` once the caches are empty and `202` with `"status": "queued"` when the engine is busy with a
  long read or reply: they are emptied when it has ended ([emptying the conversation
  cache](running.md#emptying-the-conversation-cache-post-v1cacheclear)).
- A streamed request hears from the server at least about every 10 seconds while it waits: for its turn, a free place, memory or the
  read of its prompt, however many of these waits follow each other, and while its pictures, videos and documents are fetched and
  read. The request that itself starts the loading of the model hears nothing while it loads. Until the reply begins these signs are
  SSE comments (`: keep-alive`), on `/v1/responses` too: a client there whose timer counts events alone needs a limit longer than the
  reading of its longest video.
  The same holds while the model writes a call that `/v1/responses` sends in one piece at its end (`custom` tools, `tool_search`).
- A client without a stream that gives up while its pictures or video are read can ask again: the reading goes on until somebody
  else needs the engine, and the next try finds what is finished. A clip that was not finished is read to its end at the next try.
- On `/v1/responses`, replayed `compaction` or `context_compaction` snapshots leave one
  `[Compacted context unavailable]` notice in the system prompt. Send readable conversation items too.
  A snapshot alone returns HTTP 400.
- A `system` or `developer` message after the first keeps its role and its place on Qwen4, Muse Glimmer, Mistral 5 Nano and
  Cascade-3, whose prompt formats take a system turn anywhere, and on Qwen3.8-27B: its template refuses one, so the server
  writes the turn in the model's own form. On the other models it is sent as a user message in its place,
  and so is one that holds a picture. `/v1/responses` joins the text ones at the very start into one.
- On `/v1/messages`, a system message among the messages may say `"clear_at": "next_user_message"`: it is left out once a
  later user message (a tool result too) exists. The effort (`output_config`) and the tool changes such a message can carry
  in Anthropic's API are not read.
- On `/v1/messages` and `/v1/messages/count_tokens`, tools with `defer_loading: true` stay out of the prompt
  prefix. A client-side search returns `{"type": "tool_reference", "tool_name": "read_file"}` blocks inside
  `tool_result.content`. Keep the deferred definitions in `tools` on later turns so each search result can
  include the matching schemas. Expanded references together may take up to 64 MiB per request.
  The grammar and reply parser use the full tool list.
- `/v1/messages/count_tokens` counts visual tokens using the same encoder and image access rules as
  `/v1/messages`. A count with images can load the model and reads the images. A text-only count needs
  no model load. Neither generates a reply.
- `POST /pause` refuses new inference and load requests with 503 and `Retry-After`. Existing requests continue, and health
  and status remain available. Send `{"unload": true}` to release loaded models too. If the response says `"unload": "busy"`,
  retry after requests drain. A successful server-wide `POST /wake` resumes admission.
- To serialize requests for one conversation on a batched engine, send `x-session-conversations: 1` alongside
  a stable session identifier such as `x-opencode-session-id`. This also applies to raw completions and Kobold
  generation. Give independent workers distinct identifiers to let them run concurrently.
- A session identifier also pins Muse Glimmer's `Current date:` line: the date of the session's first render is
  kept for the session, so the prompt prefix survives midnight. An explicit `chat_template_kwargs.current_date`
  wins and becomes the pin; a request with no session identity uses the current date each render.
- Streaming is described per route: `stream: true` answers `text/event-stream`, each API in its own event shape.
- `POST /v1/completions/stream` is a streaming-input session: its NDJSON body's first line is the request
  object, and every line after is one input chunk (`{"prompt": text}` or `{"prompt_tokens": [ids]}`, optionally
  with `"sampling"` overrides or a `"max_tokens"` cap). The body is read as it arrives - chunked or by
  `Content-Length` - and each chunk continues the session's context while the session generates; the body's
  end ends the input. A chunk's sampling overrides apply to that chunk alone. The same sampler limits
  and `--more-samplers` setting as on `/v1/completions` apply. A bad override ends the session before
  that chunk generates, with HTTP 400 before the answer starts or an error event after it starts.
  Each chunk uses the first non-null cap in this order: the chunk's `max_tokens`,
  its `sampling.max_new`, then the request's cap. The cap must be an integer of at least -1. With no
  cap, or with a cap of 0 or -1, the reply can use the space left after all inputs and previous replies.
  The answer streams as SSE (`{"chunk": i, "text": ...}` per piece, `{"chunk": i, "done": ...}`
  at each chunk's end, `{"done": ...}` for the session); `"stream": false` answers the whole session as one
  JSON object. A session runs raw, as `/v1/completions` does: no chat template, no tool parsing. A token-id
  session (`prompt_tokens`) takes no string `stop`: a stop can cut a token, and the session continues with
  token ids, which cannot represent that prefix exactly - such a request is refused. The model's own end
  tokens still end each chunk, and text sessions take string stops as `/v1/completions` does.

  ```bash
  { printf '%s\n' '{"max_tokens": 64}'
    printf '%s\n' '{"prompt": "The capital of France is"}'
    printf '%s\n' '{"prompt": " and its largest city is"}'
  } | curl -N -X POST http://127.0.0.1:8080/v1/completions/stream \
        -H 'Content-Type: application/x-ndjson' -H "Authorization: Bearer $KEY" --data-binary @-
  # data: {"chunk": 0, "text": "..."} per piece, {"chunk": 0, "done": {...}} at the chunk's end,
  # {"done": {...}} for the session, data: [DONE] last. curl sends stdin whole (Content-Length);
  # the chunks continue the session either way. A client that streams the body (chunked) instead
  # feeds the session while it runs - the route reads both encodings alike.
  ```
- Authentication follows the server's `--api-key`: `Authorization: Bearer KEY` or `x-api-key`. The document and
  the two pages need no key; they carry none of the server's state.
- Basalt's fields beyond OpenAI's (the reasoning effort tiers, `thinking`, `repetition_penalty`,
  `penalty_last_n`, `session_id`) are named in each request's schema and kept where the model takes them.
- A model that makes up a tool's result when its thinking is off keeps thinking on for a request that offers tools, whatever
  the request says (`enable_thinking: false`, `reasoning_effort: "none"`, Anthropic's `thinking: {"type": "disabled"}`) or
  the server's `reasoning-effort` default is. Of Emerald's models only Nemotron-Labs Cascade-3 does. Its reply then carries
  `reasoning_content` and spends output tokens on it; the console says so once. With `max_tokens` below 128 there is no room for
  both, so the prompt ends with a short stock thought in place of the model's own, and the whole limit is the call's or the
  answer's ([figures](models/nemotronh.md#chat)). Thinking stays
  off as asked for a request without tools (or with `tool_choice: "none"`), for a forced call (`tool_choice` `required` or a
  named tool) and for a request that ends with the start of the assistant's reply.
- `tool_choice: "none"` keeps the request's tools in the prompt and ends it with "Do not call tools on this turn. Answer
  directly.", so that a chat that offers its tools on every turn is not read again. The reply holds no `tool_calls`: a call the model
  writes anyway is text. Emerald 1.2.0 left the tools out of the prompt.
- A tool call that the token limit (or the context window) cuts is not sent as answer text and not as a whole call. The reply
  says that the limit ended it (`finish_reason: "length"`, `stop_reason: "max_tokens"`, a Responses status `incomplete`).
  Not streamed, the cut call is left out (the Responses API lists it as an `incomplete` item). Streamed, pieces already sent
  cannot be taken back: they are a call whose arguments are not complete JSON. Do not run it. Mistral 5 sends a call only once
  it is complete, so there a cut call never appears.
- When Qwen4 or Cascade-3 ends its reply in a call that cannot be read, or Mistral 5 writes one call inside another or a whole call
  [without its opening mark](models/mistral5.md#chat-format), the server asks the model once to write the end of
  the reply again, and you get that in its place. If the second try holds no answer and no call, the reply holds what the model
  wrote first, as text. There is no second try for a forced call or with too little room left, and none for
  Mistral 5 with stop strings: then the first text is the reply at once.
- Qwen4 and Cascade-3 sometimes write a tool call inside their thinking. It is sent as a call when the thinking ends on it: the end of
  the thinking or of the reply follows, with nothing but more calls between. If the model goes on thinking instead ("no, I ask first"),
  the call was only considered and stays part of the thinking. So such a call arrives in one piece when the thinking ends, not word by
  word; calls after the thinking are streamed while they are written. A call at which the token limit ends the thinking is not sent.
- While the model writes a tool call, its arguments are held to the tool's schema ([`grammar`](configuration/index.md), on by
  default). The required parameters of a call, and the required keys of a JSON object in it, come in any order, up to six in
  one place. With seven or more the model has to write them in the order the schema lists them under `properties`. A model
  that begins with a later one can then write on until the token limit, so keep the required list at six or less where you can.
- A `json_schema` response format holds the answer to the schema's form, and the model reads the schema too, so that a field's
  description, unit or format counts. Mistral 5 and Muse Glimmer state it where their templates put it; for Qwen4, Cascade-3
  and Qwen3.8-27B, whose templates have no place for it, the server ends the system message with one line that holds it. It is part of the
  prompt: it counts as input tokens, and a request that adds, drops or changes the schema in a running conversation reads that
  conversation again. A `json_object` format states nothing on Qwen4, Cascade-3, Qwen3.8-27B and Muse Glimmer: say in your message what you want.
- Half of an emoji in a request (a program that cuts text by its length can leave one) is read as `U+FFFD`, the replacement character,
  and a reply that repeats the request's words holds that. The arguments of an earlier call that nest too deeply for the model's
  template are put into the prompt as text. A request whose own JSON nests about 1,000 levels deep or more cannot be read: 400.
- The three routes answer on both listeners of `--web-port`, as `/health` does: the API's documentation belongs
  to the API's port.

`serve/tests/test_openapi.py` holds the routes the document must name, so a route added without a word in the
document fails a test.
## Predicted output and prompt lookup

When a reply repeats text the conversation already holds, prompt lookup drafts the repeated tokens and one verify pass
keeps a whole window of them ([Qwen4-35B-A3B](models/qwen4-35b-a3b.md#drafting): up to 64 rows a pass with `"spec": 64`).
That needs the same tokens, and the same text spelled another way has other tokens. Two things let a reply be drafted
from text that is not in the prompt's tokens as written; both are drafts only, verified token by token, so a reply's
text does not change, and neither uses context:

- **JSON tool results.** A tool result that is a JSON value (`{"path": "a.py", "text": "..."}`) holds a file with
  `\n` and `\"` escapes, and a model whose tool calls carry raw parameter values (Qwen4's `<parameter=content>`) writes
  the file back with line breaks and quotes. The server hands the engine the strings inside JSON message contents as
  the raw text they spell, as a second source for prompt lookup, and a listing with numbered lines without its numbers
  (a tab, colon, bar or arrow behind them). On by default; the server setting `lookup-views`
  (`off`, `json`, `all`: [configuration](configuration/index.md)) turns it off or adds the reverse spelling.
- **`prediction`** (`/v1/chat/completions`, `/v1/messages` and `/v1/responses`, OpenAI's Predicted Outputs field:
  `{"type": "content", "content": "..."}`): the text the client expects most of the reply to be, for an edit the
  file as it is now. It is indexed the same way. Use it when the conversation holds the text in a form the reply
  will not repeat token for token (numbered lines, a diff, a summary of the file).

Measured on an RTX Spark N1X laptop (Qwen4-35B-A3B, `"spec": 64`, a request alone on the four-request server,
2026-12-19), a ~200-line file returned with three one-line edits:

| The file reaches the model as | The reply is | tok/s before | tok/s with this |
| --- | --- | ---: | ---: |
| text in the user's message | a code block | 780-850 | 810-860 |
| a JSON tool result | a `write_file` tool call | 200-250 | 735-760 |
| numbered lines in a tool result | a `write_file` tool call | 220-260 | 750-770 with `prediction` |

A request takes up to 512 KiB of such text: the prediction first, then the conversation's texts from the newest back.
The engine tokenizes and indexes it for each request, without reading it through the model. When the server closes the
thinking at a limit, or the answer has a temperature of its own, the engine goes on in a second run, and that run gets
it too: the same file from a JSON tool result came back at 790-820 tok/s behind such a thinking (174-227 before), and
from a listing with arrows at 845-855 tok/s (205-258 before; both 2026-12-28, a code block). Requests that carry
pictures, and a server started without batch slots, run without the second source.
