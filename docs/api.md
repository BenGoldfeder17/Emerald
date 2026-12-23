# The API reference

The server answers its own API's OpenAPI 3.1 document at `/openapi.json`, and renders it at `/docs` (Swagger UI)
and `/redoc` (ReDoc). The pages ask a CDN for their UI and this process for the document, by a relative URL: a
server behind a proxy prefix serves all three, and an offline server still serves `/openapi.json` (the two pages
then have no UI to draw). The browser checks the scripts and stylesheet against the SHA-384 hashes in
`serve/api/openapi.py`. When updating a UI version, refresh its hashes from the matching npm package and
check that both pages still render.

- The document names the generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/messages` and
  `/v1/messages/count_tokens`, `/v1/responses`), the model list (`/v1/models`, `/v1/models/{model}`), the
  tokenizer (`/tokenize`, `/detokenize`), the server's own figures (`/health`, `/metrics`, `/props`, `/slots`,
  `/status`, `/v1/status`) and the controls (`/v1/load`, `/v1/unload`, `/sleep`, `/wake`, `/pause`, `/v1/vram`,
  `/v1/trace`, `/v1/cache/clear`, `/v1/answer_now`), with the llama.cpp and KoboldCpp compatibility routes
  (`/apply-template`, `/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount`).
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
- `/v1/messages/count_tokens` counts visual tokens using the same encoder and image access rules as
  `/v1/messages`. A count with images can load the model and reads the images. A text-only count needs
  no model load. Neither generates a reply.
- `POST /pause` refuses new inference and load requests with 503 and `Retry-After`. Existing requests continue, and health
  and status remain available. Send `{"unload": true}` to release loaded models too. If the response says `"unload": "busy"`,
  retry after requests drain. A successful server-wide `POST /wake` resumes admission.
- To serialize requests for one conversation on a batched engine, send `x-session-conversations: 1` alongside
  a stable session identifier such as `x-opencode-session-id`. This also applies to raw completions and Kobold
  generation. Give independent workers distinct identifiers to let them run concurrently.
- Streaming is described per route: `stream: true` answers `text/event-stream`, each API in its own event shape.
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
- A tool call that the token limit (or the context window) cuts is not sent as answer text and not as a whole call. The reply
  says that the limit ended it (`finish_reason: "length"`, `stop_reason: "max_tokens"`, a Responses status `incomplete`).
  Not streamed, the cut call is left out (the Responses API lists it as an `incomplete` item). Streamed, pieces already sent
  cannot be taken back: they are a call whose arguments are not complete JSON. Do not run it.
- A `json_schema` response format holds the answer to the schema's form, and the model reads the schema too, so that a field's
  description, unit or format counts. Mistral 5 and Muse Glimmer state it where their templates put it; for Qwen4, Cascade-3
  and Qwen3.8-27B, whose templates have no place for it, the server ends the system message with one line that holds it. It is part of the
  prompt: it counts as input tokens, and a request that adds, drops or changes the schema in a running conversation reads that
  conversation again. A `json_object` format states nothing on Qwen4, Cascade-3, Qwen3.8-27B and Muse Glimmer: say in your message what you want.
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
  the raw text they spell, as a second source for prompt lookup. On by default; the server setting `lookup-views`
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
The engine tokenizes and indexes it for each request, without reading it through the model. Requests that carry
pictures, and a server started without batch slots, run without the second source.
