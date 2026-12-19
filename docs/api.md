# The API reference

The server answers its own API's OpenAPI 3.1 document at `/openapi.json`, and renders it at `/docs` (Swagger UI)
and `/redoc` (ReDoc). The pages ask a CDN for their UI and this process for the document, by a relative URL: a
server behind a proxy prefix serves all three, and an offline server still serves `/openapi.json` (the two pages
then have no UI to draw).

- The document names the generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/messages` and
  `/v1/messages/count_tokens`, `/v1/responses`), the model list (`/v1/models`, `/v1/models/{model}`), the
  tokenizer (`/tokenize`, `/detokenize`), the server's own figures (`/health`, `/metrics`, `/props`, `/slots`,
  `/status`, `/v1/status`) and the controls (`/v1/load`, `/v1/unload`, `/sleep`, `/wake`, `/v1/vram`, `/v1/trace`,
  `/v1/cache/clear`, `/v1/answer_now`), with the llama.cpp and KoboldCpp compatibility routes (`/apply-template`,
  `/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount`).
- Streaming is described per route: `stream: true` answers `text/event-stream`, each API in its own event shape.
- Authentication follows the server's `--api-key`: `Authorization: Bearer KEY` or `x-api-key`. The document and
  the two pages need no key; they carry none of the server's state.
- Basalt's fields beyond OpenAI's (the reasoning effort tiers, `thinking`, `repetition_penalty`,
  `penalty_last_n`, `session_id`) are named in each request's schema and kept where the model takes them.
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
