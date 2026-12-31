# Documents

A message can carry a document, as on the hosted APIs: a PDF, an Office file or a text file, in a user turn or in a tool result. The model reads it on
every model and every API. Claude Code's Read tool sends a PDF this way, so asking Claude Code to read a paper, a datasheet or a spec
works against Basalt.

| API | Part | Bytes |
|---|---|---|
| Anthropic Messages | `{"type": "document", "source": {...}, "title": "...", "context": "..."}` | `source` of type `base64` (PDF or text), `text`, `content` or `url` |
| Chat Completions | `{"type": "file", "file": {"filename": "...", "file_data": "data:application/pdf;base64,..."}}` | `file_data` |
| Responses | `{"type": "input_file", "filename": "...", "file_data": "data:application/pdf;base64,..."}` | `file_data` or `file_url` |

The base64 may be on one line or wrapped in lines, as MIME encoders write it; spaces and line breaks in it are skipped, as in an
image's `data:` URL.

A `url` source or a `file_url` is an `http(s)` URL, a `file:` URL or a path, read under the same rules as an image named that way
([image sources](image-sources.md)): from this machine any of them, from elsewhere only hosts and directories the server allows. A
harness on the same machine can name the file instead of sending its bytes on every turn.

## Pages

Basalt adds `"pages"` beside a document's other fields (`file.pages` in Chat Completions): pages and ranges such as `"1-5,8"`. Only
those pages are read, under their own numbers, and the frame says which (`read="1-5,8"`). With a path, a harness can hand the model
pages 40-55 of a long manual without parsing it.

## What the model sees

- A PDF's text layer, page by page, inside `<document name="..." pages="N">` with a `[page K]` line before each page, so the model can
  name pages. A `context` (Anthropic) comes first, in `<context>`.
- A page with no text whose content is an image (a scan) is that image, read by the vision encoder like any image in a message
  (`[page K: scanned, as an image]`). A page with under 200 characters of text (a slide, a stamped scan) gives its text and then its
  largest image, when that has at least 512 x 512 pixels (`[page K, with its image]`). Images need `--vision`; a system prompt cannot
  hold one. An empty page says `[page K: no text]`.
- Where that image alone is not the page, the page is drawn as a PDF viewer shows it, and the drawing is what the model gets: a scan
  in the JBIG2 format, with 16 bits a value or gray with 2 or 4, one stored in strips or in layers, one that a mask cuts out or that
  is placed on its side, one too large to unpack, and a page without text that has only lines, a drawing or a stamp (`[page K: no
  text, as an image]`). A drawn page is about 2,000 pixels long and has 2 MiB at most. A page with text and no large image is its
  text: lines and charts on it are not drawn.
- The drawn pages of a request fill at most half of the model's context, each counted at the most a page can cost the model: 33 pages
  for Qwen4 with a context of 262,144 tokens, 15 for Muse with 131,072. They are counted from the beginning of the request. The pages
  after that are read as without the drawing, and the document ends with `[not drawn: 67 pages, from page 34 on. ...]`; `"pages"` in a
  request without the others gives them.
- A page that is turned in the file (its `/Rotate` entry) gives its image upright, as a PDF viewer shows it. An image of more than
  64 megapixels, such as an A1 scan at 300 dpi, is made smaller, and one that would pass 32 MiB is sent as a JPEG.
- What cannot be handed over is named. An image that is damaged gives `[page K: a scan this server cannot read (JPEG)]`, or, when the
  rest of the page can be read, that rest after `[page K: a scan; one of its layers (JPEG) cannot be read by this server, only the
  rest follows as an image]`. The server's log has a warning for such a document. Where nobody can tell whether all of a scan is
  there, it is `[page K: a scan that may be damaged, as far as it can be read, as an image]`.
- What a form's fields are filled in with follows their page under `[page K: filled form fields]`, one `name: value` line each in the
  order of the page. The name is the field's tooltip when it has one. A ticked box says `checked`, a group of options the one chosen.
  Empty and hidden fields are left out.
- A Word (`.docx`) file is its paragraphs and tables (cells split by ` | `, the rows of a table in a cell by `; `), with the text of
  content controls and text boxes in place and tracked changes as accepted, a PowerPoint (`.pptx`) file its slides' text in
  presentation order (`[slide K]`, `slides="N"`), an Excel (`.xlsx`) file each sheet's rows (`[sheet NAME]`, `sheets="N"`),
  a blank cell an empty place between its neighbours. A number in a date or time format is written out as `2025-12-25`, `13:30` or
  `2025-12-25 13:30`, a duration as hours and minutes (`37:30`); other numbers are the stored value, without the cell's format.
  How a Japanese word is read, which Word and Excel show in small letters above it, is left out.
  A line break stays a line break, a fixed hyphen stays a hyphen, and a Word formula is written on one line (`E=mc^2`,
  `(a+b)/2`, `x_1`, `√(2)`): enough to read it, not its full layout.
- A text document (`text/*`, JSON, YAML, XML) is its text. A `content` document (Anthropic) is its own text and image blocks.

The same bytes give the same text every time, and a parsed PDF is kept, so a conversation that resends its document on every turn keeps
its cached prefix and parses it once.

## How a page is drawn

PDFium, the PDF part of the Chromium browser, draws the pages. It comes with the Python package `pypdfium2`, which `uv sync` installs.
It reads files from strangers, so it runs in a process of its own: without a window, without PDFium's code for forms (this build has
no script engine), with at most 1 GiB of memory, a minute to start, 20 seconds for a page and two minutes for a file. On Windows it
also gives up the right to read or change the memory of other programs before it gets the file; it could still read the user's files and open network connections.
The process starts when a file has a page that needs it, and ends with the file, when the client leaves and when the server stops.
Two files are drawn at a time, and others that need no drawing do not wait for them. Nothing is written to the disk.

If it fails, the page keeps the note it has without it, the server's log says so, and nothing else is touched. After a page that took
too long the file's other pages are not tried. Such a file is read again when it is sent a minute later or more (then ten minutes, then
a hundred), so a conversation that holds it may get the picture in a later turn, and its prompt is read once more then.

No page is drawn without the package (an environment that could not be renewed offline), for a model without image input and in a
system prompt. Then several large images on a page give the largest and `[the largest of N images]`, and what cannot be read is
named as above, JBIG2 included.

## Refusals

Each is a 400 that names the document: a password-protected or unreadable PDF, one whose pages hold nothing but scans this server
cannot read (send them as pictures, or a copy with a text layer), more than 600 pages read, a page past the end, `pages`
on a text document, more than 64 MiB, more than 64 million characters of text or five minutes of reading in one PDF, an Office file
of more than 64 MiB unpacked or with a document type declaration (no Office program writes one), a media type other than PDF, Word, PowerPoint, Excel or text, text that is not UTF-8, a URL or path the image rules refuse. The server keeps no files: a `file_id` or a
`file` source is refused with the field to send instead. Citations are not produced.

A long scan is encoded in groups of some 13 to 18 pages, about half a minute of work each, and other requests get their turn in between. When its pages cannot fit
the model's context, the refusal comes as soon as that is certain (`prompt (at least N tokens)`): after eight pages at the latest when
all have one size.

In an earlier turn of the conversation the document becomes a note instead
([earlier pictures, videos and documents](image-sources.md)), so that the chat goes on.

## Example

```sh
curl -s 127.0.0.1:8080/v1/messages -H 'content-type: application/json' -d @- <<EOF
{"model": "model.basalt", "max_tokens": 1024, "messages": [{"role": "user", "content": [
  {"type": "document", "title": "paper.pdf",
   "source": {"type": "base64", "media_type": "application/pdf", "data": "$(base64 -w0 paper.pdf)"}},
  {"type": "text", "text": "What does section 3 measure?"}]}]}
EOF
```
