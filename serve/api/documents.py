"""Documents in message content: Anthropic `document` blocks, Chat Completions `file` parts and Responses `input_file`
parts become the text and image items every API's content is made of. A PDF gives its text layer page by page; a page
with little or no text gives its main embedded image (a scan, a slide's picture) to the vision encoder too, and what a form's
fields are filled in with follows their page. Plain-text documents give their text. Reading the same bytes again is a cache
hit, so a document resent on every turn of a conversation renders the same prompt and costs no second parse."""
from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import io
import logging
import posixpath
import re
import threading
import time
import urllib.parse
import zipfile
from collections import OrderedDict
from xml.etree import ElementTree

from serve.api import office_formats
from serve.earlier_turns import refused_document
from serve.engine.image_source import _WS, ImageRefused, ImageSources, load_image

DOCUMENT_PARTS = ("document", "file", "input_file")
MAX_DOCUMENT_BYTES = 64 << 20       # one document's bytes after base64
MAX_PAGES = 600                     # pages read from one PDF
MIN_SCAN_PIXELS = 64 * 64           # a smaller image on a page without text is decoration, not the page
SPARSE_TEXT = 200                   # a page with less text is read with its main image too (a stamped scan, a slide)
MIN_PICTURE_PIXELS = 512 * 512      # the main image of a page that has some text must be this large
MAX_PAGE_FIELDS = 4096              # annotations looked at on one page for its form fields
MAX_PDF_CHARS = 64 << 20            # characters of text from one PDF, its pages and form fields together (as an Office file's)
MAX_PDF_SECONDS = 300               # the time one PDF may take, looked at after each page and at each form field
_CACHE_ENTRIES = 32
_CACHE_CHARS = 128 << 20            # text and images the cache keeps, the newest document whatever its size

_cache: OrderedDict[str, tuple] = OrderedDict()
_cache_lock = threading.Lock()
_request = threading.local()                # the image-source policy of the request this thread serves
_parses = threading.Semaphore(2)            # PDFs are parsed outside the request turn: this bounds the CPU and memory
_OFFICE_TYPES = {"application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word (.docx)",
                 "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint (.pptx)",
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel (.xlsx)"}
MAX_PART_BYTES = 64 << 20           # one XML part of an Office file, unpacked
MAX_OFFICE_BYTES = 64 << 20         # all XML parts read from one Office file together, unpacked
MAX_OFFICE_ENTRIES = 10000          # archive entries allowed in one Office zip file
MAX_OFFICE_PARTS = 1000             # XML parts read from one Office file (guards repeated refs)
_TEXT_TYPES = ("application/json", "application/xml", "application/x-yaml", "application/yaml", "application/csv",
               "application/javascript", "application/x-sh")


def is_document(part) -> bool:
    return isinstance(part, dict) and part.get("type") in DOCUMENT_PARTS


def has_document(content) -> bool:
    return isinstance(content, list) and any(is_document(p) for p in content)


def expand_documents(content: list, keep_refused: bool = False) -> list:
    """`content` with each document part replaced by its text and image items, in place. A document beside other
    parts is set off from them by blank lines, so a tool result's caption and the document text stay apart. One that
    cannot be read raises, or with `keep_refused` leaves an item that holds its refusal (earlier_turns.settle_documents)."""
    out = []
    for k, part in enumerate(content):
        if not is_document(part):
            out.append(part)
            continue
        try:
            items = [dict(i) for i in _document_items(part)]
        except ValueError as e:
            if not keep_refused:
                raise
            items = [refused_document(_name_of(part), e)]
        if items and items[0]["type"] == "text" and k > 0:
            items[0]["text"] = "\n\n" + items[0]["text"]
        if items and items[-1]["type"] == "text" and k < len(content) - 1:
            items[-1]["text"] += "\n\n"
        out.extend(items)
    return out


@contextlib.contextmanager
def sources(allowed: ImageSources):
    """While a request is turned into messages: a document named by URL or path is read under `allowed`, the policy
    its images get. Outside one, every such document is refused."""
    _request.allowed = allowed
    try:
        yield
    finally:
        _request.allowed = None


def _fetch(source: str, name: str) -> bytes:
    try:
        return load_image(source, getattr(_request, "allowed", None) or ImageSources())
    except ImageRefused as e:
        raise ImageRefused(f"document {name!r}: {e}", f"document {_quoted(name)}: {e.log_line}") from e
    except ValueError as e:
        raise ValueError(f"document {name!r}: {e}") from None


def _name_of(part: dict) -> str:
    """A document part's name for the note in its place, quoted; "" when it has none."""
    spec = part.get("file") if part.get("type") == "file" else part
    source = part.get("source") if isinstance(part.get("source"), dict) else {}
    spec = spec if isinstance(spec, dict) else {}
    name = _given(spec.get("filename")) or _given(spec.get("title"))
    link = _given(spec.get("file_url")) or _given(source.get("url"))
    return _quoted(name or _url_name(link)) if name or link else ""


def _given(value) -> str:
    return value if isinstance(value, str) else ""


def _url_name(source: str) -> str:
    """The file name a URL or a path ends in (either separator)."""
    path = source
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]+://", source):
        try:
            parts = urllib.parse.urlsplit(source)
            path = urllib.parse.unquote(parts.path or (parts.netloc if parts.scheme.lower() == "file" else ""))
        except ValueError:
            path = ""
    return re.split(r"[\\/]", path.rstrip("\\/"))[-1] or "document"


# ------------------------------------------------------------------------------------------------ the part shapes
def _document_items(part: dict) -> tuple:
    kind = part["type"]
    if kind == "document":                                   # Anthropic Messages
        return _anthropic(part)
    spec = part.get("file") if kind == "file" else part      # Chat Completions nests the fields under "file"
    if not isinstance(spec, dict):
        raise ValueError(f"a {kind} part needs a \"file\" object with file_data")
    name = _given(spec.get("filename")) or "document"
    if spec.get("file_data"):
        media, data = _data_url(spec["file_data"], kind)
        return _read(data, media, name, None, spec.get("pages"))
    if spec.get("file_id"):
        raise ValueError(f"{kind}: this server keeps no files, so a file_id cannot be read; send the file's bytes "
                         "as file_data (a data: URL)")
    if isinstance(spec.get("file_url"), str) and spec["file_url"]:
        name = _given(spec.get("filename")) or _url_name(spec["file_url"])
        return _read(_fetch(spec["file_url"], name), "", name, None, spec.get("pages"))
    raise ValueError(f"a {kind} part needs file_data (a data: URL with the file's bytes) or file_url")


def _anthropic(part: dict) -> tuple:
    src = part.get("source")
    if not isinstance(src, dict):
        raise ValueError("a document block needs a source object")
    name = _given(part.get("title")) or "document"
    context = part.get("context") if isinstance(part.get("context"), str) else None
    kind = src.get("type")
    if kind == "base64":
        media = src.get("media_type")
        if media is not None and not isinstance(media, str):
            raise ValueError("a document's source.media_type must be a string")
        return _read(_b64(src.get("data"), "document source.data"), media or "", name, context,
                     part.get("pages"))
    if kind == "text":
        if not isinstance(src.get("data"), str):
            raise ValueError("a text document's source.data must be a string")
        return (_text_item(_wrap(name, None, context, _clean(src["data"]))),)
    if kind == "content":                                   # the client's own text and image blocks
        body = src.get("content")
        if isinstance(body, str):
            return (_text_item(_wrap(name, None, context, body)),)
        if not isinstance(body, list):
            raise ValueError("a content document's source.content must be a string or a list of blocks")
        head, tail = _header(name, None, context), "\n</document>"
        items = [_text_item(head)]
        for block in body:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if text is not None and not isinstance(text, str):
                    raise ValueError("a content document's text block must have a string text")
                items.append(_text_item(text or ""))
            elif isinstance(block, dict) and block.get("type") == "image":
                items.append(block)
            else:
                raise ValueError("a content document holds text and image blocks only")
        items.append(_text_item(tail))
        return tuple(items)
    if kind == "file":
        raise ValueError("document: this server keeps no files, so a file_id cannot be read; send the file's bytes "
                         "as a base64 source")
    if kind == "url":
        if not isinstance(src.get("url"), str) or not src["url"]:
            raise ValueError("a url document needs source.url")
        name = _given(part.get("title")) or _url_name(src["url"])
        return _read(_fetch(src["url"], name), "", name, context, part.get("pages"))
    raise ValueError(f"document source type {kind!r} is not supported (base64, text and content are)")


def _data_url(value, kind: str) -> tuple[str, bytes]:
    """file_data as (media type, bytes): a data: URL, or bare base64 as some clients send it."""
    if not isinstance(value, str):
        raise ValueError(f"{kind}: file_data must be a string")
    m = re.match(r"data:([^;,]*)(;[^,]*)?,", value, re.IGNORECASE)
    if not m:
        return "", _b64(value, f"{kind} file_data")
    body = value[m.end():]
    params = [p.strip().lower() for p in (m.group(2) or "").split(";") if p.strip()]
    if "base64" not in params:
        from urllib.parse import unquote_to_bytes
        raw = unquote_to_bytes(body)
        if len(raw) > MAX_DOCUMENT_BYTES:
            raise ValueError(f"{kind} file_data: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
        return m.group(1), raw
    return m.group(1), _b64(body, f"{kind} file_data")


def _b64(value, what: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a base64 string")
    value = value.translate(_WS)                        # line-wrapped base64, as an image's data: URL is read
    if len(value) > MAX_DOCUMENT_BYTES * 4 // 3 + 4:
        raise ValueError(f"{what}: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"{what} is not valid base64") from None


# ------------------------------------------------------------------------------------------------ reading
def _read(data: bytes, media: str, name: str, context: str | None, want=None) -> tuple:
    """A document's items; `want` (a Basalt extension: "1-5,8") names the PDF pages to read, None all of them."""
    if not isinstance(media, str):
        raise ValueError(f"document {name!r}: media_type must be a string")
    media = media.split(";")[0].strip().lower()
    pdf = data[:1024].lstrip().startswith(b"%PDF-")
    if media == "application/pdf" or (pdf and media in ("", "application/octet-stream")):
        if not pdf:
            raise ValueError(f"document {name!r} is not a PDF (it does not start with %PDF-)")
        key = f"pdf:{hashlib.sha256(data).hexdigest()}:{want!r}"
        with _cache_lock:
            hit = _cache.get(key)
            if hit is not None:
                _cache.move_to_end(key)
        if hit is None:
            with _parses:
                hit = _read_pdf(data, name, want)
            with _cache_lock:
                _cache[key] = hit
                while len(_cache) > _CACHE_ENTRIES or (
                        len(_cache) > 1 and sum(_chars(kept) for kept in _cache.values()) > _CACHE_CHARS):
                    _cache.popitem(last=False)
        pages, read, items = hit
        return _framed(name, pages, read, context, items)
    if want is not None:
        raise ValueError(f"document {name!r}: pages are named in PDF documents only")
    office = _office_kind(data) if media in _OFFICE_TYPES or media in ("", "application/octet-stream") else None
    if office:
        body, count = _read_office(data, name, office)
        return (_text_item(_wrap(name, None, context, body, count)),)
    if media in _OFFICE_TYPES:
        raise ValueError(f"document {name!r} is not a {_OFFICE_TYPES[media]} file")
    if media.startswith("text/") or media in _TEXT_TYPES or (media in ("", "application/octet-stream") and not pdf):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(f"document {name!r} is not UTF-8 text") from None
        return (_text_item(_wrap(name, None, context, _clean(text))),)
    raise ValueError(f"document {name!r}: media type {media!r} is not read (PDF, Word, PowerPoint, Excel and text "
                     "documents are)")


def _read_pdf(data: bytes, name: str, want) -> tuple[int, str | None, tuple]:
    """(pages, the pages read as named or None for all, items) for a PDF: a text item per run of text pages and an
    image item per page read as its image. Items carry page text only; _framed adds the frame."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValueError("this server cannot read PDF documents: pypdf is missing (`uv sync` in the Basalt folder)") \
            from None
    logging.getLogger("pypdf").setLevel(logging.ERROR)     # damaged-but-readable files warn on every object
    t0 = time.monotonic()
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"document {name!r} is a password-protected PDF")
        n = len(reader.pages)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001  pypdf raises many kinds on a damaged file
        raise ValueError(f"document {name!r} could not be read as a PDF: {e}") from None
    chosen, read = _page_list(want, n, name)
    if len(chosen) > MAX_PAGES:
        raise ValueError(f"document {name!r}: {len(chosen)} pages; at most {MAX_PAGES} are read per document "
                         "(name the ones to read with \"pages\")")
    items, text, scans, chars, filled, room = [], [], 0, 0, 0, _Room(MAX_PDF_CHARS)
    for k in chosen:
        try:
            page = reader.pages[k]
            body = _clean(page.extract_text() or "")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"document {name!r}: page {k + 1} could not be read: {e}") from None
        chars += len(body)
        try:
            room.take(len(body))
            fields = _filled_fields(page, room)
        except _NoRoom as e:
            raise ValueError(f"document {name!r}: {e} at page {k + 1} (name fewer pages with \"pages\")") from None
        filled += len(fields)
        form = f"[page {k + 1}: filled form fields]\n" + "\n".join(fields) + "\n" if fields else ""
        image = None if len(body) >= SPARSE_TEXT else _scan_of(page, MIN_PICTURE_PIXELS if body else MIN_SCAN_PIXELS)
        if image is None:
            text.append((f"[page {k + 1}]\n{body}\n" if body else f"[page {k + 1}: no text]\n") + form)
            continue
        scans += 1
        text.append(f"[page {k + 1}, with its image]\n{body}\n" if body else f"[page {k + 1}: scanned, as an image]\n")
        items.append(_text_item("\n".join(text)))
        items.append({"type": "image_url", "image_url": image})
        text = [form] if form else []
    if text:
        items.append(_text_item("\n".join(text)))
    print(f"[server] document: {_quoted(name)} {n} pages" + (f", read {read}" if read else "") +
          f", {scans} as images, {chars} chars of text" + (f", {filled} filled form fields" if filled else "") +
          f", {time.monotonic() - t0:.2f}s", flush=True)
    return n, read, tuple(items)


# ------------------------------------------------------------------------------------------------ the fields of a PDF form
def _entry(node, key: str, inherited: bool = False):
    """A dictionary's entry, or the nearest parent's when `inherited`; None when there is none or it cannot be read."""
    try:
        value = node.get_inherited(key) if inherited else node[key] if key in node else None
    except Exception:  # noqa: BLE001  a reference that does not resolve, a cycle of parents
        return None
    return None if type(value).__name__ == "NullObject" else value


class _NoRoom(Exception):
    """A PDF is over MAX_PDF_CHARS or MAX_PDF_SECONDS, in words."""


class _Room:
    """The characters and the time still allowed for a PDF. Any number of fields can name one stream or one list of options,
    so the size of the file does not bound their text: each read counts, and `EACH` more, so that reading empty ones ends
    too. A stream is decoded once, and one that cannot be decoded counts `BROKEN`, as it can cost as much as a long one."""
    EACH, BROKEN = 16, 1 << 20

    def __init__(self, left: int):
        self.left, self.ends = left, time.monotonic() + MAX_PDF_SECONDS
        self.shown: dict[int, tuple] = {}       # a list of options by its id: (the list, its export values' shown texts)
        self.streams: dict[int, tuple] = {}     # a stream by its id: (the stream, its text)

    def take(self, chars: int) -> None:
        self.left -= chars
        if self.left < 0:
            raise _NoRoom(f"its text is larger than {MAX_PDF_CHARS >> 20} MiB")
        if time.monotonic() > self.ends:
            raise _NoRoom(f"it takes longer than {MAX_PDF_SECONDS} s to read, so reading stopped")


def _pdf_text(value, room: _Room) -> str:
    """A text string, a name without its slash, or a text stream, as text. Its length is taken off `room`."""
    text = _decoded(value, room)
    room.take(len(text) + room.EACH)
    return text


def _decoded(value, room: _Room) -> str:
    if callable(getattr(value, "get_data", None)):
        if id(value) not in room.streams:
            try:
                data = value.get_data()
            except Exception:  # noqa: BLE001  a filter pypdf cannot decode
                room.take(room.BROKEN)
                data = b""
            room.take(len(data) // 4)                   # not turned into text only to be refused (at most 4 bytes a character)
            room.streams[id(value)] = (value, _decoded(data, room))
        return room.streams[id(value)][1]
    if isinstance(value, bytes):                        # text pypdf did not decode
        code = "utf-16" if value[:2] in (b"\xfe\xff", b"\xff\xfe") else "utf-8-sig" if value[:3] == b"\xef\xbb\xbf" else "latin-1"
        return value.decode(code, "replace")
    if isinstance(value, str):
        return value[1:] if type(value).__name__ == "NameObject" and value.startswith("/") else str(value)
    return str(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else ""


def _field_of(widget):
    """The form field a widget shows: the widget itself, or the parent that names it."""
    node = widget
    for _ in range(32):
        if _entry(node, "/T") is not None:
            return node
        node = _entry(node, "/Parent")
        if not isinstance(node, dict):
            return None
    return None


def _field_name(field, room: _Room) -> str:
    """A field's label: its tooltip, the name a form gives a reader, else its own name under its parents'."""
    label = _pdf_text(_entry(field, "/TU"), room).strip()
    if label:
        return label
    parts, node = [], field
    for _ in range(32):
        if not isinstance(node, dict):
            break
        part = _pdf_text(_entry(node, "/T"), room)
        if part:
            parts.append(part)
        node = _entry(node, "/Parent")
    return ".".join(reversed(parts))


def _options(options, room: _Room) -> dict[str, str]:
    """An option's export value -> the text the list shows. Fields may share the list: it is read once."""
    if not isinstance(options, list):
        return {}
    if id(options) not in room.shown:
        shown = {}
        for option in options:
            option = option.get_object()
            if isinstance(option, list) and len(option) == 2:
                shown[_pdf_text(option[0].get_object(), room)] = _pdf_text(option[1].get_object(), room)
        room.shown[id(options)] = (options, shown)
    return room.shown[id(options)][1]


def _field_value(field, widget, room: _Room) -> str:
    """A form field's value as a reader of the page sees it; "" for one left empty and for a push button."""
    kind, value = _entry(field, "/FT", True), _entry(field, "/V", True)
    flags = _entry(field, "/Ff", True)
    flags = int(flags) if isinstance(flags, (int, float)) else 0
    if kind == "/Btn":
        state = _pdf_text(value if value is not None else _entry(widget, "/AS"), room)
        if state in ("", "Off") or flags & 0x10000:     # a push button
            return ""
        if not flags & 0x8000:                          # a check box
            return "checked" if state.lower() in ("yes", "on", "1", "true", "x", "checked") else f"checked ({state})"
        options = _entry(field, "/Opt", True)           # a radio group: the option chosen, which may be a place in this list
        if state.isdigit() and isinstance(options, list) and int(state) < len(options):
            return _pdf_text(options[int(state)].get_object(), room)
        return state
    if kind == "/Sig":
        if not isinstance(value, dict):
            return ""
        signer = _pdf_text(_entry(value, "/Name"), room).strip()
        when = re.match(r"D:(\d{4})(\d\d)(\d\d)", _pdf_text(_entry(value, "/M"), room))
        return "signed" + (f" by {signer}" if signer else "") + (" on " + "-".join(when.groups()) if when else "")
    if kind == "/Ch":
        shown, texts = _options(_entry(field, "/Opt", True), room), []
        for v in value if isinstance(value, list) else [value]:
            chosen = _pdf_text(v.get_object() if isinstance(value, list) else v, room)
            if chosen:
                texts.append(shown.get(chosen, chosen))
                room.take(len(texts[-1]))
        return ", ".join(texts)
    text = _clean(_pdf_text(value, room))
    return "(hidden)" if text and flags & 0x2000 else text   # a password field shows dots


def _place(widget) -> tuple[float, float, float]:
    """Where a widget sits on its page: (its top edge, its left edge, its height); zeros when it does not say."""
    try:
        x0, y0, x1, y1 = (float(v.get_object()) for v in _entry(widget, "/Rect"))
    except (TypeError, ValueError):
        return 0.0, 0.0, 0.0
    return max(y0, y1), min(x0, x1), abs(y1 - y0)


def _reading_order(placed: list) -> list[str]:
    """Lines placed on a page as (top, left, height, line), in the order they are read: rows from the top of the page, a
    row from its left. A line is in a row when its top is within half the height of the row's first."""
    placed.sort(key=lambda p: -p[0])
    out, row = [], []
    for item in placed:
        if row and row[0][0] - item[0] > max(row[0][2], 4.0) / 2:
            out += [p[3] for p in sorted(row, key=lambda p: p[1])]
            row = []
        row.append(item)
    return out + [p[3] for p in sorted(row, key=lambda p: p[1])]


def _filled_fields(page, room: _Room) -> list[str]:
    """The filled form fields of a page, a `name: value` line each in reading order. A viewer draws them over the page, so
    its text layer has none of them. A field shown several times is read once; an empty one, a hidden one and a push
    button are left out. _NoRoom once the document's text is over its limit."""
    annots = _entry(page, "/Annots")
    placed, seen = [], set()
    for ref in (annots if isinstance(annots, list) else [])[:MAX_PAGE_FIELDS]:
        try:
            room.take(1)
            widget = ref.get_object()
            if not isinstance(widget, dict) or _entry(widget, "/Subtype") != "/Widget":
                continue
            field, flags = _field_of(widget), _entry(widget, "/F")
            if field is None or id(field) in seen or (isinstance(flags, int) and flags & 0x22):   # hidden, or not on screen
                continue
            value = _field_value(field, widget, room)
            if value:
                seen.add(id(field))
                placed.append((*_place(widget), f"{_field_name(field, room)}: {value}"))
        except _NoRoom:
            raise
        except Exception:  # noqa: BLE001  a damaged field is left out; the page still reads
            continue
    return _reading_order(placed)


def _page_list(want, n: int, name: str) -> tuple[list[int], str | None]:
    """The 0-based pages `want` names ("3", "1-5", "1-5,8", or a number), in order without repeats, and the 1-based
    ranges as text; None names every page."""
    if want is None:
        return list(range(n)), None
    if isinstance(want, int) and not isinstance(want, bool):
        want = str(want)
    usage = f"document {name!r}: pages must name pages and ranges such as \"1-5,8\", not {want!r}"
    if not isinstance(want, str) or not want.strip():
        raise ValueError(usage)
    chosen = set()
    for piece in want.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", piece)
        if not m:
            raise ValueError(usage)
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        if first < 1 or last < first:
            raise ValueError(usage)
        if last > n:
            raise ValueError(f"document {name!r}: page {last} is past its end ({n} pages)")
        chosen.update(range(first - 1, last))
    pages = sorted(chosen)
    runs, start = [], pages[0]
    for a, b in zip(pages, pages[1:] + [None]):
        if b != a + 1:
            runs.append(f"{start + 1}" if start == a else f"{start + 1}-{a + 1}")
            start = b
    return pages, ",".join(runs)


def _drawn_images(page) -> list:
    """The keys pypdf gives the images a page draws: those in its content, inside a form it draws and written into the
    content itself. The page's resources may name more: jsPDF and FPDF keep one dictionary for the whole file."""
    from pypdf.generic import ContentStream
    keys, forms = [k for k in page.images.keys() if k[0] == "~"], set()

    def walk(holder, content, path: tuple) -> None:
        resources = holder["/Resources"] if "/Resources" in holder else {}
        named = resources["/XObject"] if "/XObject" in resources else {}
        if not named:                                  # nothing to draw by name: the content need not be parsed
            return
        for name in dict.fromkeys(str(args[0]) for args, operator in content.operations if operator == b"Do" and args):
            drawn = named[name] if name in named else {}
            kind = drawn["/Subtype"] if "/Subtype" in drawn else None
            if kind == "/Image":
                keys.append((*path, name))
            elif kind == "/Form" and id(drawn) not in forms:   # once: a form may draw itself
                forms.add(id(drawn))
                walk(drawn, ContentStream(drawn, page.pdf), (*path, name))

    content = page.get_contents()
    if content is not None:
        walk(page, content, ())
    return keys


def _scan_of(page, min_pixels: int) -> str | None:
    """The largest image a page draws as a data: URL, or None when it has fewer than `min_pixels`."""
    try:
        keys = _drawn_images(page)
    except Exception:  # noqa: BLE001  content or resources pypdf cannot read
        return None
    best, size = None, 0
    for key in keys:
        try:
            img = page.images[key]
            pil = img.image
        except Exception:  # noqa: BLE001  an image filter pypdf cannot decode
            continue
        if pil is None:
            continue
        pixels = pil.width * pil.height
        if pixels > size:
            best, size = (img, pil), pixels
    if best is None or size < min_pixels:
        return None
    img, pil = best
    if (pil.format or "").upper() == "JPEG" and img.data[:2] == b"\xff\xd8":
        raw, media = img.data, "image/jpeg"           # the scan's own bytes, not a second encoding
    else:
        out = io.BytesIO()
        if pil.mode not in ("RGB", "L", "RGBA", "LA"):
            pil = pil.convert("RGB")
        pil.save(out, format="PNG")
        raw, media = out.getvalue(), "image/png"
    return f"data:{media};base64,{base64.b64encode(raw).decode()}"


# ------------------------------------------------------------------------------------------------ Office files
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def _archive(data: bytes) -> zipfile.ZipFile:
    """The zip archive of `data`, refused before its central directory is read when it lists too many entries:
    reading it allocates an object for every record, and the count in the end record is only a claim. Every record
    starts with its signature, so the signatures are an upper bound on the entries."""
    if data.count(b"PK\x01\x02") > MAX_OFFICE_ENTRIES:
        raise ValueError(f"an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})")
    return zipfile.ZipFile(io.BytesIO(data))


def _office_kind(data: bytes) -> str | None:
    if not data.startswith(b"PK\x03\x04"):
        return None
    try:
        with _archive(data) as z:
            names = {i.filename for i in z.infolist()}
    except (zipfile.BadZipFile, ValueError) as e:
        if isinstance(e, ValueError) and "too many entries" in str(e):
            raise
        return None
    for part, kind in (("word/document.xml", "docx"), ("ppt/presentation.xml", "pptx"), ("xl/workbook.xml", "xlsx")):
        if part in names:
            return kind
    return None


def _read_office(data: bytes, name: str, kind: str) -> tuple[str, str]:
    """(text, the frame's count attribute) of a Word, PowerPoint or Excel file."""
    try:
        with _archive(data) as z:
            names = {i.filename for i in z.infolist()}
            state = [0, 0]   # [cumulative unpacked bytes read, XML parts read]
            part = lambda path: _xml(z, path, state)   # noqa: E731
            if kind == "docx":
                return _docx(part("word/document.xml")), ""
            if kind == "pptx":
                slides = _targets(part, "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels", "ppt/",
                                  f"{_PR}Relationship", "sldIdLst")
                body = "\n\n".join(f"[slide {k}]\n" + _paragraphs(part(path), f"{_A}p", f"{_A}t", f"{_A}br")
                                    for k, (_, path) in enumerate(slides, 1))
                return body, f'slides="{len(slides)}"'
            book = part("xl/workbook.xml")
            sheets = _targets(lambda path: book if path == "xl/workbook.xml" else part(path), "xl/workbook.xml",
                              "xl/_rels/workbook.xml.rels", "xl/", f"{_PR}Relationship", "sheets")
            dates, date1904 = _cell_styles(z), office_formats.uses_1904(book)
            shared = [_text_of_node(si, f"{_S}t") for si in part("xl/sharedStrings.xml").findall(f"{_S}si")] \
                if "xl/sharedStrings.xml" in names else []
            room, texts = [MAX_OFFICE_BYTES], []   # characters of cell text still allowed, over all sheets
            for title, path in sheets:
                texts.append(f"[sheet {title}]\n" + _sheet(part(path), shared, room, dates, date1904))
            return "\n\n".join(texts), f'sheets="{len(sheets)}"'
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001  a damaged archive or XML part
        raise ValueError(f"document {name!r} could not be read as a {kind} file: {e}") from None


def _xml(z: zipfile.ZipFile, path: str, state: list[int] | None = None):
    if state is not None:
        state[1] += 1
        if state[1] > MAX_OFFICE_PARTS:
            raise ValueError(f"an Office file has more than {MAX_OFFICE_PARTS} XML parts")
    info = z.getinfo(path)
    if info.file_size > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    remaining = MAX_OFFICE_BYTES - state[0] if state is not None else MAX_PART_BYTES
    if info.file_size > remaining:
        raise ValueError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    cap = min(MAX_PART_BYTES, remaining)
    with z.open(info) as f:
        raw = f.read(cap + 1)
    if len(raw) > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    if len(raw) > remaining:
        raise ValueError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    if state is not None:
        state[0] += len(raw)
    return ElementTree.fromstring(raw)


def _cell_styles(z: zipfile.ZipFile) -> list:
    """What the cell styles of an Excel file show numbers as. The style sheet has its own count against the size limits,
    and one that is missing or cannot be read leaves every number as it is: it never refuses the file."""
    try:
        return office_formats.cell_styles(_xml(z, "xl/styles.xml", [0, 0]))
    except Exception:  # noqa: BLE001
        return []


def _resolve_ooxml_target(base: str, target: str) -> str:
    """Resolve an OOXML relationship Target against `base` (handling ./, ../, leading /, and backslashes)."""
    target = target.replace("\\", "/")
    raw = target.lstrip("/") if target.startswith("/") else base + target
    norm = posixpath.normpath(raw).lstrip("/")
    if norm in ("", ".", "..") or norm.startswith("../"):
        return ""
    return norm


def _targets(part, main: str, rels: str, base: str, rel_tag: str, list_tag: str) -> list[tuple[str, str]]:
    """(name, part path) of the slides or sheets `main` lists, in its order, through its relationships."""
    links = {r.get("Id"): r.get("Target", "") for r in part(rels).iter(rel_tag)
             if (r.get("TargetMode") or "").lower() != "external"}
    out = []
    for node in next((n for n in part(main).iter() if n.tag.endswith("}" + list_tag)), ElementTree.Element("x")):
        target = links.get(node.get(f"{_R}id"), "")
        if target:
            resolved = _resolve_ooxml_target(base, target)
            if resolved:
                out.append((node.get("name") or "", resolved))
    return out


def _text_of_node(node, tag: str) -> str:
    return "".join(t.text or "" for t in node.iter(tag))


def _paragraphs(root, p_tag: str, t_tag: str, br_tag: str) -> str:
    """The paragraphs' text, a line each. A text belongs to the innermost paragraph around it: read for each paragraph it is
    in, a file of paragraphs inside each other would give its text many times over."""
    found, todo = [], [(root, None)]
    while todo:
        node, words = todo.pop()
        if node.tag == p_tag:
            words = []
            found.append(words)
        elif node.tag == t_tag and words is not None:
            words.append(node.text or "")
        elif node.tag == br_tag and words is not None:
            words.append(None)
        todo += [(child, words) for child in reversed(node)]
    return "\n".join(line for line in map(office_formats.paragraph_line, found) if line.strip())


def _docx(root) -> str:
    """The body's paragraphs and tables in order, a content control's in its place."""
    around = (f"{_W}sdt", f"{_W}sdtContent", f"{_W}customXml")          # what may stand around blocks, rows and cells
    unread = (f"{_MC}Fallback", f"{_W}del", f"{_W}moveFrom")            # a text box again for old readers, and what a change took away

    math = (f"{_M}oMath", f"{_M}oMathPara")

    def inside(node, tag: str):
        """The children of `node` named `tag`, those in content controls included."""
        for child in node:
            if child.tag == tag:
                yield child
            elif child.tag in around:
                yield from inside(child, tag)

    def words(node, out: list[str]) -> None:
        for child in node:
            if child.tag == f"{_W}t":
                out.append(child.text or "")
            elif child.tag == f"{_W}tab":
                out.append("\t")
            elif child.tag in (f"{_W}br", f"{_W}cr"):
                out.append("\n")
            elif child.tag == f"{_W}noBreakHyphen":
                out.append("-")
            elif child.tag == f"{_W}sym":
                out.append(office_formats.symbol(child))
            elif child.tag in math:
                out.append(office_formats.formula(child, unread))
            elif child.tag == f"{_W}p":              # a text box's, anchored in the paragraph: lines of their own
                if out and not out[-1].endswith("\n"):
                    out.append("\n")
                words(child, out)
                out.append("\n")
            elif child.tag not in unread:
                words(child, out)

    def lines(node, in_cell: bool = False) -> list[str]:
        """A line for each paragraph and table row. A table in a cell is one line without ` | `: its cells are not the row's."""
        found = []
        for child in node:
            if child.tag == f"{_W}p":
                out = []
                words(child, out)
                found.append("".join(out))
            elif child.tag == f"{_W}tbl":
                rows = [[" ".join(lines(cell, True)).strip() for cell in inside(row, f"{_W}tc")] for row in inside(child, f"{_W}tr")]
                found += ["; ".join(" ".join(row) for row in rows)] if in_cell else [" | ".join(row) for row in rows]
            elif child.tag in around:
                found += lines(child, in_cell)
        return found

    body = root.find(f"{_W}body")
    return _clean("\n".join(lines(body) if body is not None else []))


def _column(ref: str | None) -> int:
    """The column a cell reference names, counted from 0 ("C7" is 2); -1 when it names none a sheet has."""
    m = re.match(r"([A-Z]{1,3})[0-9]", ref or "")
    n = 0
    for letter in m.group(1) if m else "":
        n = n * 26 + ord(letter) - 64
    return n - 1 if n <= 16384 else -1


def _sheet(root, shared: list[str], room: list[int], dates: list, date1904: bool) -> str:
    """A sheet's rows as text, each value in its column: a sheet stores no blank cell, so a value is put where its cell
    says, with empty places before it and none after the row's last one. A number in a date's or a time's style
    (`dates`, office_formats.cell_styles) is written out. `room[0]` is the characters of cell text still
    allowed in the whole file: a cell that names a shared string is as long as the string, so the size of the file does
    not bound it."""
    rows = []
    for row in root.iter(f"{_S}row"):
        cells, at = [], -1
        for c in row.findall(f"{_S}c"):
            at = max(at + 1, _column(c.get("r")))
            kind, v = c.get("t"), c.find(f"{_S}v")
            if kind == "s" and v is not None and (v.text or "").isdigit() and int(v.text) < len(shared):
                cell = shared[int(v.text)]
            elif kind == "inlineStr":
                cell = _text_of_node(c, f"{_S}t")
            elif kind == "b" and v is not None:
                cell = "TRUE" if v.text == "1" else "FALSE"
            else:
                cell = (v.text or "") if v is not None else ""
            if not cell:
                continue
            blank = at - len(cells)
            size = len(cell)                    # of a date, the number it is stored as
            if kind in (None, "n"):
                cell = office_formats.cell_value(cell, c, dates, date1904)
            room[0] -= size + 3 * (blank + 1)
            if room[0] < 0:
                raise ValueError(f"the text of an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB")
            cells += [""] * blank + [cell]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------------ text
def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _quoted(name: str) -> str:
    """A client-given name as one quoted line."""
    return '"' + re.sub(r"[\x00-\x1f\x7f]+", " ", name).replace('"', "'") + '"'


def _header(name: str, pages: int | None, context: str | None, read: str | None = None) -> str:
    head = (f"<document name={_quoted(name)}" + (f" pages=\"{pages}\"" if pages is not None else "") +
            (f" read=\"{read}\"" if read else "") + ">\n")
    return head + (f"<context>{context}</context>\n" if context else "")


def _wrap(name: str, pages: int | None, context: str | None, body: str, count: str = "") -> str:
    head = _header(name, pages, context)
    if count:
        head = head.replace(">\n", f" {count}>\n", 1)
    return f"{head}{body}\n</document>"


def _framed(name: str, pages: int, read: str | None, context: str | None, items: tuple) -> tuple:
    """A PDF's cached page items inside its document frame."""
    items = [dict(i) for i in items]
    head = _header(name, pages, context, read)
    if items and items[0]["type"] == "text":
        items[0]["text"] = head + items[0]["text"]
    else:
        items.insert(0, _text_item(head))
    if items[-1]["type"] == "text":
        items[-1]["text"] = items[-1]["text"].rstrip("\n") + "\n</document>"
    else:
        items.append(_text_item("</document>"))
    return tuple(items)


def _chars(read: tuple) -> int:
    """The characters a PDF's cached items hold, images as the data: URLs they are."""
    return sum(len(item["text"] if item["type"] == "text" else item["image_url"]) for item in read[2])


def _text_item(text: str) -> dict:
    return {"type": "text", "text": text}
