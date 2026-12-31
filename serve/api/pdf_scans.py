"""The picture a PDF page is read as when it has little or no text: the largest image it draws, upright as the page is
shown, within the limits a picture has on this server, and in words what else is on the page and cannot be handed over.
Where that image is not the page (one of several, in a format pypdf cannot read, cut out by a mask, placed on its side) or
there is none, the page is drawn instead (serve/api/pdf_draw.py), when that can be done.
One unpacked picture is held at a time, whatever the number of pages and of pictures on a page."""
from __future__ import annotations

import base64
import contextlib
import io
import math
import re
import warnings
import zlib
from typing import NamedTuple

from serve.api.pdf_draw_child import CHECK_MASKS, CHECK_NOTHING, CHECK_PICTURES
from serve.engine.image_source import IMAGE_MAX_BYTES
from serve.engine.vision import IMAGE_MAX_PIXELS

MIN_SCAN_PIXELS = 64 * 64           # a smaller image on a page without text is decoration, not the page
MIN_PICTURE_PIXELS = 512 * 512      # the main image of a page that has some text must be this large
SMALLER_PIXELS = 32_000_000         # what a picture above IMAGE_MAX_PIXELS is scaled to: more than any model looks at
BESIDE = 4                          # a picture with 1/BESIDE of the main one's pixels or more is a part of the page, not a logo
DRAWN_BYTES = 2 << 20               # a drawn page that is larger as a PNG is a photograph: a JPEG, coarser until it is no larger
DEPTH = "{} bits a value"           # pypdf reads 16 as if they were 8, and gives gray of 2 or 4 as black
UNPACKED_BYTES = 180_000_000        # one picture in memory where pypdf's own limit is too low: a 1 bit A0 page at 300 dpi
_FORMATS = {"/JBIG2Decode": "JBIG2", "/JPXDecode": "JPEG 2000", "/CCITTFaxDecode": "CCITT fax", "/DCTDecode": "JPEG",
            "/FlateDecode": "Flate", "/LZWDecode": "LZW", "/RunLengthDecode": "run length"}
_UPRIGHT = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
MOST_BOXES = 4096                   # places kept of one picture
_PAINTS = re.compile(rb"(?:^|[\s\])>])(?:[fbB]\*?|[FSs]|sh|T[jJ]|['\"])(?=\s|$)")     # the operators that put ink on a page
_DRAWS = re.compile(rb"(/[^\s/<>\[\](){}%]+)\s+Do(?=\s|$)")
_RESTARTS = re.compile(rb"\xff\xdd\0\x04(?!\0\0)")      # a JPEG whose data has marks to start again at
INK_PIECE, INK_EDGE = 1 << 16, 512  # searched at once: a search holds Python's lock, and every thread of the server waits
INK_BYTES = 16 << 20                # looked through in one page or form: what paints nothing until there is as good as empty


class Scan(NamedTuple):
    """What a page gives beside its text. `lost` says why a picture on it that matters could not be read, "" when none."""
    image: str | None = None        # a data: URL
    lost: str = ""
    of: int = 1                     # `image` is the largest of this many, when another one is no small thing beside it
    bare: bool = False              # the page has no picture of its own: `image` is what else it draws
    doubt: bool = False             # nobody can tell whether a picture in the drawn page is all there


class _Drawn(NamedTuple):
    key: tuple | str                # what page.images takes
    stream: object                  # the image object; None for one written into the page's content
    quarters: int                   # how many quarter turns to the left the page draws it with
    flipped: bool                   # drawn as in a mirror
    boxes: list                     # where it lies each time it is drawn: (left, bottom, right, top), in the page's units
    written: dict | None = None     # the dictionary of one written into the page's content, with the short names it may have


class _Lost(NamedTuple):
    pixels: int
    why: str
    stream: object = None           # None for one written into the page's content
    there: bool = False             # its values were read, but not what they mean or the mask it is seen through


class _Known(NamedTuple):
    """What is kept of a picture of the file once it was unpacked: the pages of a slide deck draw one background."""
    stream: object                  # held, so that its id() names no other object
    size: int                       # its pixels; 0 when it cannot be read
    lost: list                      # _Lost: what of it cannot be read
    shown: dict                     # quarter turns to the right -> (its data: URL or None, why it has none)


def page_text(number: int, body: str, scan: Scan) -> str:
    """What the prompt says of a page before its picture, or in place of one."""
    page = f"[page {number}"
    if scan.image is None:
        lost = f"{page}: a scan this server cannot read ({scan.lost})]\n" if scan.lost else ""
        return f"{page}]\n{body}\n{lost}" if body else lost or f"{page}: no text]\n"
    rest = f"one of its layers ({scan.lost}) cannot be read by this server, only the rest follows as an image]\n"
    if body:
        text = f"{page}, with its image]\n{body}\n" + (f"{page}: {rest}" if scan.lost else "")
        text += f"{page}: its image may be damaged, and is shown as far as it can be read]\n" if scan.doubt else ""
    elif scan.doubt:
        text = f"{page}: a scan that may be damaged, as far as it can be read, as an image]\n"
    else:
        text = f"{page}: a scan; {rest}" if scan.lost else f"{page}: {'no text' if scan.bare else 'scanned'}, as an image]\n"
    return text + (f"[the largest of {scan.of} images]\n" if scan.of > 1 else "")


def scan_of(page, has_text: bool, look, known: dict, draw=None) -> Scan:
    """The picture of a page. `look` is called before each picture is unpacked and raises when the time is up. `known` is
    one dictionary for all pages of a file, empty at first. `draw` gives the page as pdf_draw.Drawn (or None), told what to check."""
    try:
        return _scan_of(page, has_text, look, known, draw)
    finally:
        _forget_page(page)


def _scan_of(page, has_text: bool, look, known: dict, draw) -> Scan:
    least = MIN_PICTURE_PIXELS if has_text else MIN_SCAN_PIXELS
    drawn, lost = _drawn_images(page)
    best, best_size, sizes, seen = None, 0, [], set()
    for item in drawn:
        if item.stream is not None:
            if id(item.stream) in seen:                     # one picture under two names
                continue
            seen.add(id(item.stream))
        look()
        img = pil = None                                    # the last one's memory, before the next is unpacked
        was = known.get(id(item.stream))
        if was is None:
            try:
                img, pil = _unpacked(page, item)
                size = pil.width * pil.height
                was = _Known(item.stream, size, _finer(item.stream, size), {})
            except Exception as e:  # noqa: BLE001  a filter or a damaged picture pypdf cannot decode
                about = item.written if item.stream is None else item.stream
                claimed = max(map(_claimed, (about, *_masks(item.stream))))
                was = _Known(item.stream, 0, [_Lost(claimed, _why(about, e), item.stream, there=item.stream is None)], {})
            finally:
                _forget(item.stream)
            if item.stream is not None:
                known[id(item.stream)] = was
        lost += was.lost
        if was.size:
            sizes.append((was.size, item.boxes))
        if was.size > best_size:
            best, best_size = (was, item, img, pil), was.size
    img = pil = None
    lost = [x for x in lost if x.pixels >= MIN_SCAN_PIXELS]
    missing = sum(x.pixels for x in lost)
    why = max(lost, key=lambda x: x[:2]).why if missing >= least and missing * BESIDE >= best_size else ""
    beside = [(size, boxes) for size, boxes in sizes if size * BESIDE >= best_size]
    main = best is not None and best_size >= least
    if draw is not None and (why or (_partly(page, best[1], best_size, len(beside), has_text, known) or _in_pieces(page, best[1], drawn) if main else
                                     _in_strips(page, beside, least) or not has_text and _has_content(page, look, known))):
        look()
        sheet = _sheet(draw, lost if why else [], why, len(beside) if main else 0, best_size >= MIN_SCAN_PIXELS, look)
        if sheet is not None:
            return sheet
    if not main:
        return Scan(lost=why)
    was, item, data, pil = best
    # A page that is not turned keeps its picture as it is stored: a sideways table in a report is upright there.
    turn = _rotation(page)
    turn = (turn - item.quarters) % 4 if turn else 0
    if turn not in was.shown:
        look()
        try:
            if pil is None:                                 # known from a page that showed another one, or it turned
                data, pil = _unpacked(page, item)
            was.shown[turn] = _data_url(data, pil, turn), ""
        except Exception as e:  # noqa: BLE001  a stored JPEG that ends too early
            was.shown[turn] = None, _why(item.stream, e)
        finally:
            _forget(item.stream)
    image, failed = was.shown[turn]
    return Scan(image, why, len(sizes) if len(beside) > 1 else 1) if image else Scan(lost=failed)


# ------------------------------------------------------------------------------------------------ a page that is drawn
def _partly(page, item: _Drawn, size: int, beside: int, has_text: bool, known: dict) -> bool:
    """Whether a page's main picture, which can be read, does not show the page as a viewer does. A picture placed on its
    side beside text is a figure of a report, upright as it is stored; without text, or over the whole page, it is the page."""
    turned = item.quarters and not _rotation(page) and (not has_text or item.quarters == 2 or _covers(page, item.boxes[:1], 0.8))
    return beside > 1 or item.flipped or bool(turned) or _cut_out(item.stream, size, known)


def _in_strips(page, pictures: list, least: int) -> bool:
    """Whether pictures (size, boxes) that are each too small to be the page are the page together: a scan in many strips.
    White strips may be one picture that is drawn many times; a single picture drawn so is a pattern."""
    return len(pictures) > 1 and sum(size * len(boxes) for size, boxes in pictures) >= least and \
        _covers(page, (box for _, boxes in pictures for box in boxes), 0.5)


def _in_pieces(page, main: _Drawn, drawn: list[_Drawn]) -> bool:
    """Whether the main picture goes on in others, however small: they lie at its edge, as wide or as high as it is, and
    make up the page with it. The last strip of a scan is what was left over."""
    places = [box for item in drawn if item is not main for box in item.boxes]
    for low, high in ((0, 2), (1, 3)):                      # as wide, above and below; as high, at its sides
        whole = list(main.boxes[0])
        near = 0.01 * max(whole[2] - whole[0], whole[3] - whole[1])
        beside = [box for box in places if abs(box[low] - whole[low]) <= near and abs(box[high] - whole[high]) <= near]
        start, end = 1 - low, 3 - low
        for box in sorted(beside, key=lambda box: box[start]):
            if abs(box[start] - whole[end]) <= near < box[end] - whole[start]:
                whole[end] = max(whole[end], box[end])
        for box in sorted(beside, key=lambda box: -box[end]):
            if abs(box[end] - whole[start]) <= near < whole[end] - box[start]:
                whole[start] = min(whole[start], box[start])
        if whole != list(main.boxes[0]) and _covers(page, [whole], 0.5):
            return True
    return False


def _covers(page, boxes, share: float) -> bool:
    """Whether the boxes together have at least `share` of the page's area."""
    try:
        paper = abs(float(page.cropbox.width) * float(page.cropbox.height))
    except Exception:  # noqa: BLE001  no box, or no numbers in it
        return False
    return sum((right - left) * (top - bottom) for left, bottom, right, top in boxes) >= share * paper > 0


def _sheet(draw, lost: list[_Lost], why: str, main: int, scanned: bool, look=None) -> Scan | None:
    """The page as it is drawn; None when what can be done without that is no worse. `why` is what the page's note says of
    `lost`; the note stays when the drawing does not show that either. `main`: how many main pictures pypdf can read."""
    sheet = draw(CHECK_MASKS if any(_masks(x.stream) for x in lost) else CHECK_PICTURES if why or main else CHECK_NOTHING)
    if sheet is None or not why and sheet.failed:           # one that pypdf could read
        return None
    if why and not main and sheet.failed >= sum(x.pixels for x in lost):        # nothing of its pictures is on it
        return None
    doubt = False
    if why and not sheet.failed:
        whole = [_is_whole(x, look) for x in lost]
        if False not in whole:
            why, doubt = "", None in whole
    pil = sheet.picture()
    empty = all(low == high for low, high in pil.getextrema())
    if why and (main == 1 or empty) or (main or doubt) and empty:
        return None
    return Scan() if empty else Scan(_drawn_url(pil), why, bare=not scanned and not lost, doubt=doubt)


def _is_whole(x: _Lost, look=None) -> bool | None:
    """Whether a picture pypdf could not read is all there; None when nobody can tell. PDFium says whether it could read
    one, but not that a JPEG or the values of a picture end too early: those it draws as far as they go."""
    if x.there:
        return True
    kind = _filter(x.stream) if x.stream is not None else ""
    if kind == "/DCTDecode":
        try:
            return _is_whole_jpeg(x.stream.get_data())
        except Exception:  # noqa: BLE001  cut off, or no JPEG at all
            return False
        finally:
            _forget(x.stream)
    if kind == "/FlateDecode":
        raw_filter = x.stream["/Filter"] if "/Filter" in x.stream else x.stream["/F"] if "/F" in x.stream else None
        if not isinstance(raw_filter, list) or len(raw_filter) == 1:
            return _has_all_values(x.stream, look)
    if x.why in ("too large", "JBIG2", DEPTH.format(16)):
        return True
    if x.stream is None or kind not in ("/FlateDecode", "/LZWDecode", "/RunLengthDecode", "/ASCIIHexDecode", "/ASCII85Decode", ""):
        return None
    try:
        return len(x.stream.get_data()) >= _bytes_of(x.stream)
    except Exception:  # noqa: BLE001  damaged for pypdf, but PDFium drew it
        return None
    finally:
        _forget(x.stream)


def _is_whole_jpeg(data: bytes) -> bool | None:
    """Whether a JPEG has data down to its last rows, with or without its end mark and whatever stands before its start.
    One without the mark is whole when bytes put after it change nothing; None when that does not tell. Raises for one that
    is damaged."""
    from PIL import Image
    data = data[max(0, data.find(b"\xff\xd8")):]
    if _has_end(data):
        _check_jpeg(data)
        return True
    with Image.open(io.BytesIO(data), formats=("JPEG",)) as pil:
        if pil.info.get("progressive"):                     # its last scans may be missing: that shows nowhere
            return None
    if len({_eighth(data + more + b"\xff\xd9") for more in (b"", b"\x55" * 4096, b"\xaa" * 4096)}) > 1:
        return False
    return None if _RESTARTS.search(data) else True         # cut off before a restart mark, it takes no more bytes either


def _bytes_of(stream) -> int:
    """The bytes a picture's size needs."""
    space = stream["/ColorSpace"] if "/ColorSpace" in stream else ""
    kind = space[0] if isinstance(space, list) and space else space
    values = {"/DeviceRGB": 3, "/RGB": 3, "/CalRGB": 3, "/Lab": 3, "/DeviceCMYK": 4, "/CMYK": 4}.get(str(kind), 1)
    if kind == "/ICCBased":
        values = int(space[1].get_object()["/N"])
    bits = int(stream["/BitsPerComponent"]) if "/BitsPerComponent" in stream else 1
    return (int(stream["/Width"]) * values * bits + 7) // 8 * int(stream["/Height"])


def _has_all_values(stream, look=None) -> bool | None:
    """Whether a Flate picture unpacks to as many bytes as its size needs. They are counted in bounded pieces, not kept."""
    try:
        left = _bytes_of(stream)
        raw = stream._data
    except Exception:  # noqa: BLE001  damaged
        return False
    if left <= 0 or not isinstance(raw, (bytes, bytearray, memoryview)):
        return False
    if left > UNPACKED_BYTES:
        return None
    unpack = zlib.decompressobj()
    try:
        for at in range(0, len(raw), 1 << 14):
            buf = raw[at:at + (1 << 14)]
            while buf:
                if look is not None:
                    look()
                got = len(unpack.decompress(buf, min(1 << 20, left)))
                left -= got
                if left <= 0:
                    return True
                buf = unpack.unconsumed_tail
                if not got:
                    break
            if unpack.eof:
                return False
        if look is not None:
            look()
        left -= len(unpack.flush())
    except zlib.error:
        return False
    return left <= 0


def _has_content(page, look, known: dict) -> bool:
    """Whether a page without text or a picture shows something: lines, letters that are no text, a stamp put on it."""
    data = None
    with contextlib.suppress(Exception):
        for note in page["/Annots"] if "/Annots" in page else ():
            if note.get_object().get("/Subtype") not in ("/Widget", "/Link", "/Popup"):     # a form's fields are read as text
                return True
    with contextlib.suppress(Exception):
        content = page.get_contents()
        data = content.get_data() if content is not None else None
    return data is not None and _paints(page, data, look, known)


def _paints(holder, content: bytes, look, known: dict) -> bool:
    """Whether the content of a page or a form fills, strokes or writes anything, a form it draws included. `known` keeps
    the answer for each form of the file: many pages may draw one."""
    names = _shows(content, look)
    if names is True:
        return True
    try:
        resources = holder["/Resources"] if "/Resources" in holder else {}
        named = resources["/XObject"] if "/XObject" in resources else {}
    except Exception:  # noqa: BLE001  a reference that does not resolve
        return False
    for name in names:
        name, form, data = name.decode("latin-1"), {}, None
        with contextlib.suppress(Exception):
            form = named[name] if name in named else {}
            if "/Subtype" in form and form["/Subtype"] == "/Form":
                key = ("ink", id(form))
                if key not in known:
                    known[key] = form, False                # until it is known: a form may draw itself
                    kept = getattr(form, "decoded_self", None) is not None
                    data = form.get_data()
        if data is not None:
            if not kept:                                    # nor kept for this: a file may have many
                _forget(form)
            known[key] = form, _paints(form, data, look, known)
        if form and known.get(("ink", id(form)), (None, False))[1]:
            return True
    return False


def _shows(content: bytes, look) -> bool | list[bytes]:
    """True when the content itself puts ink on the page, else the names of what it draws."""
    names, most = {}, min(len(content), INK_BYTES)
    for at in range(0, most, INK_PIECE):
        look()
        end = min(len(content), at + INK_PIECE + INK_EDGE)
        # a word that touches the end of the piece may go on there: the next piece holds it whole
        ink = _PAINTS.search(content, at, end)
        if ink and (ink.end() < end or end == len(content)):
            return True
        names |= {m[1]: None for m in _DRAWS.finditer(content, at, end) if m.end() < end or end == len(content)}
    return list(names)


def _cut_out(stream, size: int, known: dict) -> bool:
    """Whether a mask that pypdf leaves aside hides a part of the picture. `known` keeps the answer for each mask of the
    file: many pages may draw one picture, and many pictures be seen through one mask."""
    if stream is None:
        return False
    try:
        for key in ("/Mask", "/SMask"):
            mask = stream[key] if key in stream else None
            if isinstance(mask, list):                      # the colours that do not show: white ones make no difference
                most = (1 << int(stream["/BitsPerComponent"])) - 1
                if _has_palette(stream) or "/Decode" in stream or len(mask) not in (2, 6) or \
                        any(low * 10 < most * 9 for low in mask[::2]) or any(high < most for high in mask[1::2]):
                    return True
            elif hasattr(mask, "get_data") and (key == "/Mask" or _claimed(mask) != size):     # pypdf applies the others
                if (key, id(mask)) not in known:
                    known[key, id(mask)] = mask, _hides(mask, 0xff if key == "/SMask" else 0)
                if known[key, id(mask)][1]:
                    return True
    except Exception:  # noqa: BLE001  a damaged dictionary: what is hidden is not known
        return True
    return False


def _hides(mask, shows: int) -> bool:
    """Whether a mask has a place where its picture does not show; `shows` is the byte of eight places, or of one, that do
    when the mask does not say it is the other way round."""
    try:
        if "/Decode" in mask and float(mask["/Decode"][0]) == 1:
            shows ^= 0xff
        bits = int(mask["/BitsPerComponent"]) if "/BitsPerComponent" in mask else 1
        unused, row = -int(mask["/Width"]) * bits % 8, (int(mask["/Width"]) * bits + 7) // 8
        data = mask.get_data()[:row * int(mask["/Height"])]     # a stream may unpack to far more than that
        if bits == 8:                                       # nearly all of the ink is all of it to the eye
            return bool(data.translate(None, bytes(range(250, 256) if shows else range(6))))
        if unused and row:                                  # the bits that fill a row's last byte mean nothing
            fill, data = (1 << unused) - 1, bytearray(data)
            data[row - 1::row] = data[row - 1::row].translate(bytes(v | fill if shows else v & ~fill for v in range(256)))
        return bool(data.strip(bytes((shows,))))
    except Exception:  # noqa: BLE001  a mask pypdf cannot read: what it hides is not known
        return True
    finally:
        _forget(mask)


def _drawn_url(pil) -> str:
    """A drawn page as a data: URL, the same bytes each time: without loss, or a JPEG for a photograph. With at most
    DRAWN_BYTES a page, those a request may have drawn (pdf_draw.most_pages) stay under 90 MiB at 262,144 tokens."""
    from PIL import ImageChops
    red, green, blue = pil.split()
    if ImageChops.difference(red, green).getbbox() is None and ImageChops.difference(green, blue).getbbox() is None:
        pil = red
    out = io.BytesIO()
    pil.save(out, format="PNG", compress_level=1)
    raw, media = (out.getvalue(), "image/png") if out.tell() <= DRAWN_BYTES else (_drawn_jpeg(pil), "image/jpeg")
    return f"data:{media};base64,{base64.b64encode(raw).decode()}"


def _drawn_jpeg(pil) -> bytes:
    raw = b""
    for quality, colours in ((95, 0), (90, 0), (80, 0), (65, 0), (50, 0), (50, 2), (30, 2)):       # 2: the colours at half the size
        out = io.BytesIO()
        pil.save(out, format="JPEG", quality=quality, subsampling=colours)
        raw = out.getvalue()
        if len(raw) <= DRAWN_BYTES:
            break
    return raw


# ------------------------------------------------------------------------------------------------ what a page draws
def _drawn_images(page) -> tuple[list[_Drawn], list[_Lost]]:
    """The images a page draws: those in its content, inside a form it draws and written into the content itself, and
    the written ones that cannot be read. The page's resources may name more: jsPDF and FPDF keep one
    dictionary for the whole file. Content that pypdf cannot read ends the list."""
    from pypdf.generic import ContentStream
    try:
        written, broken = [k for k in page.images.keys() if k[0] == "~"], False
    except Exception:  # noqa: BLE001  pypdf unpacks these all at once, and one it cannot decode hides every other image
        written, broken = [], True
        page._content_stream_images = {}
    named_ones, lost, forms, turns = [], [], set(), []

    def walk(holder, content, path: tuple, matrix: tuple) -> None:
        resources = holder["/Resources"] if "/Resources" in holder else {}
        named = resources["/XObject"] if "/XObject" in resources else {}
        if not named and (path or not (written or broken)):     # nothing to draw by name: the content need not be parsed
            return
        names, saved = {}, []                               # the places of each picture drawn here, None for what is none
        for args, operator in content.operations:
            if operator == b"cm":
                matrix = _times(args, matrix)
            elif operator == b"q":
                saved.append(matrix)
            elif operator == b"Q":
                matrix = saved.pop() if saved else matrix
            elif operator == b"INLINE IMAGE" and not path:
                turns.append((*_placing(matrix), [_box(matrix)], args["settings"]))
                if broken:
                    lost.append(_Lost(_claimed(args["settings"]), _why(args["settings"], None)))
            elif operator == b"Do" and args:
                name = str(args[0])
                if name in names:
                    if names[name] is not None and len(names[name]) < MOST_BOXES:
                        names[name].append(_box(matrix))
                    continue
                names[name], drawn = None, named[name] if name in named else {}
                kind = drawn["/Subtype"] if "/Subtype" in drawn else None
                if kind == "/Image":
                    names[name] = [_box(matrix)]
                    named_ones.append(_Drawn((*path, name), drawn, *_placing(matrix), names[name]))
                elif kind == "/Form" and id(drawn) not in forms:   # once: a form may draw itself
                    forms.add(id(drawn))
                    walk(drawn, ContentStream(drawn, page.pdf), (*path, name), _times(drawn.get("/Matrix"), matrix))

    with contextlib.suppress(Exception):
        content = page.get_contents()
        if content is not None:
            walk(page, content, (), _UPRIGHT)
    turns += [(0, False, [(0.0,) * 4])] * (len(written) - len(turns))
    return [_Drawn(key, None, *turns[k]) for k, key in enumerate(written)] + named_ones, lost


def _times(args, matrix: tuple) -> tuple:
    """The matrix after `args` (six numbers of the file) is put before it; the matrix as it was when they are none."""
    try:
        a, b, c, d, e, f = (float(v) for v in args)
    except (TypeError, ValueError):
        return matrix
    p, q, r, s, t, u = matrix
    return a * p + b * r, a * q + b * s, c * p + d * r, c * q + d * s, e * p + f * r + t, e * q + f * s + u


def _placing(matrix: tuple) -> tuple[int, bool]:
    """How a picture is drawn: (the quarter turns to the left, whether mirrored). No turns for one drawn mirrored or
    without a size."""
    a, b, c, d = matrix[:4]
    area = a * d - b * c
    if not all(map(math.isfinite, (a, b, c, d, area))) or area <= 0:
        return 0, area < 0
    return round(math.atan2(b, a) / (math.pi / 2)) % 4, False


def _box(matrix: tuple) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) of a picture drawn with this matrix; no place for numbers that are none."""
    a, b, c, d, e, f = matrix
    box = (e + min(a, 0, c, a + c), f + min(b, 0, d, b + d), e + max(a, 0, c, a + c), f + max(b, 0, d, b + d))
    return box if all(map(math.isfinite, box)) else (0.0,) * 4


def _rotation(page) -> int:
    """The quarter turns to the right a viewer shows the page with; 0 for a value that is no such turn."""
    try:
        turn = float(page.rotation)
        return int(turn // 90) % 4 if turn % 90 == 0 else 0
    except Exception:  # noqa: BLE001  not a number, infinite, a reference that does not resolve
        return 0


# ------------------------------------------------------------------------------------------------ one picture
def _unpacked(page, item: _Drawn) -> tuple[bytes | None, object]:
    """(the picture as a file, the picture) of a drawn image; None for a file that must be written anew. Raises when it
    cannot be decoded."""
    from PIL import Image
    from pypdf import apply_configuration
    from pypdf.errors import LimitReachedError
    about = (item.written or {}) if item.stream is None else item.stream
    bits = next((about[key] for key in ("/BitsPerComponent", "/BPC") if key in about), 8)
    if bits == 16 and _filter(about) != "/JPXDecode":
        raise _Depth(16)
    if item.stream is not None and _is_black(item.stream, bits):
        raise _Depth(bits) if bits in (2, 4) else ValueError("a colour space pypdf does not know")
    try:
        img = page.images[item.key]
    except LimitReachedError:                               # above 18 megapixels in colour, or 75 with one byte a pixel
        warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)      # large on purpose, and made smaller
        if item.stream is not None and _filter(item.stream) == "/DCTDecode" and "/Decode" not in item.stream:
            data = item.stream.get_data()                   # a JPEG is a file as it is stored
            _check_jpeg(data)
            return None, Image.open(io.BytesIO(data), formats=("JPEG",))
        with apply_configuration(image_maximum_buffer_size=UNPACKED_BYTES):
            img = page.images[item.key]
    if img.image is None:
        raise ValueError("not a picture")
    if img.image.mode[0] in "IF":                           # a JPEG 2000 says it itself
        raise _Depth(16)
    if img.image.mode == "P":                               # numbers without their colours: black all over
        raise _Depth(bits) if bits < 8 else ValueError("a colour space pypdf does not know")
    return img.data, img.image


class _Depth(ValueError):
    """A picture with so many bits a value that pypdf hands it on wrongly."""


def _is_black(stream, bits: int) -> bool:
    """Whether pypdf hands on the values of a picture as numbers without their colours. Its finished picture does not tell
    behind a soft mask. A JPEG or a fax says itself what its values are."""
    from pypdf.generic import NullObject
    kind = _filter(stream)
    if kind in ("/DCTDecode", "/JPXDecode", "/CCITTFaxDecode", "/JBIG2Decode"):
        return False

    def first(space) -> object:
        space = space.get_object()
        return space[0] if isinstance(space, list) and space else space

    space = stream["/ColorSpace"] if "/ColorSpace" in stream else NullObject()
    if isinstance(space, list) and len(space) == 1:
        space = space[0].get_object()
    name = first(space)
    if name == "/Indexed":                                  # it knows a palette behind two filters only, and none of inks or in Lab
        return bits in (2, 4, 8) and (kind not in ("/FlateDecode", "/RunLengthDecode") or first(space[1]) in ("/Separation", "/DeviceN", "/Lab"))
    return bits in (2, 4) and space != "/DeviceRGB" or name == "/Lab" or name == "/Separation" and first(space[2]) == "/Lab"


def _has_palette(stream) -> bool:
    space = stream["/ColorSpace"] if "/ColorSpace" in stream else ""
    return isinstance(space, list) and bool(space) and space[0] in ("/Indexed", "/I")


def _check_jpeg(data: bytes) -> None:
    """Raises for a JPEG that is cut off or badly damaged. All of it is read, at an eighth of its size, which takes little
    memory. Pillow reads over smaller damage that the engine refuses, so the stored file is never handed on."""
    if not _has_end(data):
        raise ValueError("a JPEG without its end")
    _eighth(data)


def _has_end(data: bytes) -> bool:
    return data.find(b"\xff\xd9", max(0, data.rfind(b"\xff\xda"))) >= 0      # behind the last start of a scan: a thumbnail has one too


def _eighth(data: bytes) -> bytes:
    """The pixels of a JPEG at an eighth of its size."""
    from PIL import Image
    with Image.open(io.BytesIO(data), formats=("JPEG",)) as pil:
        pil.draft(None, (pil.width // 8, pil.height // 8))
        return pil.tobytes()


def _filter(stream) -> str:
    """The name of the filter that makes the picture out of the stream's bytes."""
    try:
        value = stream["/Filter"] if "/Filter" in stream else stream["/F"] if "/F" in stream else ""
        return str((value[-1] if value else "") if isinstance(value, list) else value)
    except Exception:  # noqa: BLE001  a damaged dictionary
        return ""


def _why(stream, error: Exception | None) -> str:
    """Why a picture cannot be read, in a word: its format, or its size. Nothing the file names itself gets into the text."""
    if type(error).__name__ in ("LimitReachedError", "DecompressionBombError"):
        return "too large"
    if type(error).__name__ == "DependencyError":           # the picture's own format or its mask's
        return "JBIG2"
    if isinstance(error, _Depth):
        return DEPTH.format(int(error.args[0]))
    return _FORMATS.get(_filter(stream) if stream is not None else "", "damaged")


def _claimed(stream) -> int:
    """The pixels an image's dictionary claims. The file may say anything: it decides a note, never what is read."""
    try:
        w, h = (int(stream[long] if long in stream else stream[short]) for long, short in (("/Width", "/W"), ("/Height", "/H")))
        return w * h if w > 0 and h > 0 else 0
    except Exception:  # noqa: BLE001  not there, or no number
        return 0


def _masks(stream) -> list:
    """The images that say where a picture shows."""
    out = []
    for key in ("/SMask", "/Mask"):
        with contextlib.suppress(Exception):                # a reference that does not resolve
            if key in stream and hasattr(stream[key], "get_data"):
                out.append(stream[key])
    return out


def _finer(stream, size: int) -> list[_Lost]:
    """The black and white masks with far more pixels than their picture. A scan in layers draws its writing so:
    a coarse picture of the ink's colours through a fine mask. pypdf hands on the colours alone."""
    return [_Lost(_claimed(m), _why(m, None), stream, there=True) for m in _masks(stream)
            if _claimed(m) >= 2 * size and (m.get("/BitsPerComponent", 1) == 1 or _filter(m) == "/JBIG2Decode")]


def _forget(stream) -> None:
    """Drops the unpacked bytes pypdf keeps on an image and its masks for as long as the file is open."""
    seen = set()
    while hasattr(stream, "decoded_self") and id(stream) not in seen:
        seen.add(id(stream))
        stream.decoded_self = None
        try:
            stream = stream["/SMask"] if "/SMask" in stream else None
        except Exception:  # noqa: BLE001  a reference that does not resolve
            return


def _forget_page(page) -> None:
    """Drops what pypdf keeps of a page that was read: the pictures written into its content, and the content."""
    page._content_stream_images = None
    with contextlib.suppress(Exception):
        contents = page["/Contents"] if "/Contents" in page else None
        for part in contents if isinstance(contents, list) else [contents]:
            _forget(part.get_object() if part is not None else None)


# ------------------------------------------------------------------------------------------------ the picture for the model
def _data_url(data: bytes | None, pil, turn: int) -> str:
    """The picture as a data: URL, turned `turn` quarters to the right: a JPEG's own bytes and any other as PNG when it is
    upright and within the limits of a picture. Without `data` it is a JPEG that is written anew."""
    jpeg = (pil.format or "").upper() == "JPEG" and (data is None or data[:2] == b"\xff\xd8")
    large = pil.width * pil.height > IMAGE_MAX_PIXELS
    as_it_is = jpeg and not turn and not large and not _tagged(pil)
    if as_it_is and data is None:                 # with its own tables, as pypdf writes the smaller ones
        out = io.BytesIO()
        pil.save(out, format="JPEG", quality="keep")
        data = out.getvalue()
    if as_it_is and len(data) <= IMAGE_MAX_BYTES:
        raw, media = data, "image/jpeg"           # the scan's own bytes, not a second encoding
    else:
        if large:
            pil = _smaller(pil)
        if turn:
            from PIL import Image
            pil = pil.transpose((Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_90)[turn - 1])
        raw, media = (_jpeg(pil), "image/jpeg") if jpeg else _png(pil)
    return f"data:{media};base64,{base64.b64encode(raw).decode()}"


def _tagged(pil) -> bool:
    """Whether a JPEG says itself that it is turned: the page decides that, and the encoder would turn it once more."""
    try:
        return pil.getexif().get(0x0112, 1) not in (None, 0, 1)
    except Exception:  # noqa: BLE001  damaged camera data
        return False


def _smaller(pil):
    """The picture scaled down to SMALLER_PIXELS or fewer; a JPEG to half its sides while it is decoded, which takes a
    quarter of the memory."""
    from PIL import Image
    if (pil.format or "").upper() == "JPEG":
        pil.draft(None, (pil.width // 2, pil.height // 2))
        if pil.width * pil.height <= IMAGE_MAX_PIXELS:
            return pil
    if pil.mode not in ("RGB", "L", "RGBA", "LA"):
        pil = pil.convert("L" if pil.mode == "1" else "RGB")
    scale = math.sqrt(min(1.0, SMALLER_PIXELS / (pil.width * pil.height)))
    return pil.resize((max(1, int(pil.width * scale)), max(1, int(pil.height * scale))), Image.Resampling.LANCZOS)


def _png(pil) -> tuple[bytes, str]:
    if pil.mode not in ("RGB", "L", "RGBA", "LA"):
        pil = pil.convert("RGB")
    out = io.BytesIO()
    pil.save(out, format="PNG")
    if out.tell() > IMAGE_MAX_BYTES:                # grain, in colour
        return _jpeg(pil), "image/jpeg"
    return out.getvalue(), "image/png"


def _jpeg(pil) -> bytes:
    """The picture as a JPEG of high quality, smaller by steps while it is over the limit of a picture's bytes."""
    if pil.mode in ("RGBA", "LA"):                  # a JPEG has no transparency: the page is white
        from PIL import Image
        pil = pil.convert("RGBA")
        paper = Image.new("RGB", pil.size, (255, 255, 255))
        paper.paste(pil, mask=pil.getchannel("A"))
        pil = paper
    elif pil.mode not in ("RGB", "L"):
        pil = pil.convert("RGB")
    while True:
        out = io.BytesIO()
        pil.save(out, format="JPEG", quality=95, subsampling=0)
        if out.tell() <= IMAGE_MAX_BYTES:
            return out.getvalue()
        pil = pil.resize((max(1, pil.width * 3 // 4), max(1, pil.height * 3 // 4)))
