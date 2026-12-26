"""The picture a PDF page is read as when it has little or no text: the largest image it draws, upright as the page is
shown, within the limits a picture has on this server, and in words what else is on the page and cannot be handed over.
One unpacked picture is held at a time, whatever the number of pages and of pictures on a page."""
from __future__ import annotations

import base64
import contextlib
import io
import math
import warnings
from typing import NamedTuple

from serve.engine.image_source import IMAGE_MAX_BYTES
from serve.engine.vision import IMAGE_MAX_PIXELS

MIN_SCAN_PIXELS = 64 * 64           # a smaller image on a page without text is decoration, not the page
MIN_PICTURE_PIXELS = 512 * 512      # the main image of a page that has some text must be this large
SMALLER_PIXELS = 32_000_000         # what a picture above IMAGE_MAX_PIXELS is scaled to: more than any model looks at
BESIDE = 4                          # a picture with 1/BESIDE of the main one's pixels or more is a part of the page, not a logo
UNPACKED_BYTES = 180_000_000        # one picture in memory where pypdf's own limit is too low: a 1 bit A0 page at 300 dpi
_FORMATS = {"/JBIG2Decode": "JBIG2", "/JPXDecode": "JPEG 2000", "/CCITTFaxDecode": "CCITT fax", "/DCTDecode": "JPEG",
            "/FlateDecode": "Flate", "/LZWDecode": "LZW", "/RunLengthDecode": "run length"}
_UPRIGHT = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


class Scan(NamedTuple):
    """What a page gives beside its text. `lost` says why a picture on it that matters could not be read, "" when none."""
    image: str | None = None        # a data: URL
    lost: str = ""
    of: int = 1                     # `image` is the largest of this many, when another one is no small thing beside it


class _Drawn(NamedTuple):
    key: tuple | str                # what page.images takes
    stream: object                  # the image object; None for one written into the page's content
    quarters: int                   # how many quarter turns to the left the page draws it with


class _Known(NamedTuple):
    """What is kept of a picture of the file once it was unpacked: the pages of a slide deck draw one background."""
    stream: object                  # held, so that its id() names no other object
    size: int                       # its pixels; 0 when it cannot be read
    lost: list                      # (pixels, why) of what of it cannot be read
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
    else:
        text = f"{page}: a scan; {rest}" if scan.lost else f"{page}: scanned, as an image]\n"
    return text + (f"[the largest of {scan.of} images]\n" if scan.of > 1 else "")


def scan_of(page, has_text: bool, look, known: dict) -> Scan:
    """The picture of a page. `look` is called before each picture is unpacked and raises when the time is up. `known` is
    one dictionary for all pages of a file, empty at first."""
    try:
        return _scan_of(page, MIN_PICTURE_PIXELS if has_text else MIN_SCAN_PIXELS, look, known)
    finally:
        _forget_page(page)


def _scan_of(page, least: int, look, known: dict) -> Scan:
    drawn, lost = _drawn_images(page)                       # lost: (pixels, why) of each picture that cannot be read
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
                claimed = max(map(_claimed, (item.stream, *_masks(item.stream))))
                was = _Known(item.stream, 0, [(claimed, _why(item.stream, e))], {})
            finally:
                _forget(item.stream)
            if item.stream is not None:
                known[id(item.stream)] = was
        lost += was.lost
        if was.size:
            sizes.append(was.size)
        if was.size > best_size:
            best, best_size = (was, item, img, pil), was.size
    img = pil = None
    lost = [x for x in lost if x[0] >= MIN_SCAN_PIXELS]
    missing = sum(x[0] for x in lost)
    why = max(lost)[1] if missing >= least and missing * BESIDE >= best_size else ""
    if best is None or best_size < least:
        return Scan(lost=why)
    beside = sum(size * BESIDE >= best_size for size in sizes)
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
    return Scan(image, why, len(sizes) if beside > 1 else 1) if image else Scan(lost=failed)


# ------------------------------------------------------------------------------------------------ what a page draws
def _drawn_images(page) -> tuple[list[_Drawn], list[tuple[int, str]]]:
    """The images a page draws: those in its content, inside a form it draws and written into the content itself, and
    (pixels, why) of written ones that cannot be read. The page's resources may name more: jsPDF and FPDF keep one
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
        names, saved = set(), []
        for args, operator in content.operations:
            if operator == b"cm":
                matrix = _times(args, matrix)
            elif operator == b"q":
                saved.append(matrix)
            elif operator == b"Q":
                matrix = saved.pop() if saved else matrix
            elif operator == b"INLINE IMAGE" and not path:
                turns.append(_quarters(matrix))
                if broken:
                    lost.append((_claimed(args["settings"]), _why(args["settings"], None)))
            elif operator == b"Do" and args and str(args[0]) not in names:
                name = str(args[0])
                names.add(name)
                drawn = named[name] if name in named else {}
                kind = drawn["/Subtype"] if "/Subtype" in drawn else None
                if kind == "/Image":
                    named_ones.append(_Drawn((*path, name), drawn, _quarters(matrix)))
                elif kind == "/Form" and id(drawn) not in forms:   # once: a form may draw itself
                    forms.add(id(drawn))
                    walk(drawn, ContentStream(drawn, page.pdf), (*path, name), _times(drawn.get("/Matrix"), matrix))

    with contextlib.suppress(Exception):
        content = page.get_contents()
        if content is not None:
            walk(page, content, (), _UPRIGHT)
    return [_Drawn(key, None, turns[k] if k < len(turns) else 0) for k, key in enumerate(written)] + named_ones, lost


def _times(args, matrix: tuple) -> tuple:
    """The matrix after `args` (six numbers of the file) is put before it; the matrix as it was when they are none."""
    try:
        a, b, c, d, e, f = (float(v) for v in args)
    except (TypeError, ValueError):
        return matrix
    p, q, r, s, t, u = matrix
    return a * p + b * r, a * q + b * s, c * p + d * r, c * q + d * s, e * p + f * r + t, e * q + f * s + u


def _quarters(matrix: tuple) -> int:
    """How many quarter turns to the left a picture is drawn with; 0 for one drawn mirrored or without a size."""
    a, b, c, d = matrix[:4]
    if not all(map(math.isfinite, (a, b, c, d))) or a * d - b * c <= 0:
        return 0
    return round(math.atan2(b, a) / (math.pi / 2)) % 4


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
    return img.data, img.image


def _check_jpeg(data: bytes) -> None:
    """Raises for a JPEG that is cut off or badly damaged. All of it is read, at an eighth of its size, which takes little
    memory. Pillow reads over smaller damage that the engine refuses, so the stored file is never handed on."""
    from PIL import Image
    if data.find(b"\xff\xd9", max(0, data.rfind(b"\xff\xda"))) < 0:      # behind the last start of a scan: a thumbnail has one too
        raise ValueError("a JPEG without its end")
    with Image.open(io.BytesIO(data), formats=("JPEG",)) as pil:
        pil.draft(None, (pil.width // 8, pil.height // 8))
        pil.load()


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


def _finer(stream, size: int) -> list[tuple[int, str]]:
    """(pixels, why) of black and white masks with far more pixels than their picture. A scan in layers draws its writing so:
    a coarse picture of the ink's colours through a fine mask. pypdf hands on the colours alone."""
    return [(_claimed(m), _why(m, None)) for m in _masks(stream)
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
