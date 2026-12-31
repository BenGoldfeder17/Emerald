"""What an Office file shows without storing it as text, for serve/api/documents.py: the dates and times of Excel cells,
the line breaks of a PowerPoint paragraph, and Word's symbols and formulas. And the other names the parts of a "Strict
Open XML" file give the same elements."""
from __future__ import annotations

import contextlib
import datetime
import re
import unicodedata
from typing import NamedTuple
from xml.parsers import expat

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


class _XmlStop(Exception):
    pass


def has_doctype(part: bytes) -> bool:
    """Whether an XML part has a document type declaration: a few bytes can stand for a book there, and the limits count what
    is unpacked. The parser itself looks, so it is found in any encoding and behind any comment, and not in a text that shows
    the words. It stops on the declaration or the first element, so what a declaration stands for is never expanded."""
    found, at, size = False, 0, 1 << 12
    parser = expat.ParserCreate()

    def on_doctype(*_):
        nonlocal found
        found = True
        raise _XmlStop

    def on_element(*_):
        raise _XmlStop

    parser.StartDoctypeDeclHandler = on_doctype
    parser.StartElementHandler = on_element
    with contextlib.suppress(_XmlStop, expat.ExpatError):         # the reading itself says what is wrong
        while at < len(part):
            parser.Parse(part[at:at + size], at + size >= len(part))
            at, size = at + size, 1 << 20
    return found


# ------------------------------------------------------------------------------------------------ Strict Open XML
_STRICT = "{http://purl.oclc.org/ooxml/"
_USUAL = {f"{_STRICT}{kind}}}": "{http://schemas.openxmlformats.org/" + usual + "}" for kind, usual in (
    ("wordprocessingml/main", "wordprocessingml/2006/main"), ("spreadsheetml/main", "spreadsheetml/2006/main"),
    ("drawingml/main", "drawingml/2006/main"), ("presentationml/main", "presentationml/2006/main"),
    ("officeDocument/relationships", "officeDocument/2006/relationships"), ("officeDocument/math", "officeDocument/2006/math"))}


def usual_names(root):
    """`root`, the elements and attributes of a part saved as "Strict Open XML" under the names every other file uses.
    A part's first element says which it is; any other part is left as it is."""
    if not root.tag.startswith(_STRICT):
        return root

    def usual(name: str) -> str:
        if not name.startswith(_STRICT):
            return name
        space, brace, local = name.partition("}")
        return _USUAL.get(space + brace, space + brace) + local

    for node in root.iter():
        node.tag = usual(node.tag)
        if any(key.startswith(_STRICT) for key in node.attrib):
            node.attrib = {usual(key): value for key, value in node.attrib.items()}
    return root


# ------------------------------------------------------------------------------------------------ Excel dates
class CellStyle(NamedTuple):
    """What a number format shows a cell's number as: a date, a time of day, a duration, parts of a second."""
    date: bool = False
    time: bool = False
    elapsed: bool = False
    fraction: bool = False


_DATE, _TIME = CellStyle(date=True), CellStyle(time=True)
_EITHER = CellStyle(date=True, time=True)
# The formats a file names by number only. 27-36 and 50-58 are dates or times by the language of the Excel that wrote
# the file, so the value decides between the two.
_BUILT_IN = {**dict.fromkeys(range(14, 18), _DATE), **dict.fromkeys(range(18, 22), _TIME), 22: _EITHER,
             **dict.fromkeys((*range(27, 37), *range(50, 59)), _EITHER),
             45: _TIME, 46: CellStyle(elapsed=True), 47: CellStyle(time=True, fraction=True)}
_LAST_DAY = 2958466                 # one past the serial number of 9999-12-31
_FIRST_STAMP = 10_000               # 1927: below it, a value shown as a time only is a time past midnight or a sum, no day


def _code_style(code: str) -> CellStyle | None:
    """The style a format code of the file's own gives; None when it shows a number. Only the first section counts, the
    one of positive numbers, and no quoted or escaped text, padding character or bracketed colour or locale."""
    letters, elapsed, k = [], False, 0
    while k < len(code):
        c = code[k]
        if c == ";":
            break
        if c in '"[':
            end = code.find('"' if c == '"' else "]", k + 1)
            end = len(code) if end < 0 else end
            if c == "[" and re.fullmatch("h+|m+|s+", code[k + 1:end].lower()):
                elapsed = True
                letters.append(code[k + 1].lower())
            k = end + 1
        elif c in "\\_*!":
            k += 2
        else:
            letters.append(c.lower())
            k += 1
    text, parts = re.subn(r"s[.,]0+", "s", "".join(letters))
    if re.search("[0#?]|general", text):            # places for digits: letters beside them are a unit (0.0 days)
        return None
    fraction = parts > 0
    if elapsed:
        return CellStyle(elapsed=True, fraction=fraction)
    time = "h" in text or "s" in text
    date = "y" in text or "d" in text or ("m" in text and not time)     # "m" alone is a month
    return CellStyle(date, time, False, fraction and time) if date or time else None


def cell_styles(root) -> list[CellStyle | None]:
    """For each cell style of styles.xml (the `s` of a cell), what it shows a number as."""
    codes = {f.get("numFmtId"): f.get("formatCode") or "" for f in root.iter(f"{_S}numFmt")}
    own = {number: _code_style(code) for number, code in codes.items()}     # once each, however many styles name it
    out = []
    for xf in root.findall(f"{_S}cellXfs/{_S}xf"):
        number = xf.get("numFmtId") or "0"
        out.append(own[number] if number in own else _BUILT_IN.get(_index(number)))
    return out


def _index(number: str) -> int:
    """A format's or a style's number; -1 for what is none."""
    return int(number) if number.isdecimal() and len(number) < 10 else -1


def uses_1904(workbook) -> bool:
    pr = workbook.find(f"{_S}workbookPr")
    return pr is not None and pr.get("date1904") in ("1", "true", "on")


def cell_value(raw: str, cell, styles: list, date1904: bool) -> str:
    """The number `raw` of `cell` as its style shows it: 2025-12-25, 13:30, 2025-12-25 13:30, or hours:minutes of a
    duration. `raw` itself for any other style and for a number the calendar has no day for."""
    number = _index(cell.get("s") or "0")
    style = styles[number] if 0 <= number < len(styles) else None
    if style is None:
        return raw
    try:
        value = float(raw)
    except ValueError:
        return raw
    if not 0 <= value < _LAST_DAY:
        return raw
    ticks = round(value * 86_400_000)               # to the millisecond: what a float leaves below it is noise
    if not style.fraction:
        second = (ticks + 500) // 1000 * 1000       # 0.770833, which is 18:29:59.97, was written for 18:30
        ticks = second - 1000 if second > ticks and second % 86_400_000 == 0 else second    # 23:59:59.997 is no next day
    days, rest = divmod(ticks, 86_400_000)
    if style.elapsed:
        return _clock(ticks, "")
    if rest and days < (1 if style.date else _FIRST_STAMP) or not days and not style.date:
        return _clock(rest, "02")
    if not style.date and not rest:                 # a whole number in a time's format names no day
        return raw
    if not date1904 and days in (0, 60):            # 1900's day 0, and the 29 February it did not have
        return raw
    first = datetime.date(1904, 1, 1) if date1904 else datetime.date(1899, 12, 31 if days < 60 else 30)
    try:
        day = (first + datetime.timedelta(days)).isoformat()
    except OverflowError:
        return raw
    return f"{day} {_clock(rest, '02')}" if rest else day


# A t="d" cell, which "Strict Open XML" writes for every number in a date's or a time's style: a day, a time of day or both,
# or a duration as PT37H30M0.000S. (What Excel 365 wrote on 26 December 2026.)
_ISO = re.compile(r"(?:(\d{4}-\d\d-\d\d)(?:$|T(?=\d)))?(?:(\d\d):(\d\d)(?::(\d\d(?:\.\d+)?))?Z?)?")
_DURATION = re.compile(r"PT(?=\d)(?:(\d{1,9})H)?(?:(\d{1,9})M)?(?:(\d{1,9}(?:\.\d+)?)S)?")


def iso_value(text: str, cell, styles: list, date1904: bool) -> str:
    """The written date `text` of `cell` as the cell of an ordinary file reads, which holds the number instead: the days
    since 30 December 1899, or since 1904. `text` itself when it is no date or the cell has no date's or time's style, and
    for a day in a time's format, where the number would no longer say which day it is."""
    duration, moment = _DURATION.fullmatch(text), _ISO.fullmatch(text)
    if duration:
        day, hours, minutes, seconds = None, *duration.groups()
    elif moment and text:
        day, hours, minutes, seconds = moment.groups()
        if hours is not None and not (int(hours) < 24 and int(minutes) < 60 and float(seconds or 0) < 60):
            return text
    else:
        return text
    number = (int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds or 0)) / 86400
    if duration and date1904:
        number -= 1462                              # Excel counts a written duration from 1899 in a 1904 workbook too
    if day:
        try:
            number += (datetime.date.fromisoformat(day) - datetime.date(*(1904, 1, 1) if date1904 else (1899, 12, 30))).days
        except ValueError:
            return text
    stored = repr(number)
    shown = cell_value(stored, cell, styles, date1904)
    if shown == stored and (day and number >= _FIRST_STAMP or not _whole_time(number, cell, styles, date1904)):
        return text
    return shown.removesuffix(".0")


def _whole_time(number: float, cell, styles: list, date1904: bool = False) -> bool:
    """Whether an ordinary file shows `number` itself too: a whole number in a time's format names no day."""
    k = _index(cell.get("s") or "0")
    if not (0 <= number < _LAST_DAY and number == int(number) and 0 <= k < len(styles)):
        return False
    style = styles[k]
    if style is None or style.elapsed:
        return False
    return not style.date or (not date1904 and number in (0, 60))


def _clock(ticks: int, hour_format: str) -> str:
    seconds, part = divmod(ticks, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    out = f"{hours:{hour_format}}:{minutes:02}"
    if seconds or part:
        out += f":{seconds:02}" + (f".{part:03}" if part else "")
    return out


# ------------------------------------------------------------------------------------------------ PowerPoint
def paragraph_line(words: list) -> str:
    """A paragraph's texts as one string; None in the list is a line break, which adds no line at either end."""
    while words and words[-1] is None:
        words.pop()
    start = 0
    while start < len(words) and words[start] is None:
        start += 1
    return "".join("\n" if w is None else w for w in words[start:])


# ------------------------------------------------------------------------------------------------ Word
_PICTURE_FONTS = ("symbol", "wingdings", "webdings", "marlett", "mt extra", "zapf")   # their codes are not characters
_MAX_MATH_DEPTH = 64
_MAX_TERM = 200                     # a longer part of a formula gets its brackets without a look at what it is


def symbol(node) -> str:
    """The character of a w:sym; "" when its code means something only in its font."""
    if (node.get(f"{_W}font") or "").lower().startswith(_PICTURE_FONTS):
        return ""
    try:
        code = int(node.get(f"{_W}char") or "", 16)
        character = chr(code)
    except (ValueError, OverflowError):
        return ""
    return character if unicodedata.category(character) not in ("Cc", "Cs", "Co", "Cn") else ""


def formula(node, unread: tuple) -> str:
    """A formula (m:oMath, or the m:oMathPara around several) on one line each, as it would be typed: a/b, x^2, x_1,
    with the brackets Word draws and brackets around any part that would otherwise run into its neighbours. `unread`
    names the elements whose content is not part of the text. An aid to reading, not a full rendering."""
    if node.tag == f"{_M}oMathPara":
        return "\n".join(filter(None, (_math(child, unread, 0).strip() for child in node)))     # words may stand between them
    return _math(node, unread, 0)


def _math(node, unread: tuple, depth: int) -> str:
    tag = node.tag
    if tag in (f"{_M}t", f"{_W}t"):
        return node.text or ""
    if tag == f"{_W}sym":
        return symbol(node)
    if tag in (f"{_W}tab", f"{_W}br", f"{_W}cr", f"{_W}noBreakHyphen"):
        return {"tab": "\t", "noBreakHyphen": "-"}.get(tag[len(_W):], "\n")
    if tag in unread or tag.endswith("Pr"):
        return ""
    if depth >= _MAX_MATH_DEPTH:            # no formula is this deep: its letters only, without recursion
        return "".join(t.text or "" for t in node.iter(f"{_M}t"))

    def of(child) -> str:
        return _math(child, unread, depth + 1)

    def part(name: str) -> str:
        child = node.find(f"{_M}{name}")
        return "" if child is None else of(child).strip()

    def setting(name: str, default: str) -> str:
        found = node.find(f"{tag}Pr/{_M}{name}")
        return default if found is None else found.get(f"{_M}val", "")

    def every(name: str) -> list[str]:
        return [of(child).strip() for child in node.findall(f"{_M}{name}")]

    kind = tag[len(_M):] if tag.startswith(_M) else ""
    if kind == "f":
        bar = "¦" if setting("type", "bar") == "noBar" else "/"        # without its bar: a binomial coefficient
        return _bracketed(part("num"), signed=True) + bar + _bracketed(part("den"), signed=True)
    if kind in ("sSup", "sSub", "sSubSup", "nary", "sPre"):
        sub, sup = part("sub"), part("sup")
        scripts = ("_" + _bracketed(sub, signed=True) if sub else "") + ("^" + _bracketed(sup, signed=True) if sup else "")
        if kind == "nary":
            head, body = setting("chr", "∫") + scripts, part("e")
        elif kind == "sPre":
            head, body = scripts, part("e")
        else:
            return _bracketed(part("e")) + scripts
        return f"{head} {body}" if body else head
    if kind == "d":
        return setting("begChr", "(") + setting("sepChr", "|").join(every("e")) + setting("endChr", ")")
    if kind == "rad":
        degree = part("deg")
        return "√" + (f"[{degree}]" if degree else "") + f"({part('e')})"
    if kind == "func":
        name, argument = part("fName"), part("e")
        if argument.startswith("("):
            return name + argument
        return f"{name} {argument}" if _simple(argument) else f"{name}({argument})"
    if kind in ("limLow", "limUpp"):
        return part("e") + ("_" if kind == "limLow" else "^") + _bracketed(part("lim"))
    if kind == "acc":
        return _bracketed(part("e")) + setting("chr", "\u0302")
    if kind == "bar":
        return _bracketed(part("e")) + ("\u0305" if setting("pos", "bot") == "top" else "\u0332")
    if kind == "m":
        return "; ".join(of(row) for row in node.findall(f"{_M}mr"))
    if kind == "mr":
        return ", ".join(every("e"))
    if kind == "eqArr":
        return "; ".join(every("e"))
    children = [(child.tag == f"{_M}f", of(child)) for child in node]
    children = [(fraction, text) for fraction, text in children if text]
    out = []
    for k, (fraction, text) in enumerate(children):
        # a/b against a letter, a digit or a bracket would take it into the denominator or the numerator
        before = out[-1][-1:] if out else ""
        after = children[k + 1][1][:1] if k + 1 < len(children) else ""
        if fraction and (before.isalnum() or before in (")", "]") or after.isalnum() or after in ("(", "[", "√")):
            text = f"({text})"
        out.append(text)
    return "".join(out)


def _simple(text: str, signed: bool = False) -> bool:
    """Whether `text` reads as one term: a number, a word, one character (with its marks)."""
    if len(text) > _MAX_TERM:
        return False
    bare = "".join(c for c in text if not unicodedata.combining(c))
    if signed and bare[:1] in ("-", "−"):
        bare = bare[1:]
    return len(bare) <= 1 or re.fullmatch(r"\d+(?:[.,]\d+)*|[^\W\d_]+", bare) is not None


def _bracketed(text: str, signed: bool = False) -> str:
    if _simple(text, signed):
        return text
    close = {"(": ")", "[": "]", "{": "}"}.get(text[0])
    if close and text[-1] == close and len(text) <= _MAX_TERM:
        depth = 0
        for k, c in enumerate(text):
            depth += (c == text[0]) - (c == close)
            if not depth:
                if k == len(text) - 1:
                    return text
                break
    return f"({text})"
