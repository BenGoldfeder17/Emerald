"""Pictures of one channel with more than 8 bits a pixel, brought to the 8 bits the encoder reads.

Pillow opens them as I;16 (16 bits), I (32 bit integers, signed 16 bits, a PGM of 16 bits) or F (floating point), and its own way
to 8 bits cuts every value off at 255: a 16 bit picture turns white."""
from __future__ import annotations

import math

BLOCK = 1 << 20                     # pixels computed at a time
NEAR = 16                           # shades of 8 bits
FEW = 1000                          # one pixel in so many: a hot or a dead one, not the picture
MANY = 16                           # so many different values: a photograph or a map, not a drawing
PHOTOMETRIC, BITS, KIND = 262, 258, 339                 # TIFF tags: which end is white, bits a value, how it is stored
NO_DATA = 42113                     # GDAL's tag, a text: the value of the pixels that have none
UNSIGNED, SIGNED = 1, 2


def _first(tags, tag: int, default: int) -> int:
    value = tags.get(tag, default)
    return (value[0] if value else default) if isinstance(value, tuple) else value


def eight_bit(im, tags):
    """The Pillow picture with the shades a screen shows; one that is not deep comes back as it is. `tags` are the TIFF tags the
    file was opened with, empty for another format.

    Black is 0 and white the end of the file's own scale: 65535, 4095 for 12 bits, 1 for floating point. Two kinds of file differ:
    - Values between 0 and 255, or hardly beyond, are 8 bit shades already (_shades): the picture is left as it is.
    - Values that begin below zero, end above 1 in floating point, or fill less than a sixteenth of the scale (a camera's 12 bits
      in 16) say nothing of their scale, and most would be black on it: the brightest is white, and the lowest black if negative.
    Neither is decided by a mark (_marks), a value far from all others: -9999 where a map has no data, 65535 for a hot pixel. A
    mark is black or white itself."""
    if not im.mode.startswith("I") and im.mode != "F":
        return im
    import numpy as np
    from PIL import Image
    values = np.asarray(im)
    bits, kind = _first(tags, BITS, 16), _first(tags, KIND, UNSIGNED)
    if im.mode == "I" and bits == 32 and kind == UNSIGNED:
        values = values.view(np.uint32)                 # Pillow holds them as signed
    rows = max(1, BLOCK // max(1, im.width))
    blocks = [values[y:y + rows] for y in range(0, im.height, rows)]
    low, high = _range(np, blocks)
    inverted = _first(tags, PHOTOMETRIC, 1) == 0      # Pillow turns only 8 bits and fewer around
    whole = im.mode != "F"
    if whole and not inverted and low > -NEAR and high < 256 + NEAR:
        return im
    named = _number(tags.get(NO_DATA))
    rest, low_is, high_is = _marks(np, blocks, low, high, named)
    shades = _shades(np, blocks)
    unit = not whole and high_is and rest[1] <= 1           # 0 to 1, but for a mark that lies below 256
    if shades and not unit and (shades[1] >= NEAR or whole and low > -NEAR):
        if not inverted:
            return im
        low, high = shades
    else:
        low, high = rest[0] if low_is else low, rest[1] if high_is else high
    black, white = min(low, 0), (1 << (bits - (kind == SIGNED))) - 1 if whole else 1
    if low < 0 or (not whole and high > 1):
        white = high
    elif whole and high * NEAR <= white:
        white = max(high, 255)
    scale = 255 / ((white - black) or 1)
    out = np.empty(values.shape, np.uint8)
    for k, block in enumerate(blocks):
        shades = np.nan_to_num((block.astype(np.float64) - black) * scale, nan=0.0, posinf=255.0, neginf=0.0)
        shades = np.clip(shades, 0, 255) + 0.5
        out[k * rows:(k + 1) * rows] = 255 - shades.astype(np.uint8) if inverted else shades.astype(np.uint8)
    return Image.fromarray(out)


def _number(text) -> float | None:
    try:
        return float(str(text).strip("\0 "))
    except ValueError:
        return None


def _marks(np, blocks, low: float, high: float, named: float | None) -> tuple[tuple[float, float], bool, bool]:
    """The range of the values between the lowest and the highest, and whether each of these two is a mark: the one the file
    names (`named`), or one further from the rest than the rest is wide. Where much of the picture has it, only beside many
    different values: in a drawing of a few shades it is the paper or the ink. A lowest of 0 or more moves no scale."""
    def inner():
        return (b[(b > low) & (b < high)] for b in blocks)

    ends = [(b.min().item(), b.max().item()) for b in inner() if b.size]
    if not ends:
        return (low, high), False, False
    rest = min(e[0] for e in ends), max(e[1] for e in ends)

    def mark(value: float, gap: float, width: float) -> bool:
        if named is not None and math.isclose(value, named, rel_tol=1e-6):
            return True
        if gap <= width:
            return False
        if sum(np.count_nonzero(b == value) for b in blocks) * FEW <= sum(b.size for b in blocks):
            return True
        return not -NEAR < value < 256 + NEAR and any(np.unique(b).size >= MANY for b in inner())

    low_is = low < 0 and mark(low, rest[0] - low, rest[1] - rest[0])
    return rest, low_is, mark(high, high - rest[1], rest[1] - (rest[0] if low_is else low))


def _shades(np, blocks) -> tuple[float, float] | None:
    """The range of the values from 0 to 255 (or NEAR) when they are the picture: beyond either end lies one common value at most
    (a hole in a map may be large) and beside it no more than there are hot pixels, also when those lie further out. Pillow's
    conversion cuts all of them off, and the rest is right. None when they are not."""
    ends, shown, least, beyond = [], 0, 0, ({}, {})
    pixels = sum(b.size for b in blocks)
    for block in blocks:
        out = (block <= -NEAR) | (block >= 256 + NEAR)
        finite = np.isfinite(block)
        inside = block[~out & finite]
        if inside.size:
            ends.append((inside.min().item(), inside.max().item()))
        shown += inside.size
        values, counts = np.unique(block[out & finite], return_counts=True)
        sides = [(side, at) for side, at in zip(beyond, (values < 0, values > 0)) if at.any()]
        least += sum(int(counts[at].sum() - counts[at].max()) for _, at in sides)
        if least * FEW > pixels:                        # whatever the common value is: more strays than the whole picture allows
            return None
        for side, at in sides:
            for value, n in zip(values[at].tolist(), counts[at].tolist()):
                side[value] = side.get(value, 0) + n
    strays = sum(sum(side.values()) - max(side.values(), default=0) for side in beyond)
    if not ends or strays * FEW > shown:
        return None
    return min(e[0] for e in ends), max(e[1] for e in ends)


def _range(np, blocks) -> tuple[float, float]:
    """The lowest and the highest value that is a number; 0 and 0 when there is none."""
    ends = []
    for block in blocks:
        low, high = block.min(), block.max()
        if not (np.isfinite(low) and np.isfinite(high)):
            block = block[np.isfinite(block)]
            if not block.size:
                continue
            low, high = block.min(), block.max()
        ends.append((low.item(), high.item()))
    return (min(e[0] for e in ends), max(e[1] for e in ends)) if ends else (0.0, 0.0)
