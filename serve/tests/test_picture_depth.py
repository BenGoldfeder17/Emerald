"""Grey pictures of more than 8 bits a pixel reach the encoder with the shades a screen shows."""
import io
import struct
import unittest
import warnings

from serve.engine import picture_depth
from serve.engine.vision import Vision

try:
    from PIL import Image
except ImportError:                 # Pillow is optional: such a picture is then refused
    Image = None

UNSIGNED, SIGNED, FLOAT = 1, 2, 3
CODES = {(8, UNSIGNED): "B", (16, UNSIGNED): "H", (16, SIGNED): "h", (32, UNSIGNED): "I", (32, SIGNED): "i", (32, FLOAT): "f"}


def tiff(values, bits=16, kind=UNSIGNED, white_is_zero=False, big=False, height=1, orientation=1, no_data="") -> bytes:
    """A grey TIFF without compression, its values as they are stored. `no_data`: the text of GDAL's tag, 4 letters or more."""
    end = ">" if big else "<"
    if bits == 12:
        packed = 0
        for v in values:
            packed = packed << 12 | v
        rows = packed.to_bytes(len(values) * 12 // 8, "big")
    else:
        rows = struct.pack(f"{end}{len(values)}{CODES[bits, kind]}", *values)
    tags = [(256, len(values) // height), (257, height), (258, bits), (259, 1), (262, 0 if white_is_zero else 1), (273, None),
            (274, orientation), (277, 1), (278, height), (279, len(rows)), (339, kind)] + ([(42113, None)] if no_data else [])
    start = 8 + 2 + 12 * len(tags) + 4
    out = (b"MM\0*" if big else b"II*\0") + struct.pack(f"{end}IH", 8, len(tags))
    for tag, value in tags:
        if tag == 42113:
            out += struct.pack(f"{end}HHII", tag, 2, len(no_data) + 1, start + len(rows))
        else:
            out += struct.pack(f"{end}HHII", tag, 4, 1, start if value is None else value)
    return out + struct.pack(f"{end}I", 0) + rows + no_data.encode() + b"\0"


def png(data: bytes):
    return Image.open(io.BytesIO(Vision.normalize(data)))


def before(data: bytes) -> bytes:
    """What 1.3.2 made of a TIFF."""
    im = Image.open(io.BytesIO(data))
    im.load()
    out = io.BytesIO()
    im.convert("RGB").save(out, format="PNG", compress_level=1)
    return out.getvalue()


def shades(data: bytes) -> list[int]:
    """The grey values the encoder gets."""
    im = png(data)
    assert im.mode == "RGB", im.mode
    red, green, blue = im.split()
    assert red.tobytes() == green.tobytes() == blue.tobytes()
    return list(red.tobytes())


@unittest.skipIf(Image is None, "Pillow is not installed")
class PictureDepth(unittest.TestCase):
    RAMP = list(range(256))

    def test_a_16_bit_ramp_is_its_8_bit_version(self):
        want = Vision.normalize(tiff(self.RAMP, 8))
        for name, data in (("16 bits", tiff([v * 257 for v in self.RAMP])),
                           ("Motorola byte order", tiff([v * 257 for v in self.RAMP], big=True)),
                           ("the low byte differs", tiff([v * 256 + 128 for v in self.RAMP])),
                           ("PGM", b"P5 256 1 65535\n" + struct.pack(">256H", *(v * 257 for v in self.RAMP))),
                           ("32 bits, unsigned", tiff([v * 0x1010101 for v in self.RAMP], 32)),
                           ("floating point, 0 to 1", tiff([v / 255 for v in self.RAMP], 32, FLOAT)),
                           ("floating point, 0 to 65535", tiff([v * 257.0 for v in self.RAMP], 32, FLOAT))):
            with self.subTest(name):
                self.assertEqual(Vision.normalize(data), want)

    def test_white_is_the_end_of_the_files_own_scale(self):
        for name, data, want in (
                ("a dark picture stays dark", tiff([0, 6425, 12850, 25700]), [0, 25, 50, 100]),
                ("12 bits", tiff([0, 1024, 2048, 4095], 12), [0, 64, 128, 255]),
                ("16 bits, signed", tiff([0, 8192, 16384, 32767], 16, SIGNED), [0, 64, 128, 255]),
                ("32 bits, signed", tiff([0, 2**29, 2**30, 2**31 - 1], 32, SIGNED), [0, 64, 128, 255]),
                ("a PGM of 10 bits", b"P5 3 1 1023\n" + struct.pack(">3H", 0, 512, 1023), [0, 128, 255]),
                ("floating point, dark", tiff([0, 0.1, 0.4], 32, FLOAT), [0, 26, 102])):
            with self.subTest(name):
                self.assertEqual(shades(data), want)

    def test_values_that_fill_a_small_part_of_the_scale_are_not_black(self):
        for name, data, want in (
                ("a camera's 12 bits in 16", tiff([0, 1000, 2000, 4000]), [0, 64, 128, 255]),
                ("a count in 32 bits", tiff([0, 1000, 2000, 4000], 32), [0, 64, 128, 255]),
                ("floating point", tiff([0, 1, 2, 4], 32, FLOAT), [0, 64, 128, 255]),
                ("below zero", tiff([-1000, 0, 1000], 16, SIGNED), [0, 128, 255]),
                ("floating point below zero", tiff([-1, 0, 1], 32, FLOAT), [0, 128, 255])):
            with self.subTest(name):
                self.assertEqual(shades(data), want)

    def test_white_is_zero(self):
        self.assertEqual(shades(tiff([0, 16448, 65535], white_is_zero=True)), [255, 191, 0])
        self.assertEqual(shades(tiff([0, 64, 255], white_is_zero=True)), [255, 191, 0])
        self.assertEqual(shades(tiff([0, 0.25, 1], 32, FLOAT, white_is_zero=True)), [255, 191, 0])

    def test_values_that_are_no_number(self):
        nan, inf = float("nan"), float("inf")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(shades(tiff([nan, 0, 0.2, 1, inf, -inf], 32, FLOAT)), [0, 0, 51, 255, 255, 0])
            self.assertEqual(shades(tiff([nan, 3.4e38, -3.4e38], 32, FLOAT)), [0, 255, 0])
            for flat in ([nan, nan], [inf, -inf], [0, 0], [-7, -7]):
                self.assertEqual(len(shades(tiff(flat, 32, FLOAT))), 2)

    def test_what_was_read_well_keeps_its_bytes(self):
        """The same PNG as before, or every chat with such a picture is read again."""
        colour = io.BytesIO()
        Image.merge("RGB", [Image.linear_gradient("L"), Image.radial_gradient("L"), Image.new("L", (256, 256), 9)]).save(colour, "TIFF")
        for name, data in (("8 bits", tiff(self.RAMP, 8)), ("colours", colour.getvalue()),
                           ("8 bit values in 16", tiff(self.RAMP)), ("in 32", tiff(self.RAMP, 32)),
                           ("in 16, signed", tiff(self.RAMP, 16, SIGNED)), ("a dark one", tiff([0, 3, 9])),
                           ("black and white", tiff([0, 65535, 65535, 0])),
                           ("8 bit values in floating point", tiff([v + 0.75 for v in self.RAMP], 32, FLOAT)),
                           ("and a little beyond", tiff([-3.5, 0, 100.9, 255, 261], 32, FLOAT))):
            with self.subTest(name):
                self.assertEqual(Vision.normalize(data), before(data))

    PAGE = [30 + 205 * ((x * 7 + y * 3) % 50) // 49 for y in range(50) for x in range(100)]       # shades 30 to 235
    LOWEST = -3.4028234663852886e38

    def same_shades(self, data, want):
        """assertEqual on two long lists takes minutes to say where they differ."""
        got = shades(data)
        self.assertEqual(len(got), len(want))
        self.assertEqual([(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if g != w][:5], [])

    def test_a_mark_among_8_bit_shades_changes_nothing(self):
        """Maps and measuring programs mark missing values with a number far away, and cameras have hot pixels. 1.3.2 cut
        them off and read the rest well: the same bytes now."""
        hole = [i % 100 < 30 for i in range(5000)]

        def holed(value, **stray):
            return {**{i: value for i, h in enumerate(hole) if h}, **{int(k[1:]): v for k, v in stray.items()}}
        for name, marks, bits, kind in (
                ("a hot pixel", {7: 65535}, 16, UNSIGNED), ("one of 5000", {7: 5000}, 16, UNSIGNED),
                ("several, all different", {7: 65535, 800: 5000, 3100: 40000}, 16, UNSIGNED),
                ("-32768", {7: -32768}, 16, SIGNED), ("-32768 in 32 bits", {7: -32768}, 32, SIGNED),
                ("both ends", {7: -32768, 9: 32767}, 32, SIGNED),
                ("-9999", {7: -9999}, 32, FLOAT), ("the lowest number", {7: self.LOWEST}, 32, FLOAT),
                ("a hole in the map", holed(-9999), 32, FLOAT), ("a hole of 65535", holed(65535), 16, UNSIGNED),
                ("a hole of 65535 and one of 5000", holed(65535, _50=5000), 16, UNSIGNED),
                ("a hole of -9999 and one of -50", holed(-9999, _50=-50), 32, FLOAT),
                ("a hole of the lowest number, 400 and 5000", holed(self.LOWEST, _50=400, _777=5000), 32, FLOAT),
                ("a hole of -32768, 300 and 900", holed(-32768, _50=300, _777=900), 32, SIGNED),
                ("a hole of 9999 and one of 65535", holed(9999, _50=65535), 16, UNSIGNED),
                ("a hole of 32767, 40000 and 65535", holed(32767, _50=40000, _777=65535), 32, SIGNED),
                ("a hole of -9999 and one of -32768", holed(-9999, _50=-32768), 32, SIGNED),
                ("a hole of -9999 and the lowest number", holed(-9999, _50=self.LOWEST), 32, FLOAT),
                ("a hole of -9999, strays at both ends", holed(-9999, _50=-32768, _777=5000), 32, FLOAT)):
            with self.subTest(name):
                data = tiff([marks.get(i, v) for i, v in enumerate(self.PAGE)], bits, kind, height=50)
                self.assertTrue(Vision.normalize(data) == before(data))

    def test_a_mark_does_not_choose_the_scale(self):
        """The rest looks as it does without the mark, which is white or black."""
        unit, camera, heights = [v / 255 for v in self.PAGE], [v * 16 for v in self.PAGE], [200 + 3 * v for v in self.PAGE]
        line_art = [(0.1, 0.9)[v > 100] for v in self.PAGE]
        hole = [i for i in range(5000) if i % 100 < 30]
        for name, page, places, mark, bits, kind in (
                ("0 to 1, a hot pixel", unit, [7], 100, 32, FLOAT), ("0 to 1, one of 5000", unit, [7], 5000, 32, FLOAT),
                ("0 to 1, -9999", unit, [7], -9999, 32, FLOAT), ("0 to 1, -1", unit, [7], -1, 32, FLOAT),
                ("0 to 1, a hole", unit, hole, self.LOWEST, 32, FLOAT), ("two shades", line_art, [7], 100, 32, FLOAT),
                ("12 bits in 16, a hot pixel", camera, [7], 65535, 16, UNSIGNED),
                ("12 bits in 16, a hole", camera, hole, 65535, 16, UNSIGNED),
                ("16 bits, signed", [v * 128 for v in self.PAGE], [7], -32768, 16, SIGNED),
                ("heights with a hole", heights, hole, -9999, 32, FLOAT)):
            with self.subTest(name):
                want = shades(tiff(page, bits, kind, height=50))
                self.assertGreater(max(want) - min(want), 150)
                marked = list(page)
                for i in places:
                    marked[i], want[i] = mark, 255 if mark > 0 else 0
                self.same_shades(tiff(marked, bits, kind, height=50), want)

    def test_a_mark_the_file_names(self):
        """GDAL's tag says which value is none, also where few others are in the picture and it lies near them."""
        for name, values, bits, kind, tag, want in (
                ("floating point", [0, 0.2, 1, -1], 32, FLOAT, "-1.0", [0, 51, 255, 0]),
                ("the lowest number, rounded", [0, 0.2, 1, self.LOWEST], 32, FLOAT, "-3.40282346638529e+38", [0, 51, 255, 0]),
                ("16 bits", [0, 1000, 4000, 65535], 16, UNSIGNED, "65535", [0, 64, 255, 255]),
                ("no number", [0, 0.2, 1, 1], 32, FLOAT, "none", [0, 51, 255, 255])):
            with self.subTest(name):
                self.assertEqual(shades(tiff(values, bits, kind, no_data=tag)), want)

    def test_a_drawing_keeps_its_brightest_shade(self):
        """A value far from the others that much of the picture has is paper or ink, no mark, where the others are few."""
        for values, bits, kind, want in (([0, 300, 5000, 5000], 32, FLOAT, [0, 15, 255, 255]),
                                         ([0, 1, 1, 300], 32, FLOAT, [0, 1, 1, 255]),
                                         ([0, 300, 300, 4000], 16, UNSIGNED, [0, 19, 19, 255])):
            with self.subTest(values):
                self.same_shades(tiff(values * 1250, bits, kind, height=50), want * 1250)

    def test_a_nearly_empty_page_keeps_its_gray_writing(self):
        """White paper of 16 bits with few pixels of ink, few of them black: the other shades are the picture, no marks."""
        page = [65535] * 20000
        page[5000:5010] = [0, 0, 0, 0, 12850, 12850, 25700, 25700, 38550, 51400]
        want = [255] * 20000
        want[5000:5010] = [0, 0, 0, 0, 50, 50, 100, 100, 150, 200]
        self.same_shades(tiff(page, height=100), want)

    def test_a_turned_picture_is_turned_and_scaled(self):
        im = png(tiff([0, 25700, 51400, 65535, 0, 0], height=2, orientation=6))
        self.assertEqual(im.size, (2, 3))
        self.assertEqual([p[0] for p in (im.getpixel((x, y)) for y in range(3) for x in range(2))], [255, 0, 0, 100, 0, 200])

    def test_a_picture_of_several_blocks(self):
        values = [(x * 257 + y * 3) % 65536 for y in range(40) for x in range(50)]
        whole = shades(tiff(values, height=40))
        blocks, picture_depth.BLOCK = picture_depth.BLOCK, 170
        try:
            self.assertEqual(shades(tiff(values, height=40)), whole)
        finally:
            picture_depth.BLOCK = blocks
        self.assertEqual(whole, [int(v * 255 / 65535 + 0.5) for v in values])


if __name__ == "__main__":
    unittest.main()
