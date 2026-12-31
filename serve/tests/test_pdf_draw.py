"""PDF pages that pypdf cannot hand over whole are drawn by PDFium, in a process of its own that can only cost the page."""
from __future__ import annotations

import base64
import contextlib
import http.client
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

import psutil

from serve.api import documents, pdf_draw, pdf_scans
from serve.engine.errors import ClientGone
from serve.engine.image_source import ImageSources
from serve.tests.test_documents import anthropic_doc, pdf_object
from serve.tests.test_pdf_scans import FULL, Pdf, as_jpeg, kept, opened, picture, raw

A4 = (1545, 2000)                       # a page of 612 x 792 as it is drawn
LINES = "8 w 72 72 400 600 re S 100 100 m 300 500 l S"


def group4(img) -> bytes:
    """A picture in black and white in the coding of a group 4 fax."""
    from PIL import Image, ImageOps
    out = io.BytesIO()
    ImageOps.invert(img.convert("L")).convert("1", dither=0).save(out, format="TIFF", compression="group4", tiffinfo={278: img.height})
    tags = Image.open(io.BytesIO(out.getvalue())).tag_v2
    return out.getvalue()[tags[273][0]:tags[273][0] + tags[279][0]]


def jbig2(img) -> bytes:
    """A picture in black and white in the JBIG2 format: one region, in the coding of a group 4 fax."""
    fax = group4(img)
    page = struct.pack(">IIIIBH", *img.size, 0, 0, 0, 0)
    region = struct.pack(">IIIIBB", *img.size, 0, 0, 0, 1) + fax
    return b"".join(struct.pack(">IBBBI", k, kind, 0, 1, len(data)) + data for k, (kind, data) in enumerate(((48, page), (38, region))))


class Drawing(unittest.TestCase):
    def setUp(self):
        if pdf_draw.library() is None:
            self.skipTest("pypdfium2 is not installed")
        documents._cache.clear()
        self.log = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.started = []
        real = pdf_draw.lifeline.popen

        def popen(*args, **options):
            self.started.append(real(*args, **options))
            return self.started[-1]
        self.enterContext(mock.patch.object(pdf_draw.lifeline, "popen", popen))
        self.addCleanup(self.assertEnded)

    def assertEnded(self):
        self.assertEqual([p.poll() is None for p in self.started if p.pid], [False] * len(self.started))

    def assertMarked(self, url: str, size: tuple = A4, at: tuple = (0, 0), dark: bool = False):
        """The page is `size` and has its mark `at` eighths from the top left corner, and nowhere else."""
        img = opened(url).convert("RGB")
        self.assertEqual(img.size, size)
        for x in range(8):
            for y in range(8):
                value = img.getpixel((x * size[0] // 8 + size[0] // 16, y * size[1] // 8 + size[1] // 16))
                self.assertEqual(value[1] < 128, (x, y) == at, (x, y, value))

    def without(self, pdf: Pdf):
        """What the same file gives without the package."""
        documents._cache.clear()
        with mock.patch.object(pdf_draw, "library", lambda: None):
            read = pdf.read()
        documents._cache.clear()
        return read

    def mask(self, pdf: Pdf, data: bytes, w: int, h: int, kind: str = "/FlateDecode"):
        return pdf.stream(data, {"/Type": "/XObject", "/Subtype": "/Image", "/ImageMask": True, "/Width": w, "/Height": h,
                                 "/BitsPerComponent": 1, "/Filter": kind})


class Drawn(Drawing):
    def test_a_jbig2_scan(self):
        pdf, scan = Pdf(), jbig2(picture(1700, 2200))
        pdf.page({"I": pdf.image(scan, 1700, 2200, "/JBIG2Decode", "/DeviceGray", 1)})
        pdf.page({"I": pdf.image(jbig2(picture(1700, 2200, (7, 7))), 1700, 2200, "/JBIG2Decode", "/DeviceGray", 1)}, text="Stamp 17")
        pdf.page({"I": pdf.image(scan, 1700, 2200, "/JBIG2Decode", "/DeviceGray", 1)}, **{"/Rotate": 90})
        text, pictures = pdf.read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n[page 2, with its image]\nStamp 17\n[page 3: scanned, as an image]\n")
        self.assertMarked(pictures[0])
        self.assertLess(opened(pictures[1]).getpixel((A4[0] * 15 // 16, A4[1] * 15 // 16)), 9)
        self.assertMarked(pictures[2], (2000, 1545), (7, 0))
        self.assertEqual(len(self.started), 1)              # one process for the file
        self.assertNotIn("warning", self.log.getvalue())
        self.assertIn("3 as images (3 drawn)", self.log.getvalue())

    def test_a_scan_in_strips(self):
        for count in (5, 44):                               # 44: each is too small to be the picture of a page with text
            with self.subTest(count=count):
                pdf, scan = Pdf(), picture(1760, 2200, (2, 3))
                high = 2200 // count
                strips = {f"I{k}": pdf.jpeg(scan.crop((0, k * high, 1760, (k + 1) * high))) for k in range(count)}
                content = "".join(f"q 612 0 0 {792 / count} 0 {792 - 792 / count * (k + 1)} cm /I{k} Do Q " for k in range(count))
                text, pictures = pdf.page(strips, content).page(strips, content, text="17").read()
                self.assertEqual(text, "[page 1: scanned, as an image]\n[page 2, with its image]\n17\n")
                self.assertMarked(pictures[0], at=(2, 3))
                self.assertEqual(len(pictures), 2)

    def test_a_scan_in_strips_of_unequal_height(self):
        """The last strip of a scan is what is left over, however little that is; and it may lie at the side."""
        for cuts in ((1800, 400), (2048, 152), (512, 512, 512, 512, 152), (100, 2000, 100)):
            for text in ("", "17"):
                for side in (False, True):
                    with self.subTest(cuts=cuts, text=text, side=side):
                        pdf, scan, strips, content, at = Pdf(), picture(1700, 2200, (3, 7)), {}, "", 0
                        for k, high in enumerate(cuts):
                            low = (2200 - at - high) / 2200
                            part, place = (0, at, 1700, at + high), f"612 0 0 {high / 2200 * 792} 0 {low * 792}"
                            if side:
                                part, place = (int(at * 1700 / 2200), 0, int((at + high) * 1700 / 2200), 2200), \
                                    f"{high / 2200 * 612} 0 0 792 {at / 2200 * 612} 0"
                            strips[f"I{k}"] = pdf.jpeg(scan.crop(part))
                            content += f"q {place} cm /I{k} Do Q "
                            at += high
                        read, pictures = pdf.page(strips, content, text=text).read()
                        self.assertEqual(read, "[page 1, with its image]\n17\n" if text else "[page 1: scanned, as an image]\n")
                        self.assertMarked(pictures[0], at=(3, 7))

    def test_white_strips_that_are_stored_once(self):
        """Each time it is drawn counts: 19 of 22 strips of this scan are one white picture."""
        from PIL import Image
        pdf, scan = Pdf(), picture(1760, 2200, (2, 1))
        strips, content = {"W": pdf.jpeg(Image.new("RGB", (1760, 100), "white"))}, ""
        for k in range(22):
            name = "W" if k not in (2, 3, 4, 5) else f"I{k}"
            if name != "W":
                strips[name] = pdf.jpeg(scan.crop((0, k * 100, 1760, k * 100 + 100)))
            content += f"q 612 0 0 36 0 {792 - 36 * (k + 1)} cm /{name} Do Q "
        text, pictures = pdf.page(strips, content).page(strips, content, text="17").read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n[page 2, with its image]\n17\n")
        self.assertMarked(pictures[0], at=(2, 1))
        self.assertTrue(pictures[1])

    def test_a_scan_in_layers(self):
        """The writing over the paper: as a picture of its own, and as the mask of a coarse picture of the ink's colours."""
        from PIL import Image, ImageOps
        paper, writing = Image.new("RGB", (850, 1100), (250, 240, 200)), jbig2(ImageOps.invert(picture(2550, 3300, (4, 4)).convert("L")))
        ink = Image.new("RGB", (400, 520), (0, 0, 150))
        for key in ("/SMask", "/Mask"):
            with self.subTest(key=key):
                pdf = Pdf()
                mask = pdf.image(writing, 2550, 3300, "/JBIG2Decode", "/DeviceGray", 1) if key == "/SMask" else \
                    self.mask(pdf, jbig2(picture(2550, 3300, (4, 4))), 2550, 3300, "/JBIG2Decode")
                text, pictures = pdf.page({"Paper": pdf.jpeg(paper), "Ink": pdf.flate(ink, **{key: mask})}).read()
                self.assertEqual(text, "[page 1: scanned, as an image]\n")
                self.assertMarked(pictures[0], at=(4, 4))
                self.assertGreater(opened(pictures[0]).getpixel((A4[0] * 9 // 16, A4[1] * 9 // 16))[2], 120)

    def test_a_page_without_a_picture(self):
        pdf = Pdf()
        form = pdf.stream(LINES.encode(), {"/Type": "/XObject", "/Subtype": "/Form", "/BBox": [0, 0, 612, 792]})
        look = pdf.stream(b"0 0 1 rg 0 0 200 100 re f", {"/Type": "/XObject", "/Subtype": "/Form", "/BBox": [0, 0, 200, 100]})
        stamp = pdf.writer._add_object(pdf_object({"/Type": "/Annot", "/Subtype": "/Stamp", "/Rect": [100, 100, 300, 200], "/F": 4}))
        stamp.get_object().update(pdf_object({"/AP": {"/N": look}}))
        text, pictures = pdf.page(None, LINES).page({"F": form}, "/F Do").page(None, "", **{"/Annots": [stamp]}).read()
        self.assertEqual(text, "".join(f"[page {k}: no text, as an image]\n" for k in (1, 2, 3)))
        for url in pictures[:2]:
            self.assertEqual((opened(url).size, opened(url).mode, opened(url).getextrema()), (A4, "L", (0, 255)))
        self.assertEqual(opened(pictures[2]).getpixel((500, 1600)), (0, 0, 255))

    def test_a_page_of_lines_that_has_text_is_its_text(self):
        self.assertEqual(Pdf().page(None, LINES, text="Total").read(), ("[page 1]\nTotal\n", []))
        self.assertEqual(self.started, [])

    def test_an_empty_page_is_still_empty(self):
        """The blank back of a sheet: nothing on it, white paper, a scan of white paper that pypdf cannot read."""
        from PIL import Image
        pdf, white = Pdf(), Image.new("RGB", (1700, 2200), "white")
        pdf.page().page(None, "q Q").page(None, "1 g 0 0 612 792 re f")
        pdf.page({"I": pdf.image(jbig2(white), 1700, 2200, "/JBIG2Decode", "/DeviceGray", 1)})
        self.assertEqual(pdf.read(), ("\n".join(f"[page {k}: no text]\n" for k in (1, 2, 3, 4)), []))
        self.assertNotIn("warning", self.log.getvalue())

    def test_a_picture_cut_out_by_a_mask(self):
        """OPEN-01: pypdf hands it on uncut."""
        from PIL import Image
        whole = Image.new("RGB", (800, 1000), (200, 0, 0))
        left = zlib.compress((b"\0" * 50 + b"\xff" * 50) * 1000)            # 0 shows
        half = zlib.compress((b"\xff" * 200 + b"\0" * 200) * 500)
        for name, mask in (("a stencil", lambda pdf: {"/Mask": self.mask(pdf, left, 800, 1000)}),
                           ("a soft mask of another size", lambda pdf: {"/SMask": pdf.image(half, 400, 500, "/FlateDecode", "/DeviceGray")})):
            with self.subTest(name):
                pdf = Pdf()
                text, pictures = pdf.page({"I": pdf.flate(whole, **mask(pdf))}).read()
                self.assertEqual(text, "[page 1: scanned, as an image]\n")
                img = opened(pictures[0])
                self.assertEqual([img.getpixel((x, 1000)) for x in (300, 1200)], [(200, 0, 0), (255, 255, 255)])
        pdf = Pdf()                                         # one column at the end of rows that do not fill their last byte
        row = zlib.compress((b"\0" * 100 + b"\x40") * 1000)
        self.assertEqual(opened(pdf.page({"I": pdf.flate(whole.resize((802, 1000)), **{"/Mask": self.mask(pdf, row, 802, 1000)})}).read()[1][0]).size, A4)
        whole.paste((0, 0, 200), (400, 0, 800, 1000))
        pdf = Pdf()                                         # the colours that do not show
        img = opened(pdf.page({"I": pdf.flate(whole, **{"/Mask": [200, 200, 0, 0, 0, 0]})}).read()[1][0])
        self.assertEqual([img.getpixel((x, 1000)) for x in (300, 1200)], [(255, 255, 255), (0, 0, 200)])

    def test_a_scan_drawn_on_its_side_or_mirrored(self):
        pdf, scan = Pdf(), picture(1700, 2200)
        pdf.page({"I": pdf.jpeg(scan.rotate(-90, expand=True))}, "q 0 792 -612 0 612 0 cm /I Do Q")
        pdf.page({"I": pdf.jpeg(scan.transpose(1))}, "q 612 0 0 -792 0 792 cm /I Do Q", text="17")
        for url in pdf.read()[1]:
            img = opened(url)
            self.assertEqual(img.size, A4)
            self.assertGreater(img.getpixel((90, 120))[0] - img.getpixel((90, 120))[1], 150)

    def test_a_turned_scan_with_a_few_words(self):
        pdf, scan = Pdf(), picture(1700, 2200)
        for turn, matrix in ((90, "0 792 -612 0 612 0"), (180, "-612 0 0 -792 612 792"), (270, "0 -792 612 0 0 792"),
                             (180, "-300 0 0 -400 400 500")):
            pdf.page({"I": pdf.jpeg(scan.rotate(-turn, expand=True))}, f"q {matrix} cm /I Do Q ", text="Page 17")
        text, pictures = pdf.read()
        self.assertEqual(text.count("with its image]\nPage 17\n"), 4)
        for url in pictures[:3]:
            self.assertMarked(url)
        img = opened(pictures[3]).convert("RGB")            # a small one that stands on its head: with the page around it
        self.assertGreater(img.getpixel((280, 760))[0] - img.getpixel((280, 760))[1], 150)

    def test_16_bits_a_value(self):
        ramp = [x * 65535 // 1599 for x in range(1600)]
        pdf = Pdf()
        pdf.page({"I": pdf.image(zlib.compress(struct.pack(">1600H", *ramp) * 2000, 1), 1600, 2000, "/FlateDecode", "/DeviceGray", 16)})
        pdf.page({"I": pdf.image(zlib.compress(b"".join(struct.pack(">HHH", x, 0, 65535) for x in ramp) * 2000, 1), 1600, 2000,
                                 "/FlateDecode", "/DeviceRGB", 16)})
        text, (grey, colour) = pdf.read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n[page 2: scanned, as an image]\n")
        for x in (100, 700, 1400):
            self.assertAlmostEqual(opened(grey).getpixel((x, 900)), x * 255 // A4[0], delta=2)
            for value, right in zip(opened(colour).getpixel((x, 900)), (x * 255 // A4[0], 0, 255)):
                self.assertAlmostEqual(value, right, delta=4)
        self.assertEqual(self.without(pdf.page(text="Cover"))[0].count("a scan this server cannot read (16 bits a value)"), 2)

    def test_few_bits_a_value(self):
        """pypdf hands on a gray picture of 2 or 4 bits as one that is black all over."""
        ramp = [x * 255 // 1599 for x in range(1600)]
        for bits in (2, 4):
            each = 8 // bits
            row = bytes(sum(ramp[x + k] >> (8 - bits) << (8 - bits * (k + 1)) for k in range(each)) for x in range(0, 1600, each))
            gray = zlib.compress(row * 2000, 1)
            pdf = Pdf()
            for space in ("/DeviceGray", ["/ICCBased", pdf.stream(b"", {"/N": 1, "/Alternate": "/DeviceGray"})],
                          ["/CalGray", {"/WhitePoint": [0.95, 1, 1.09]}]):
                pdf.page({"I": pdf.image(gray, 1600, 2000, "/FlateDecode", space, bits)})
            with self.subTest(bits=bits):
                text, pictures = pdf.read()
                self.assertEqual(text, "".join(f"[page {k}: scanned, as an image]\n" for k in (1, 2, 3)))
                for url in pictures:
                    seen = [opened(url).convert("L").getpixel((x, 900)) for x in (30, 800, 1500)]
                    self.assertLess(seen[0], 9)
                    self.assertTrue(80 < seen[1] < 180, seen)
                    self.assertGreater(seen[2], 230)
                self.assertEqual(self.without(pdf.page(text="Cover"))[0].count(f"cannot read ({bits} bits a value)"), 3)
        pdf = Pdf()                                         # the same fault with 8 bits, in the colours of a print shop
        lab = ["/Lab", {"/WhitePoint": [0.95, 1, 1.09], "/Range": [-128, 127, -128, 127]}]
        pdf.page({"I": pdf.image(zlib.compress(b"".join(bytes((v, 128, 128)) for v in ramp) * 2000, 1), 1600, 2000, ["/FlateDecode"], lab)})
        text, pictures = pdf.read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n")
        self.assertGreater(opened(pictures[0]).convert("L").getpixel((1500, 900)), 200)
        pdf = Pdf()                                         # those that pypdf reads stay
        pdf.page({"I": pdf.image(zlib.compress(b"\x0f\xff" * 900_000, 1), 1200, 1000, "/FlateDecode", "/DeviceRGB", 4)})
        colours = ["/Indexed", "/DeviceRGB", 15, pdf.stream(bytes(range(48)), {})]
        pdf.page({"I": pdf.image(zlib.compress(b"\x0f" * 600_000, 1), 1200, 1000, "/FlateDecode", colours, 4)})
        self.assertTrue(pdf.read() == self.without(pdf))

    def test_a_picture_too_large_for_pypdf(self):
        pdf, scan = Pdf(), picture(5000, 6000, (6, 1))
        text, pictures = pdf.page({"I": pdf.flate(scan)}, "q 612 0 0 792 0 0 cm /I Do Q").read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n")
        self.assertMarked(pictures[0], at=(6, 1))
        self.assertLess(pdf_draw.MEMORY, 2 << 30)

    def test_the_same_bytes_every_time(self):
        from PIL import Image
        pdf, noise = Pdf(), Image.effect_noise((1240, 1754), 90).convert("RGB")
        noise.paste((9, 200, 30), (0, 0, 400, 400))
        strips = {"A": pdf.flate(noise), "B": pdf.flate(noise.rotate(180))}
        pdf.page(None, LINES).page(strips, "q 612 0 0 396 0 0 cm /A Do Q q 612 0 0 396 0 396 cm /B Do Q")
        first = pdf.read()
        documents._cache.clear()
        self.assertTrue(first == pdf.read())
        self.assertEqual([url[:15] for url in first[1]], ["data:image/png;", "data:image/jpeg"])

    def test_a_drawn_page_is_no_larger_than_two_megabytes(self):
        """The pictures of a file lie in the server's memory together, and as long as the file is kept: 600 pages of two strips
        of grain, a file of 0.9 MiB, were 2.7 GiB."""
        from PIL import Image
        pdf, colours = Pdf(), Image.merge("RGB", [Image.effect_noise((1200, 850), 120) for _ in range(3)])
        for noise in (colours, colours.convert("L")):
            strips = {"A": pdf.jpeg(noise.convert("RGB")), "B": pdf.jpeg(noise.convert("RGB").rotate(180))}
            pdf.page(strips, "q 612 0 0 396 0 0 cm /A Do Q q 612 0 0 396 0 396 cm /B Do Q")
        for url in pdf.read()[1]:
            self.assertEqual(opened(url).size, A4)
            self.assertLessEqual(len(raw(url)), 2 << 20)
        self.assertLessEqual(len(pdf_scans._drawn_jpeg(Image.merge("RGB", [Image.effect_noise((2000, 2000), 250) for _ in range(3)]))), 2 << 20)

    def test_the_size_of_a_page(self):
        from serve.api.pdf_draw_child import size_of
        for page, size in (((595, 842), (1413, 2000)), ((842, 595), (2000, 1413)), ((2384, 3370), (1415, 2000)), ((500, 500), (2000, 2000)),
                           ((227, 2270), (531, 5310)), ((10, 14400), (0, 0)), ((0, 10), (0, 0)), ((float("nan"), 10), (0, 0))):
            self.assertEqual(size_of(*page), size, page)

    def test_what_a_page_draws_is_looked_for_in_pieces(self):
        """A pattern holds Python's lock as long as it searches: 70 MB of spaces in one form stopped every thread of the server
        for two seconds, once more for each page that draws it."""
        form = {"/Type": "/XObject", "/Subtype": "/Form", "/BBox": [0, 0, 612, 792], "/Filter": "/FlateDecode"}
        pdf = Pdf()
        empty = pdf.stream(zlib.compress(b" " * 30_000_000, 1), form)
        for _ in range(8):
            pdf.page({"F": empty}, "/F Do")
        still, ends, last = [0.0], threading.Event(), [time.perf_counter()]
        self.addCleanup(ends.set)

        def beat():
            while not ends.wait(0.005):
                now = time.perf_counter()
                still.append(now - last[0])
                last[0] = now
        threading.Thread(target=beat, daemon=True).start()
        text, pictures = pdf.read()
        self.assertEqual((text.count("no text]"), pictures), (8, []))
        self.assertLess(max(still), 0.4)
        shows, looked = pdf_scans._shows, []
        documents._cache.clear()
        with mock.patch.object(pdf_scans, "_shows", lambda *of: looked.append(1) or shows(*of)):
            pdf.read()
        self.assertEqual(len(looked), 9)                    # the pages, and what they share once

    def test_what_a_page_draws_is_found_wherever_it_stands(self):
        """Also across the edge of a piece, and not in half a word there."""
        looks, piece = [], pdf_scans.INK_PIECE

        def shows(content):
            return pdf_scans._shows(content, lambda: looks.append(1))
        for at in range(piece - 6, piece + 80):
            self.assertTrue(shows(b" " * at + b"f* " + b" " * piece), at)
            self.assertFalse(shows(b" " * at + b"foo xf /f fx" + b" " * piece), at)
            self.assertEqual(shows(b" " * at + b"/Form7 Do" + b" " * piece), [b"/Form7"], at)
        self.assertGreater(len(looks), 80)

    def test_a_file_encrypted_without_a_password(self):
        pdf = Pdf().page(None, LINES)
        pdf.writer.encrypt("", "owner", algorithm="RC4-128")
        self.assertEqual(pdf.read()[0], "[page 1: no text, as an image]\n")


class Unchanged(Drawing):
    def ordinary(self) -> Pdf:
        """Pages that are read well without the drawing."""
        from PIL import Image
        pdf, scan, grey = Pdf(), picture(850, 1100), picture(850, 1100).convert("L")
        bits = zlib.compress(grey.convert("1").tobytes())
        jpeg, all_of_it = pdf.jpeg(scan), zlib.compress(bytes(107 * 1100))
        pdf.page({"I": jpeg}).page({"I": pdf.flate(scan)}).page({"I": pdf.flate(grey)}).page(text="Only words, " * 30)
        pdf.page({"I": pdf.image(bits, 850, 1100, "/FlateDecode", "/DeviceGray", 1)}).page({"I": jpeg}, text="Stamp")
        for turn in (90, 180, 270):
            pdf.page({"I": jpeg}, **{"/Rotate": turn})
        pdf.page({"I": jpeg, "Logo": pdf.jpeg(picture(300, 100))}).page({"I": jpeg, "J": jpeg}).page(text="Cover").page()
        pdf.page({"I": pdf.jpeg(picture(1200, 800))}, "q 0 680 -500 0 556 40 cm /I Do Q ", text="Figure 3, on its side")
        pdf.page({"I": jpeg}, "q 1 0 0 -1 0 792 cm q 612 0 0 -792 0 792 cm /I Do Q Q")        # turned over twice
        pdf.page({"I": jpeg}, "1 g 0 0 612 792 re f " + FULL.format("I"))
        pdf.page({"Logo": pdf.jpeg(picture(16, 16))}).page({"Logo": pdf.jpeg(picture(200, 100))}, text="Logo page")
        # a logo beside the picture, one that touches it, a pattern of tiles, and a bar as wide as a picture that is no page
        small = pdf.jpeg(picture(300, 60))
        pdf.page({"I": jpeg, "S": small}, "q 400 0 0 500 100 100 cm /I Do Q q 100 0 0 20 100 700 cm /S Do Q ")
        pdf.page({"I": jpeg, "S": small}, "q 612 0 0 700 0 0 cm /I Do Q q 200 0 0 92 0 700 cm /S Do Q ")
        pdf.page({"S": small}, "".join(f"q 102 0 0 72 {x * 102} {y * 72} cm /S Do Q " for x in range(6) for y in range(11)), text="Menu")
        pdf.page({"I": pdf.jpeg(picture(1000, 800)), "S": small}, "q 300 0 0 240 9 300 cm /I Do Q q 300 0 0 20 9 540 cm /S Do Q ", text="Fig. 1")
        # masks that hide nothing, or white, and one that pypdf applies itself
        pdf.page({"I": pdf.flate(scan, **{"/Mask": self.mask(pdf, all_of_it, 850, 1100)})})
        for shows, unused in ((0, b"\x3f"), (255, b"\xc0")):  # 850 pixels a row: the last six bits of its 107 bytes mean nothing
            mask = pdf.image(zlib.compress((bytes((shows,)) * 106 + unused) * 1100), 850, 1100, "/FlateDecode", "/DeviceGray", 1,
                             **{"/ImageMask": True, "/Decode": [shows // 255, 1 - shows // 255]})
            pdf.page({"I": pdf.flate(scan, **{"/Mask": mask})})
        pdf.page({"I": pdf.flate(scan, **{"/SMask": pdf.flate(Image.new("L", (100, 100), 251))})})
        pdf.page({"I": pdf.flate(scan, **{"/Mask": [250, 255] * 3})})
        pdf.page({"I": pdf.flate(scan, **{"/SMask": pdf.flate(Image.new("L", (100, 100), 255))})})
        pdf.page({"I": pdf.flate(scan, **{"/SMask": pdf.flate(Image.new("L", scan.size, 99))})})
        return pdf

    def test_what_is_read_well_stays_as_it_is(self):
        pdf = self.ordinary()
        was = self.without(pdf)
        self.assertEqual(len(was[1]), 23)
        with mock.patch.object(pdf_draw.Drawer, "_start", side_effect=AssertionError("a page was drawn")):
            now = pdf.read()
        self.assertEqual(now[0], was[0])
        self.assertTrue(now[1] == was[1], "other pictures")
        self.assertTrue(raw(now[1][0]) == kept(picture(850, 1100)))
        self.assertEqual(self.started, [])

    def test_what_pdfium_cannot_read_either_keeps_its_note(self):
        pdf, paper = Pdf(), picture(850, 1100)
        pdf.page({"I": pdf.jbig2()}).page({"I": pdf.jbig2()}, text="Stamp").page({"B": pdf.jpeg(paper), "F": pdf.jbig2(2550, 3300)})
        pdf.page({"Paper": pdf.jpeg(paper), "Ink": pdf.flate(picture(400, 520), **{"/SMask": pdf.jbig2(1700, 2200)})})
        pdf.page({"I": pdf.image(b"x", 800, 600, "/Unknown")}).page({"I": pdf.image(b"no picture", 800, 600, "/DCTDecode")})
        now = pdf.read()
        self.assertEqual(len(self.started), 1)
        self.assertEqual(now[0].count("cannot"), 6, now[0])
        self.assertTrue(now == self.without(pdf))
        self.assertRaisesRegex(ValueError, "scans this server cannot read .JBIG2.", Pdf.read, (p := Pdf()).page({"I": p.jbig2()}))

    def test_a_scan_that_is_there_to_its_last_row_has_no_note(self):
        """A JPEG without its end mark, or with bytes before its start."""
        for options in ({}, {"subsampling": 0}):
            data = as_jpeg(picture(1700, 2200, (7, 7)), **options)
            for name, file in (("no end", data[:-2]), ("bytes before it", b"\r\n" + data), ("both", b"\0" + data[:-2])):
                with self.subTest(name, **options):
                    pdf = Pdf()
                    text, pictures = pdf.page({"I": pdf.image(file, 1700, 2200, "/DCTDecode")}).read()
                    self.assertEqual(text, "[page 1: scanned, as an image]\n")
                    self.assertMarked(pictures[0], at=(7, 7))
        short = as_jpeg(picture(1700, 2200, (7, 7)))
        for cut in (3, 400):                                # nearly all of it is not all of it
            pdf = Pdf()
            self.assertIn("cannot be read", pdf.page({"I": pdf.image(short[:-cut], 1700, 2200, "/DCTDecode")}).read()[0])

    def test_a_scan_that_may_be_whole(self):
        """pypdf refuses it for its dictionary, PDFium draws it, and nobody can tell whether it is all there."""
        fax = group4(picture(1700, 2200, (3, 3)))
        parms = {"/DecodeParms": {"/K": -1, "/Columns": 1700, "/Rows": 2200, "/BlackIs1": 0}}
        pdf = Pdf()
        image = pdf.image(fax, 1700, 2200, "/CCITTFaxDecode", "/DeviceGray", 1, **parms)
        text, pictures = pdf.page({"I": image}).page({"I": image}, text="Stamp").read()
        self.assertEqual(text, "[page 1: a scan that may be damaged, as far as it can be read, as an image]\n"
                         "[page 2, with its image]\nStamp\n[page 2: its image may be damaged, and is shown as far as it can be read]\n")
        self.assertMarked(pictures[0], at=(3, 3))
        self.assertNotIn("warning", self.log.getvalue())
        progressive = as_jpeg(picture(1700, 2200), progressive=True)[:-2]
        pdf = Pdf()
        self.assertIn("may be damaged", pdf.page({"I": pdf.image(progressive, 1700, 2200, "/DCTDecode")}).read()[0])
        for options in ({"restart_marker_rows": 1}, {"restart_marker_blocks": 4}):
            data = as_jpeg(picture(1700, 2200), **options)  # cut off just before a restart mark it ends as a whole one does
            marks = [k for k in range(len(data) - 1) if data[k] == 0xff and 0xd0 <= data[k + 1] <= 0xd7]
            for cut, note in ((marks[len(marks) // 4], "may be damaged"), (marks[len(marks) // 2], "may be damaged"), (marks[-1], "may be damaged"),
                              (marks[-1] + 2, "cannot be read"), (len(data), "scanned, as an image")):
                with self.subTest(cut=cut, **options):
                    pdf = Pdf()
                    self.assertIn(note, pdf.page({"I": pdf.image(data[:cut], 1700, 2200, "/DCTDecode")}).read()[0])

    def test_what_is_only_drawn_in_part_keeps_its_note(self):
        """Strips of which one is broken, and pictures that end too early."""
        jpeg, values = as_jpeg(picture(1700, 2200, (0, 0))), b"\x80" * 80_000_000
        broken = {"JPEG": lambda pdf: {"I": pdf.image(jpeg[:len(jpeg) // 2], 1700, 2200, "/DCTDecode")},
                  "too large": lambda pdf: {"I": pdf.image(zlib.compress(values, 1), 6000, 6000, "/FlateDecode")}}
        for why, images in broken.items():
            with self.subTest(why):
                pdf = Pdf()
                text, pictures = pdf.page(images(pdf)).read()
                self.assertEqual(text, f"[page 1: a scan; one of its layers ({why}) cannot be read by this server, only the rest "
                                 "follows as an image]\n")
                self.assertEqual(len(pictures), 1)
        pdf, scan = Pdf(), picture(1700, 2200)
        strips = {f"I{k}": pdf.jpeg(scan.crop((0, k * 550, 1700, k * 550 + 550))) for k in range(3)} | {"I3": pdf.jbig2(1700, 550)}
        text, pictures = pdf.page(strips, "".join(f"q 612 0 0 198 0 {594 - 198 * k} cm /I{k} Do Q " for k in range(4))).read()
        self.assertIn("one of its layers (JBIG2) cannot be read by this server", text)
        self.assertMarked(pictures[0])


class Contained(Drawing):
    """The process may crash, hang, lie or grow: that costs the page and nothing else."""
    def child(self, code: str) -> Path:
        folder = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(folder) / "child.py"
        head = ("import sys, os, time, struct\n"
                "if sys.platform == 'win32': import ctypes; ctypes.WinDLL('kernel32').SetErrorMode(0x8003)\n"
                "out = sys.stdout.buffer\nn, = struct.unpack('<Q', sys.stdin.buffer.read(8))\n"
                "assert len(sys.stdin.buffer.read(n)) == n\n"
                "def pages(k):\n    out.write(struct.pack('<i', k)); out.flush()\n"
                "def ask():\n    return struct.unpack('<II', sys.stdin.buffer.read(8))\n")
        path.write_text(head + code, encoding="utf-8")
        self.enterContext(mock.patch.object(pdf_draw, "_CHILD", path))
        return path

    def scans(self, count: int = 1) -> Pdf:
        pdf = Pdf().page(text="Cover")
        for _ in range(count):
            pdf.page({"I": pdf.jbig2()})
        return pdf

    def test_whatever_goes_wrong_costs_the_page(self):
        self.enterContext(mock.patch.object(pdf_draw, "PAGE_SECONDS", 1))
        for name, code, starts in (
                ("a crash at the start", "os.abort()", 3), ("a crash at a page", "pages(6); ask(); os.abort()", 3),
                ("an access violation", "pages(6); ask(); import ctypes; ctypes.string_at(8)", 3),
                ("a hang", "pages(6); ask(); time.sleep(60)", 1), ("no answer", "time.sleep(60)", 1),
                ("half a page", "pages(6); ask(); out.write(struct.pack('<IIQ', 9, 9, 0) + b'x'); out.flush()", 3),
                ("a page of another size", "pages(6); ask(); out.write(struct.pack('<IIQ', 1 << 30, 9, 0)); out.flush(); time.sleep(60)", 3),       # not waited for
                ("a file it cannot read", "pages(-1)", 1), ("another number of pages", "pages(5); time.sleep(60)", 1)):
            with self.subTest(name), mock.patch.object(pdf_draw, "START_SECONDS", 2 if name == "no answer" else 60):
                self.child(code)
                del self.started[:]
                pdf = self.scans(5)
                now = pdf.read()
                self.assertEqual(len(self.started), starts)
                self.assertEndedNow()
                self.assertTrue(now == self.without(pdf))
                self.assertEqual(now[0].count("cannot read (JBIG2)"), 5)

    def assertEndedNow(self):
        self.assertEqual([p.poll() is None for p in self.started], [False] * len(self.started))

    def test_the_pages_after_a_crash_are_drawn(self):
        """The first process dies at its first page; the next one goes on with the second."""
        real, path = pdf_draw._CHILD, self.child("os.abort()")
        pdf = Pdf().page(None, LINES).page(None, LINES)
        starts = iter((path, real))
        start = pdf_draw.Drawer._start

        def each(drawer):
            with mock.patch.object(pdf_draw, "_CHILD", next(starts)):
                start(drawer)
        with mock.patch.object(pdf_draw.Drawer, "_start", each):
            self.assertEqual(pdf.read()[0], "[page 1: no text]\n\n[page 2: no text, as an image]\n")
        self.assertIn("warning: page 1 of a PDF could not be drawn: its process ended", self.log.getvalue())

    def test_slow_files_do_not_hold_up_the_others(self):
        """Two files are parsed at a time and two are drawn; one that is being drawn has no place among those parsed."""
        self.child("pages(2); ask(); time.sleep(60)")
        self.enterContext(mock.patch.object(pdf_draw, "PAGE_SECONDS", 6))
        slow = [self.scans(), self.scans()]
        slow[1].writer.add_metadata({"/Title": "another file"})
        read, gone = {}, threading.Event()

        def one(k, client=None):
            try:
                with documents.sources(ImageSources(), client):
                    read[k] = documents.expand_documents([anthropic_doc(slow[k % 2].bytes(), f"{k}.pdf")])
            except ClientGone:
                read[k] = ClientGone
        threads = [threading.Thread(target=one, args=(k,)) for k in range(2)]
        for thread in threads:
            thread.start()
        ends = time.monotonic() + 15
        while len(self.started) < 2 and time.monotonic() < ends:
            time.sleep(0.02)
        began = time.monotonic()
        self.assertEqual(Pdf().page(text="Total").read()[0], "[page 1]\nTotal\n")
        self.assertLess(time.monotonic() - began, 3)
        slow[0].writer.add_metadata({"/Title": "a third file"})
        waits = threading.Thread(target=one, args=(2, lambda: gone))        # for a place to draw, until its client leaves
        waits.start()
        time.sleep(0.5)
        self.assertEqual((len(self.started), 2 in read), (2, False))
        gone.set()
        waits.join(3)
        self.assertIs(read.get(2), ClientGone)
        for thread in threads:
            thread.join(30)
        self.assertEqual([read[k][0]["text"].count("cannot read (JBIG2)") for k in range(2)], [1, 1])
        for places in (documents._parses, pdf_draw._places):                # all given back
            self.assertEqual(places._value, 2)

    def test_the_wait_for_a_place_does_not_count(self):
        """Neither for the file's five minutes nor for the time of its drawing."""
        pdf_draw._places.acquire()
        pdf_draw._places.acquire()
        threading.Timer(1.5, pdf_draw._places.release, (2,)).start()
        with mock.patch.object(documents, "MAX_PDF_SECONDS", 1.2), mock.patch.object(pdf_draw, "FILE_SECONDS", 1.2):
            self.assertEqual(Pdf().page(None, LINES).page(None, LINES).read()[0].count("no text, as an image"), 2)

    def test_a_failure_that_may_pass_is_not_kept_for_long(self):
        """A busy or a sleeping laptop: the same file is tried again after a minute, after ten and after a hundred."""
        real, now = pdf_draw._CHILD, [1000.0]
        pdf = Pdf().page(None, LINES)
        for name, code in (("a crash", "os.abort()"), ("a hang", "time.sleep(60)")):
            with self.subTest(name), mock.patch.object(pdf_draw, "START_SECONDS", 1), \
                    mock.patch.object(documents, "_now", lambda: now[0]):
                documents._cache.clear()
                drawn = []
                for later, works in ((0, False), (50, True), (11, False), (500, True), (101, True), (9999, False)):
                    now[0] += later
                    del self.started[:]
                    with mock.patch.object(pdf_draw, "_CHILD", real if works else self.child(code)):
                        pictures = len(pdf.read()[1])
                    drawn.append((len(self.started), pictures))
                self.assertEqual(drawn, [(1, 0), (0, 0), (1, 0), (0, 0), (1, 1), (0, 1)])       # (processes, pictures)

    def test_the_same_for_a_file_whose_time_ran_out(self):
        pdf = Pdf().page(None, LINES).page(None, LINES)
        with mock.patch.object(documents, "_now", lambda: 0.0), mock.patch.object(pdf_draw, "FILE_SECONDS", 0.001):
            self.assertEqual(len(pdf.read()[1]), 1)
        with mock.patch.object(documents, "_now", lambda: 61.0):
            self.assertEqual(len(pdf.read()[1]), 2)

    def test_a_file_that_pdfium_refuses_is_kept(self):
        """Another try would give the same."""
        self.child("pages(-1)")
        pdf = self.scans()
        with mock.patch.object(documents, "_now", lambda: 0.0):
            pdf.read()
        with mock.patch.object(documents, "_now", lambda: 1e9):
            pdf.read()
        self.assertEqual(len(self.started), 1)

    def test_the_time_for_a_file_ends(self):
        with mock.patch.object(pdf_draw, "FILE_SECONDS", 0.001):
            self.assertEqual(Pdf().page(None, LINES).page(None, LINES).read()[0].count("no text, as an image"), 1)

    @unittest.skipUnless(os.name == "nt", "a Job Object")
    def test_it_has_no_more_than_it_needs(self):
        """Memory within the limit, no second process, no variables of the server's, no file left behind."""
        self.child("""
pages(1); ask()
found = []
try:
    held = [bytes(64 << 20) for _ in range(20)]
except MemoryError:
    found.append('memory')
held = None
import subprocess
try:
    subprocess.Popen([sys.executable, '-c', 'pass'])
except OSError:
    found.append('process')
if 'SECRET_KEY' not in os.environ and 'PATH' not in os.environ:
    found.append('variables')
import ctypes
if not ctypes.windll.kernel32.GetConsoleWindow():
    found.append('window')
out.write(struct.pack('<IIQ', 0, 0, 0)); out.flush()
open(sys.argv[0] + '.txt', 'w').write(' '.join(found))
""")
        with mock.patch.dict(os.environ, {"SECRET_KEY": "x"}), pdf_draw.Drawer(b"%PDF") as drawer:
            self.assertIsNone(drawer.draw(0, 1, 0))
            found, ends = Path(str(pdf_draw._CHILD) + ".txt"), time.monotonic() + 15
            while not (found.exists() and found.read_text()) and time.monotonic() < ends:
                time.sleep(0.05)
            self.assertEqual(found.read_text(), "memory process variables window")

    @unittest.skipUnless(os.name == "nt", "Windows' integrity levels")
    def test_it_cannot_open_the_server(self):
        """Before it gets the file it gives up the rights to read or change the memory of the user's programs."""
        import ctypes
        from ctypes import wintypes
        k32, adv = ctypes.WinDLL("kernel32"), ctypes.WinDLL("advapi32")
        adv.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE))
        adv.GetTokenInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        data = Pdf().page(None, LINES).bytes()
        with pdf_draw.Drawer(data) as drawer:
            self.assertIsNotNone(drawer.draw(0, 1, 0))
            token, size, label = wintypes.HANDLE(), wintypes.DWORD(), ctypes.create_string_buffer(64)
            self.assertTrue(adv.OpenProcessToken(int(drawer.proc._handle), 8, ctypes.byref(token)))
            self.addCleanup(k32.CloseHandle, token)
            self.assertTrue(adv.GetTokenInformation(token, 25, label, 64, ctypes.byref(size)))
            # the label's SID stands behind its pointer and attributes: S-1-16-<level>, the level in its last 4 bytes
            self.assertEqual(struct.unpack("<I", label.raw[size.value - 4:size.value])[0], 0)
        self.child(f"""
sys.path.insert(0, {str(Path(pdf_draw.__file__).parent)!r})
import ctypes, pdf_draw_child
opened = ctypes.WinDLL('kernel32').OpenProcess
opened.restype = ctypes.c_void_p
def reached():      # to read its memory, to write it, to take its handles
    return sum(1 << k for k, right in enumerate((0x10, 0x20 | 0x8, 0x40)) if opened(right, 0, {os.getpid()}))
before = reached()
pdf_draw_child.step_down()
pages(1); ask(); out.write(struct.pack('<IIQ', 9, 9, before << 8 | reached()) + bytes(9 * 28)); out.flush()
""")
        with pdf_draw.Drawer(data) as drawer:
            self.assertEqual(drawer.draw(0, 1, 0).failed, 7 << 8)

    @unittest.skipUnless(os.name == "nt", "Windows' integrity levels")
    def test_it_reads_no_file_with_the_rights_it_should_have_given_up(self):
        path = Path(pdf_draw.__file__).with_name("pdf_draw_child.py")
        code = path.read_text(encoding="utf-8")
        self.assertIn("S-1-16-0", code)
        with tempfile.TemporaryDirectory() as folder:
            wrong = Path(folder) / "child.py"
            wrong.write_text(code.replace("S-1-16-0", "S-1-16-x"), encoding="utf-8")
            with mock.patch.object(pdf_draw, "_CHILD", wrong):
                self.assertEqual(Pdf().page(None, LINES).read(), ("[page 1: no text]\n", []))

    def test_no_file_is_written(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        with mock.patch.dict(os.environ, {"TEMP": folder, "TMP": folder, "TMPDIR": folder}), mock.patch.object(tempfile, "tempdir", folder):
            self.assertEqual(len(Pdf().page(None, LINES).read()[1]), 1)
        self.assertEqual(os.listdir(folder), [])

    def test_a_client_that_leaves_ends_it(self):
        self.child("pages(2); ask(); time.sleep(60)")
        gone = threading.Event()
        threading.Timer(1.0, gone.set).start()
        began = time.monotonic()
        with documents.sources(ImageSources(), lambda: gone), self.assertRaises(ClientGone):
            self.scans().read()
        self.assertLess(time.monotonic() - began, 15)          # its 20 seconds are not waited for
        self.assertEndedNow()
        self.assertEqual(len(documents._cache), 0)

    def test_a_client_that_leaves_between_quick_pages(self):
        """Every page answers at once, so no wait is long enough to look at the client."""
        self.child("import itertools\npages(301)\nfor _ in itertools.count(): ask(); out.write(struct.pack('<IIQ', 0, 0, 0)); out.flush()")
        gone, asked, page = threading.Event(), [], pdf_draw.Drawer._page

        def third(proc, number, check):
            asked.append(number)
            if len(asked) == 3:
                gone.set()
            return page(proc, number, check)
        with mock.patch.object(pdf_draw.Drawer, "_page", staticmethod(third)), \
                documents.sources(ImageSources(), lambda: gone), self.assertRaises(ClientGone):
            self.scans(300).read()
        self.assertEqual(len(asked), 3)
        self.assertEndedNow()

    def test_a_request_whose_client_hangs_up(self):
        from serve.engine.mock import MockEngine
        from serve.handler import serve
        from serve.service import Service
        from serve.tests.test_documents import TEMPLATE
        from serve.util.text import ByteTokenizer
        self.child("pages(2); ask(); time.sleep(60)")
        tok = ByteTokenizer()
        service = Service(MockEngine(tok, "ok", max_context=16384), tok, TEMPLATE)
        service.vision = mock.Mock()                        # a model with image input
        server = serve(service, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        body = json.dumps({"model": service.model, "max_tokens": 4, "messages": [{"role": "user", "content": [anthropic_doc(self.scans().bytes())]}]})
        client = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
        client.request("POST", "/v1/messages", body, {"Content-Type": "application/json"})
        ends = time.monotonic() + 15
        while not self.started and time.monotonic() < ends:
            time.sleep(0.05)
        self.assertIsNone(self.started[0].poll())
        client.close()
        self.started[0].wait(15)                            # before its 20 seconds

    def test_it_ends_with_the_server(self):
        path = self.child("pages(1); ask(); time.sleep(60)")
        code = (f"import sys, threading, time\nsys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})\n"
                "from pathlib import Path\nfrom serve.api import pdf_draw\n"
                f"pdf_draw._CHILD = Path({str(path)!r})\npdf_draw.PAGE_SECONDS = 60\n"
                "drawer = pdf_draw.Drawer(b'%PDF')\nthreading.Thread(target=drawer.draw, args=(0, 1, 0), daemon=True).start()\n"
                "while drawer.proc is None or drawer.asking is None: time.sleep(.05)\n"
                "print(drawer.proc.pid, flush=True)\ntime.sleep(60)\n")
        server = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-c", code], stdout=subprocess.PIPE,
                                  env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.addCleanup(server.stdout.close)
        child = psutil.Process(int(server.stdout.readline()))
        self.assertTrue(child.is_running())
        server.kill()                                       # it cannot tidy up
        server.wait(10)
        with contextlib.suppress(psutil.NoSuchProcess):
            child.wait(10)


class WithoutImageInput(Drawing):
    def test_a_page_is_not_drawn_for_a_model_that_would_refuse_the_picture(self):
        pdf = Pdf().page(None, LINES).page(text="Total")
        with documents.sources(ImageSources(), None, False):
            self.assertEqual(pdf.read(), ("[page 1: no text]\n\n[page 2]\nTotal\n", []))
        self.assertEqual(self.started, [])
        self.assertEqual(len(pdf.read()[1]), 1)             # what is kept for the one is not given to the other

    def test_a_system_prompt_cannot_hold_a_picture(self):
        from serve.api.responses import input_messages
        from serve.frontend import anthropic_to_messages, openai_to_messages
        part = anthropic_doc(Pdf().page(None, LINES).page(text="Total").bytes())
        file = {"filename": "a.pdf", "file_data": part["source"]["data"]}
        ask = {"role": "user", "content": "Go on."}
        for name, system in (
                ("messages", lambda role: anthropic_to_messages({"system": [part], "messages": [ask]})[0][0]),
                ("messages, a turn", lambda role: anthropic_to_messages({"messages": [{"role": role, "content": [part]}, ask]})[0][0]),
                ("chat", lambda role: openai_to_messages({"messages": [
                    {"role": role, "content": [{"type": "file", "file": file}]}, ask]})[0][0]),
                ("responses", lambda role: input_messages({"input": [
                    {"type": "message", "role": role, "content": [{"type": "input_file", **file}]}, ask]})[0])):
            for role in ("system", "developer"):
                with self.subTest(name, role=role):
                    self.assertIn("[page 1: no text]\n\n[page 2]\nTotal", system(role)["content"])
        self.assertEqual(self.started, [])

    def test_over_http(self):
        from serve.tests.test_documents import OverHttp
        body = {"max_tokens": 16, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": [
            anthropic_doc(Pdf().page(None, LINES).page(text="Total").bytes())]}]}
        status, reply, prompt = OverHttp.post(self, "/v1/messages", body)
        self.assertEqual(status, 200, reply)
        self.assertIn("[page 1: no text]\n\n[page 2]\nTotal", prompt)


class Share(Drawing):
    """The drawn pages of a request fill half of the model's context at most: a chat that went on before they were drawn, when
    a long scan was a few hundred words, still goes on."""
    def service(self, model: str, context: int):
        from serve.models import dialect_for
        return mock.Mock(vision=mock.Mock(), engine=mock.Mock(max_context=context, known_ctx=0, configured_ctx=0),
                         dialect=dialect_for(model, None, "qwen4" if model == "qwen4exp" else None))

    def book(self, count: int, first: int = 1) -> dict:
        pdf = Pdf()
        scan = pdf.image(jbig2(picture(850, 1100)), 850, 1100, "/JBIG2Decode", "/DeviceGray", 1)
        for k in range(count):
            pdf.page({"I": scan}, text=f"Page {first + k}")
        return anthropic_doc(pdf.bytes(), "book.pdf")

    def ask(self, most: int, *turns) -> list:
        """The content of each user turn of a request for a model that may have `most` pages drawn."""
        from serve.frontend import anthropic_to_messages
        messages = [m for k, turn in enumerate(turns) for m in (
            [{"role": "assistant", "content": "Yes."}] if k else []) + [{"role": "user", "content": turn}]]
        with documents.sources(ImageSources(), None, most):
            return [m["content"] for m in anthropic_to_messages({"messages": messages})[0] if m["role"] == "user"]

    @staticmethod
    def pictures(content) -> int:
        return sum(item["type"] == "image" for item in content) if isinstance(content, list) else 0

    @staticmethod
    def text(content) -> str:
        return content if isinstance(content, str) else "".join(i["text"] for i in content if i["type"] == "text")

    def test_how_many_pages_a_model_may_have_drawn(self):
        """Half of the context by the most a page of 2,000 x 2,000 pixels costs: 63 x 63 cells of 32 pixels, Muse's 4,096, Mistral's
        3,080, and the two marks around a picture."""
        for dialect, context, most in (("qwen4exp", 262144, 33), ("qwen4exp", 1048576, 132), ("museglimmer", 131072, 15),
                                       ("museglimmer", 1048576, 127), ("mistral5", 262144, 42), ("qwen4exp", 4096, 0)):
            with self.subTest(dialect=dialect, context=context):
                service = self.service(dialect, context)
                self.assertEqual(pdf_draw.most_pages(service), most)
                service.engine.max_context, service.engine.known_ctx = 0, context      # its model was unloaded
                self.assertEqual(pdf_draw.most_pages(service), most)
                service.engine.known_ctx, service.engine.configured_ctx = 0, context   # it has not been loaded yet
                self.assertEqual(pdf_draw.most_pages(service), most)
                service.vision = None
                self.assertEqual(pdf_draw.most_pages(service), 0)
        # Lazy/unloaded model with no known or configured context yet: do not disable drawing (returns None, not 0).
        unloaded = self.service("qwen4exp", 0)
        unloaded.engine.known_ctx = unloaded.engine.configured_ctx = 0
        self.assertIsNone(pdf_draw.most_pages(unloaded))

    def test_the_pages_past_it_keep_their_note(self):
        content, = self.ask(7, [self.book(10)])
        text = self.text(content)
        self.assertEqual(self.pictures(content), 7)
        self.assertEqual(text.count(", with its image]"), 7)
        self.assertEqual(text.count("a scan this server cannot read (JBIG2)]"), 3)
        self.assertIn('[not drawn: 3 pages, from page 8 on. The drawn pages of a request may fill half of the model\'s context. '
                      'To see them, name them with "pages", such as "8-10", in a request without the others]\n</document>', text)
        self.assertIn('[not drawn: page 10. ', self.text(self.ask(9, [self.book(10)])[0]))
        part = {**self.book(10), "pages": "8-10"}
        self.assertEqual(self.pictures(self.ask(7, [part])[0]), 3)
        self.assertEqual(self.text(self.ask(10, [self.book(10)])[0]).count("not drawn"), 0)

    def test_the_first_ones_of_the_request_are_drawn(self):
        """So a chat that grows at its end sends the same beginning."""
        one, two = self.book(4), self.book(4, 100)
        ask = {"type": "text", "text": "What does it say?"}
        first = self.ask(6, [one, ask])
        second = self.ask(6, [one, ask], [two, ask])
        self.assertEqual([self.pictures(c) for c in second], [4, 2])
        self.assertTrue(second[0] == first[0])
        starts = len(self.started)
        third = self.ask(6, [one, ask], [two, ask], [one, two, ask])
        self.assertTrue(third[:2] == second)
        self.assertEqual(self.pictures(third[2]), 0)
        self.assertEqual(self.text(third[2]).count("not drawn"), 2)
        self.assertEqual(len(self.started), starts)         # nothing is drawn for a page that is not shown
        self.assertEqual(self.ask(6, [two, ask])[0], self.ask(8, [two, ask])[0])       # in the first place all of it is there again
        self.assertEqual(self.pictures(self.ask(6, [two, ask])[0]), 4)

    def test_a_page_counts_whether_or_not_it_could_be_drawn(self):
        """What a drawing did, and how long it took, changes nothing for the pages after it."""
        real, calls = pdf_draw.Drawer._page, []

        def second_fails(proc, number, check):
            calls.append(number)
            if number == 1:
                raise ValueError
            return real(proc, number, check)
        with mock.patch.object(pdf_draw.Drawer, "_page", staticmethod(second_fails)):
            content, = self.ask(3, [self.book(5)])
        self.assertEqual((calls, self.pictures(content)), ([0, 1, 2], 2))

    def test_a_file_of_scans_alone_is_not_refused_for_its_place(self):
        pdf = Pdf()
        scan = pdf.image(jbig2(picture(425, 550)), 425, 550, "/JBIG2Decode", "/DeviceGray", 1)
        pdf.page({"I": scan}).page({"I": scan})
        content, = self.ask(3, [self.book(3), anthropic_doc(pdf.bytes())])
        self.assertIn("[not drawn: 2 pages, from page 1 on. ", self.text(content))

    def test_without_the_package_nothing_is_said_of_it(self):
        with mock.patch.object(pdf_draw, "library", lambda: None):
            self.assertNotIn("not drawn", self.text(self.ask(1, [self.book(3)])[0]))

    def test_a_kept_chat_with_a_long_scan_is_answered(self):
        """100 pages, on the smallest and the largest context that is installed, each page as dear as one can be: the chat goes
        on, and its next turn sends the same beginning."""
        from serve.engine.image_source import load_image
        from serve.handler import serve
        from serve.tests import test_encode_groups
        book, ask, held = self.book(100), {"type": "text", "text": "What does it say?"}, test_encode_groups.Pictures()
        self.addCleanup(held.doCleanups)
        for model, context, rows, drawn in (("museglimmer", 131072, 4096, 15), ("qwen4exp", 1048576, 3969, 100)):
            with self.subTest(model), mock.patch.object(test_encode_groups, "rows_of", lambda data: rows):
                dialect = self.service(model, context).dialect
                service = held.service(context)
                service.dialect.picture_rows, service.dialect.picture_cell = dialect.picture_rows, dialect.picture_cell
                self.enterContext(mock.patch("serve.engine.vision.load_image", load_image))     # not the pictures of that test
                server = serve(service, port=0)
                self.addCleanup(server.server_close)
                self.addCleanup(server.shutdown)
                prompts = []
                turns = [{"role": "user", "content": [book, ask]}]
                for _ in range(2):
                    client = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=100)
                    self.addCleanup(client.close)
                    client.request("POST", "/v1/messages", json.dumps({"model": service.model, "max_tokens": 16, "messages": turns}),
                                   {"Content-Type": "application/json"})
                    reply = client.getresponse()
                    self.assertEqual(reply.status, 200, reply.read()[:300])
                    prompts.append(list(service.engine.last_prompt))
                    turns += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "And then?"}]
                self.assertGreater(len(prompts[0]), drawn * rows)
                self.assertLess(len(prompts[0]), drawn * rows + 20_000)
                same = next((k for k, (a, b) in enumerate(zip(*prompts)) if a != b), len(prompts[0]))
                self.assertGreater(same, len(prompts[0]) - 100)

    def test_the_share_leaves_room(self):
        """What the drawn pages of a long scan cost beside the text of its 100 pages."""
        book, ask = self.book(100), {"type": "text", "text": "What does it say?"}
        for name, context in (("museglimmer", 131072), ("qwen4exp", 262144), ("qwen4exp", 1048576)):
            with self.subTest(name, context=context):
                service = self.service(name, context)
                most = pdf_draw.most_pages(service)
                first = self.ask(most, [book, ask])
                second = self.ask(most, [book, ask], [ask])
                self.assertTrue(second[0] == first[0])
                self.assertEqual(self.pictures(first[0]), min(most, 100))
                cost = self.pictures(first[0]) * (min(service.dialect.picture_rows, 63 * 63 if name == "qwen4exp" else 72 * 72) + 2)
                self.assertLessEqual(cost + len(self.text(first[0])), context * 0.6)    # a token has a character at least


class WithoutThePackage(unittest.TestCase):
    def test_the_server_reads_pdfs_as_before(self):
        found = pdf_draw.importlib.util.find_spec
        pdf_draw.library.cache_clear()
        self.addCleanup(pdf_draw.library.cache_clear)
        documents._cache.clear()
        with mock.patch.object(pdf_draw.importlib.util, "find_spec", lambda name: None if name == "pypdfium2_raw" else found(name)), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            pdf = Pdf().page(None, LINES)
            self.assertEqual(pdf.page({"I": pdf.jbig2()}, text="Stamp").read(),
                             ("[page 1: no text]\n\n[page 2]\nStamp\n[page 2: a scan this server cannot read (JBIG2)]\n", []))
        self.assertNotIn("could not be drawn", log.getvalue())


if __name__ == "__main__":
    unittest.main()
