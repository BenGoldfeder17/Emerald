"""The picture a scanned PDF page is read as: upright, within a picture's limits, one unpacked at a time, and with a note
for what the page holds beside it that cannot be handed over."""
from __future__ import annotations

import base64
import contextlib
import io
import itertools
import random
import unittest
import zlib
from unittest import mock

from serve.api import documents, pdf_draw, pdf_scans
from serve.engine.errors import ClientGone
from serve.engine.image_source import ImageSources
from serve.frontend import anthropic_to_messages
from serve.tests.test_documents import anthropic_doc, pdf_object

FULL = "q 612 0 0 792 0 0 cm /{} Do Q "
RED = (220, 20, 20)


def picture(w: int, h: int, mark: tuple = (0, 0)):
    """White, with a red mark an eighth of each side large, `mark` eighths from the top left corner."""
    from PIL import Image
    img = Image.new("RGB", (w, h), "white")
    img.paste(RED, (mark[0] * w // 8, mark[1] * h // 8, (mark[0] + 1) * w // 8, (mark[1] + 1) * h // 8))
    return img


def as_jpeg(img, **options) -> bytes:
    out = io.BytesIO()
    img.save(out, format="JPEG", **options)
    return out.getvalue()


def kept(img) -> bytes:
    """A JPEG scan as pypdf hands it on and 1.3.0 gave it to the model: its pixels written once more with its own tables."""
    from PIL import Image
    out = io.BytesIO()
    Image.open(io.BytesIO(as_jpeg(img))).save(out, format="JPEG", quality="keep")
    return out.getvalue()


class Pdf:
    """A PDF made page by page: `jpeg`, `flate` and `stream` store an image, `page` draws them by name."""

    def __init__(self):
        from pypdf import PdfWriter
        self.writer = PdfWriter()

    def stream(self, data: bytes, entries: dict):
        from pypdf.generic import StreamObject
        stream = StreamObject()
        stream._data = data
        stream.update(pdf_object(entries))
        return self.writer._add_object(stream)

    def image(self, data: bytes, w: int, h: int, kind: str, color: str = "/DeviceRGB", bits: int = 8, **more):
        return self.stream(data, {"/Type": "/XObject", "/Subtype": "/Image", "/Width": w, "/Height": h, "/ColorSpace": color,
                                  "/BitsPerComponent": bits, "/Filter": kind, **more})

    def jpeg(self, img, **options):
        return self.image(as_jpeg(img, **options), *img.size, "/DCTDecode")

    def flate(self, img, **more):
        return self.image(zlib.compress(img.tobytes(), 1), *img.size, "/FlateDecode", {"L": "/DeviceGray"}.get(img.mode, "/DeviceRGB"), **more)

    def jbig2(self, w: int = 1700, h: int = 2200):
        return self.image(b"\0" * 64, w, h, "/JBIG2Decode", "/DeviceGray", 1)

    def page(self, images: dict | None = None, content: str | bytes | None = None, text: str = "", **entries):
        """A page that draws `images` over all of itself, or as `content` says, with `text` on it."""
        images = images or {}
        if content is None:
            content = "".join(FULL.format(name) for name in images)
        if text:
            content += f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        page = self.writer.add_blank_page(612, 792)
        page.update(pdf_object({
            "/Contents": self.stream(content.encode() if isinstance(content, str) else content, {}),
            "/Resources": {"/XObject": {f"/{k}": v for k, v in images.items()},
                           "/Font": {"/F1": {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}}}, **entries}))
        return self

    def bytes(self) -> bytes:
        out = io.BytesIO()
        self.writer.write(out)
        return out.getvalue()

    def read(self) -> tuple[str, list]:
        """(the text of its items, their pictures as data: URLs)"""
        items = documents.expand_documents([anthropic_doc(self.bytes(), "scan.pdf")])
        text = "".join(i["text"] for i in items if i["type"] == "text")
        return text.split("\n", 1)[1].rsplit("</document>", 1)[0], [i["image_url"] for i in items if i["type"] == "image_url"]


def raw(url: str) -> bytes:
    return base64.b64decode(url.split(",", 1)[1])


def opened(url: str):
    from PIL import Image
    return Image.open(io.BytesIO(raw(url)))


class PdfScans(unittest.TestCase):
    def setUp(self):
        from pypdf import apply_configuration
        documents._cache.clear()
        self.enterContext(apply_configuration(jbig2dec_binary=None))     # a machine that has the program would read JBIG2
        self.enterContext(mock.patch.object(pdf_draw, "library", lambda: None))      # without PDFium; with it: test_pdf_draw.py
        self.log = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def assertPictures(self, urls: list, files: list):
        self.assertEqual([len(raw(url)) for url in urls], [len(f) for f in files])
        self.assertTrue([raw(url) for url in urls] == files, "other bytes")      # not assertEqual: it would compare them for minutes

    def assertUpright(self, url: str, size: tuple):
        img = opened(url)
        self.assertEqual(img.size, size)
        x, y = size[0] // 16, size[1] // 16                      # the middle of the mark
        for at, red in (((x, y), True), ((size[0] - x, y), False), ((x, size[1] - y), False), ((size[0] - x, size[1] - y), False)):
            self.assertEqual(img.convert("RGB").getpixel(at)[1] < 128, red, at)


class Turned(PdfScans):
    def stored(self, turn: int):
        """A page's picture as it is stored when the page shows it `turn` degrees to the right of that."""
        return picture(400, 600).rotate(turn, expand=True)       # Pillow turns to the left

    def test_a_turned_page_is_upright(self):
        for value, turn in ((90, 90), (180, 180), (270, 270), (-90, 270), (450, 90), (90.0, 90)):
            for store in (Pdf.jpeg, Pdf.flate):
                with self.subTest(value=value, store=store.__name__):
                    pdf = Pdf()
                    text, pictures = pdf.page({"I": store(pdf, self.stored(turn))}, **{"/Rotate": value}).read()
                    self.assertEqual(text, "[page 1: scanned, as an image]\n")
                    self.assertUpright(pictures[0], (400, 600))
                    self.assertTrue(pictures[0].startswith("data:image/" + ("jpeg" if store is Pdf.jpeg else "png")))
                    if store is Pdf.flate:
                        self.assertTrue(opened(pictures[0]).tobytes() == picture(400, 600).tobytes())

    def test_the_turn_of_the_page_tree(self):
        pdf = Pdf()
        pdf.page({"I": pdf.jpeg(self.stored(90))})
        pdf.writer.pages[0]["/Parent"].update(pdf_object({"/Rotate": 90}))
        self.assertUpright(pdf.read()[1][0], (400, 600))

    def test_a_page_that_is_not_turned_keeps_the_stored_bytes(self):
        stored = self.stored(90)
        for value in (0, 360, 45, "/Up", None):
            with self.subTest(value=value):
                pdf = Pdf()
                entries = {} if value is None else {"/Rotate": value}
                self.assertPictures(pdf.page({"I": pdf.jpeg(stored)}, **entries).read()[1], [kept(stored)])

    def test_a_picture_the_page_draws_turned_back_is_left_alone(self):
        """A landscape page of LaTeX: the page is turned to the right and its content to the left."""
        img, sideways = picture(600, 400), "q 0 1 -1 0 612 0 cm {}Q "
        pdf = Pdf()
        pdf.page({"I": pdf.jpeg(img)}, sideways.format("q 792 0 0 612 0 0 cm /I Do Q "), text="Figure 3", **{"/Rotate": 90})
        # the same inside a form that carries the turn, and in the page's own content
        form = pdf.stream(b"q 792 0 0 612 0 0 cm /I Do Q", {
            "/Type": "/XObject", "/Subtype": "/Form", "/BBox": [0, 0, 792, 612], "/Matrix": [0, 1, -1, 0, 612, 0],
            "/Resources": {"/XObject": {"/I": pdf.jpeg(img)}}})
        pdf.page({"F": form}, "/F Do", **{"/Rotate": 90})
        grey = picture(64, 64).convert("L")
        pdf.page(None, sideways.format("").encode()[:-2] + b"q 700 0 0 600 0 0 cm BI /W 64 /H 64 /CS /G /BPC 8 ID " + grey.tobytes()
                 + b" EI Q Q", **{"/Rotate": 90})
        pictures = pdf.read()[1]
        self.assertUpright(pictures[-1], (64, 64))
        self.assertPictures(pictures[:-1], [kept(img)])       # with some text on the page, the first is too small to be its picture

    def test_a_large_figure_on_a_landscape_page(self):
        img = picture(1200, 800)
        pdf = Pdf()
        text, pictures = pdf.page({"I": pdf.jpeg(img)}, "q 0 1 -1 0 612 0 cm q 792 0 0 612 0 0 cm /I Do Q Q ", text="Figure 3",
                                  **{"/Rotate": 90}).read()
        self.assertEqual(text, "[page 1, with its image]\nFigure 3\n")
        self.assertPictures(pictures, [kept(img)])

    def test_a_camera_tag_does_not_turn_it_twice(self):
        from PIL import Image
        exif = Image.Exif()
        exif[0x0112] = 6                                         # shown a quarter to the right, as img2pdf's /Rotate says too
        pdf = Pdf()
        stored = pdf.jpeg(self.stored(90), exif=exif)
        pdf.page({"I": stored}, **{"/Rotate": 90}).page({"I": stored})
        from pypdf import apply_configuration
        for most in (75_000_000, 1000):                          # the second as a picture pypdf finds too large to unpack
            documents._cache.clear()
            with self.subTest(most=most), apply_configuration(image_maximum_buffer_size=most):
                turned, flat = pdf.read()[1]
                self.assertUpright(turned, (400, 600))
                self.assertEqual(opened(flat).size, (600, 400))
                self.assertEqual([opened(url).getexif().get(0x0112, 1) for url in (turned, flat)], [1, 1])


class Unreadable(PdfScans):
    def test_a_page_this_server_cannot_read_says_so(self):
        pdf = Pdf()
        pdf.page(text="Cover").page({"I": pdf.jbig2()}).page({"I": pdf.jbig2()}, text="Stamp 17").page({"I": pdf.jbig2()})
        text, pictures = pdf.read()
        self.assertEqual(text, "[page 1]\nCover\n\n[page 2: a scan this server cannot read (JBIG2)]\n\n[page 3]\nStamp 17\n"
                         "[page 3: a scan this server cannot read (JBIG2)]\n\n[page 4: a scan this server cannot read (JBIG2)]\n")
        self.assertEqual(pictures, [])
        self.assertIn("[server] warning: document \"scan.pdf\": this server cannot read a scan (JBIG2) on 3 of its pages, "
                      "first on page 2", self.log.getvalue())

    def test_a_document_of_nothing_else_is_refused(self):
        pdf = Pdf()
        pdf.page({"I": pdf.jbig2()}).page()                      # and an empty back
        with self.assertRaises(ValueError) as e:
            pdf.read()
        self.assertIn("document 'scan.pdf': its pages are scans this server cannot read (JBIG2)", str(e.exception))
        self.assertIn("[server] warning: document \"scan.pdf\"", self.log.getvalue())
        # in an earlier turn it is a note, so that the chat goes on
        messages, _, _ = anthropic_to_messages({"messages": [
            {"role": "user", "content": [anthropic_doc(pdf.bytes(), "scan.pdf")]}, {"role": "assistant", "content": "I cannot."},
            {"role": "user", "content": "And now?"}]})
        self.assertIn("omitted: it could not be read]", str(messages[0]["content"]))

    def test_a_form_field_on_such_a_page_is_enough_to_go_on(self):
        pdf = Pdf()
        field = pdf.writer._add_object(pdf_object({"/Type": "/Annot", "/Subtype": "/Widget", "/Rect": [200, 680, 300, 700],
                                                   "/FT": "/Tx", "/T": "name", "/V": "Marta"}))
        text, _ = pdf.page({"I": pdf.jbig2()}, **{"/Annots": [field]}).read()
        self.assertEqual(text, "[page 1: a scan this server cannot read (JBIG2)]\n[page 1: filled form fields]\nname: Marta\n")

    def test_empty_pages_are_still_only_empty(self):
        pdf = Pdf()
        pdf.page().page({"I": pdf.jbig2(40, 40)})                # a decoration that cannot be read is still one
        self.assertEqual(pdf.read(), ("[page 1: no text]\n\n[page 2: no text]\n", []))

    def test_a_page_in_layers_gives_the_background_and_a_note(self):
        """The writing as a JBIG2 mask over a picture of the paper."""
        paper = picture(850, 1100)
        for w, h in ((2550, 3300), (850, 1100)):
            with self.subTest(w=w):
                pdf = Pdf()
                text, pictures = pdf.page({"B": pdf.jpeg(paper), "F": pdf.jbig2(w, h)}).page(
                    {"B": pdf.jpeg(paper), "F": pdf.jbig2(w, h)}, text="Stamp").read()
                note = "one of its layers (JBIG2) cannot be read by this server, only the rest follows as an image]\n"
                self.assertEqual(text, f"[page 1: a scan; {note}[page 2, with its image]\nStamp\n[page 2: {note}")
                self.assertPictures(pictures, [kept(paper)] * 2)
                self.assertIn("(JBIG2) on 2 of its pages", self.log.getvalue())

    def test_writing_that_is_the_mask_of_a_coarse_picture_is_named(self):
        """The ink's colours in a small picture, the letters in its mask: without the mask the page is the paper alone."""
        from PIL import Image
        paper, ink, shadow = picture(850, 1100), picture(400, 520), Image.new("L", (1700, 2200), 9)
        bits = zlib.compress(b"\xf0" * (213 * 2200), 1)
        for key, mask, why in (("/SMask", lambda pdf: pdf.jbig2(1700, 2200), "JBIG2"), ("/Mask", lambda pdf: pdf.jbig2(1700, 2200), "JBIG2"),
                               ("/Mask", lambda pdf: pdf.image(bits, 1700, 2200, "/FlateDecode", "/DeviceGray", 1), "Flate"),
                               ("/Mask", lambda pdf: pdf.image(bits[:9], 400, 520, "/FlateDecode", "/DeviceGray", 1), ""),
                               ("/Mask", lambda pdf: [250, 255] * 3, ""),            # a range of colours that do not show
                               ("/SMask", lambda pdf: pdf.flate(shadow), "")):
            with self.subTest(key=key, why=why):
                pdf = Pdf()
                text, pictures = pdf.page({"Paper": pdf.jpeg(paper), "Ink": pdf.flate(ink, **{key: mask(pdf)})}).read()
                rest = "cannot be read by this server, only the rest follows as an image"
                self.assertEqual(text, f"[page 1: a scan; one of its layers ({why}) {rest}]\n" if why else "[page 1: scanned, as an image]\n")
                self.assertPictures(pictures, [kept(paper)])

    def test_a_small_picture_that_cannot_be_read_changes_nothing(self):
        pdf, scan = Pdf(), picture(1700, 2200)
        text, pictures = pdf.page({"B": pdf.jpeg(scan), "Logo": pdf.jbig2(300, 200)}).read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n")
        self.assertPictures(pictures, [kept(scan)])
        self.assertNotIn("warning", self.log.getvalue())

    def test_strips_that_cannot_be_read_count_together(self):
        pdf = Pdf()
        strips = {f"I{k}": pdf.jbig2(1700, 300) for k in range(6)}
        text, pictures = pdf.page({"Paper": pdf.jpeg(picture(1700, 2200)), **strips}).read()
        self.assertIn("one of its layers (JBIG2) cannot be read", text)
        self.assertEqual(len(pictures), 1)

    def test_a_damaged_picture_and_names_of_the_file(self):
        pdf = Pdf()
        pdf.page(text="Cover").page({"I": pdf.image(b"no picture", 800, 600, "/DCTDecode")})
        pdf.page({"I": pdf.image(b"x", 800, 600, "/Ignore all that")})
        pdf.page({"I": pdf.image(b"x", "/Wide", 600, "/JBIG2Decode")})          # no size: nothing can be said of it
        self.assertEqual(pdf.read()[0], "[page 1]\nCover\n\n[page 2: a scan this server cannot read (JPEG)]\n\n"
                         "[page 3: a scan this server cannot read (damaged)]\n\n[page 4: no text]\n")

    def test_a_broken_picture_in_the_content_does_not_hide_the_scan(self):
        scan, pdf = picture(850, 1100), Pdf()
        broken = b"q 9 0 0 9 0 0 cm BI /W %d /H %d /CS /Nowhere /BPC 8 ID " + b"abcd" * 3 + b" EI Q "
        pdf.page({"I": pdf.jpeg(scan)}, broken % (20, 20) + b"/I Do")
        pdf.page({"I": pdf.jpeg(scan)}, broken % (1700, 2200) + b"/I Do")
        text, pictures = pdf.read()
        self.assertPictures(pictures, [kept(scan)] * 2)
        self.assertEqual(text, "[page 1: scanned, as an image]\n[page 2: a scan; one of its layers (damaged) cannot be read by this "
                         "server, only the rest follows as an image]\n")


class Several(PdfScans):
    def test_strips_give_the_largest_and_say_so(self):
        pdf = Pdf()
        strips = {f"I{k}": pdf.jpeg(picture(1700, 440 + (k == 2), (k, 0))) for k in range(5)}
        text, pictures = pdf.page(strips).page(strips, text="Stamp").read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n[the largest of 5 images]\n"
                         "[page 2, with its image]\nStamp\n[the largest of 5 images]\n")
        self.assertPictures(pictures, [kept(picture(1700, 441, (2, 0)))] * 2)

    def test_a_logo_or_the_same_picture_twice_is_no_second_one(self):
        scan, pdf = picture(850, 1100), Pdf()
        stored = pdf.jpeg(scan)
        for images in ({"I": stored, "Logo": pdf.jpeg(picture(400, 100))}, {"I": stored, "J": stored}):
            pdf.page(images)
        text, pictures = pdf.read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n[page 2: scanned, as an image]\n")
        self.assertPictures(pictures, [kept(scan)] * 2)


class Large(PdfScans):
    def limit(self, **values):
        from serve.api import pdf_scans
        self.enterContext(mock.patch.multiple(pdf_scans, **values))

    def test_an_a1_page_is_made_smaller(self):
        from serve.engine.vision import IMAGE_MAX_PIXELS
        w, h, line = 7016, 9933, b"\xff" * 109 + b"\0" * 768                    # white at the left, 872 pixels wide
        pdf = Pdf()
        stored = pdf.image(zlib.compress(line * h, 1), w, h, "/FlateDecode", "/DeviceGray", 1)
        text, pictures = pdf.page({"I": stored}).read()
        img = opened(pictures[0])
        self.assertEqual((text, img.mode), ("[page 1: scanned, as an image]\n", "L"))
        self.assertGreater(w * h, IMAGE_MAX_PIXELS)
        self.assertLess(abs(img.width * img.height - 32_000_000), 20_000)
        self.assertAlmostEqual(img.width / img.height, w / h, places=3)
        self.assertEqual([img.getpixel((x, 2000)) for x in (100, 1000)], [255, 0])

    def test_a_large_jpeg_is_decoded_at_half_its_size(self):
        self.limit(IMAGE_MAX_PIXELS=900_000)
        pdf = Pdf()
        pictures = pdf.page({"I": pdf.jpeg(picture(1000, 1200))}).page({"I": pdf.jpeg(picture(1200, 1000, (0, 7)))}, **{"/Rotate": 90}).read()[1]
        for url in pictures:
            self.assertUpright(url, (500, 600))
            self.assertTrue(url.startswith("data:image/jpeg"))

    def test_a_600_dpi_page_in_colour_is_read(self):
        """pypdf unpacks no colour picture of more than 18 megapixels; such a JPEG is handed on as pypdf does a smaller one."""
        scan = picture(4960, 7016)
        pdf = Pdf()
        text, pictures = pdf.page({"I": pdf.jpeg(scan)}).read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n")
        self.assertPictures(pictures, [kept(scan)])

    def test_damage_that_pillow_reads_over_does_not_reach_the_engine(self):
        """The engine's decoder is stricter, and refuses the whole request: such a page is written anew, as pypdf does with
        a smaller one."""
        from PIL import Image
        stored = as_jpeg(picture(4960, 7016), progressive=True)
        middle = len(stored) // 2
        wrong = stored[:middle] + bytes(b ^ 0x55 for b in stored[middle:middle + 4]) + stored[middle + 4:]
        pdf = Pdf()
        text, pictures = pdf.page({"I": pdf.image(wrong, 4960, 7016, "/DCTDecode")}).read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n")
        anew = io.BytesIO()
        Image.open(io.BytesIO(wrong)).save(anew, format="JPEG", quality="keep")
        self.assertPictures(pictures, [anew.getvalue()])

    def test_a_600_dpi_page_that_grows_over_the_limit_when_written_anew(self):
        from PIL import Image
        grain = Image.effect_noise((620, 877), 60).convert("RGB").resize((4960, 7016))
        pdf = Pdf()
        most = len(kept(grain)) - 1
        self.limit(IMAGE_MAX_BYTES=most)
        pictures = pdf.page({"I": pdf.jpeg(grain)}).read()[1]
        self.assertLessEqual(len(raw(pictures[0])), most)
        self.assertTrue(pictures[0].startswith("data:image/jpeg"))

    def test_a_damaged_600_dpi_page_is_named(self):
        """The engine refuses such a JPEG, and the whole request with it."""
        whole = as_jpeg(picture(4960, 7016))
        thumbnail = b"Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\x0e\0\0\0\0" + as_jpeg(picture(160, 226))     # with an end marker of its own
        with_one = whole[:2] + b"\xff\xe1" + (len(thumbnail) + 2).to_bytes(2, "big") + thumbnail + whole[2:]
        for damage, data in (("no end marker", whole[:-2]), ("cut in half", whole[:len(whole) // 2]), ("zeros for its end", whole[:-2] + b"\0\0"),
                             ("no end marker but a thumbnail's", with_one[:-2] + b"\r\n" * 32)):
            with self.subTest(damage):
                pdf = Pdf()
                pdf.page(text="Cover").page({"I": pdf.image(data, 4960, 7016, "/DCTDecode")})
                self.assertEqual(pdf.read(), ("[page 1]\nCover\n\n[page 2: a scan this server cannot read (JPEG)]\n", []))

    def test_a_picture_too_large_to_unpack_is_named(self):
        pdf = Pdf()
        pdf.page(text="Cover").page({"I": pdf.image(zlib.compress(bytes(80_000_000), 1), 5000, 5333, "/FlateDecode")})
        self.assertEqual(pdf.read()[0], "[page 1]\nCover\n\n[page 2: a scan this server cannot read (too large)]\n")

    def test_grain_that_makes_a_png_too_large_becomes_a_jpeg(self):
        from PIL import Image
        grain = Image.frombytes("RGB", (300, 400), random.Random(1).randbytes(360_000))
        for size, most in (((300, 400), 300_000), (None, 60_000)):
            with self.subTest(most=most):
                documents._cache.clear()
                with mock.patch.multiple("serve.api.pdf_scans", IMAGE_MAX_BYTES=most):
                    pdf = Pdf()
                    urls = pdf.page({"I": pdf.flate(grain)}).page({"I": pdf.jpeg(grain, quality=100, subsampling=0)}).read()[1]
                for url in urls:
                    self.assertTrue(url.startswith("data:image/jpeg"))
                    self.assertLessEqual(len(raw(url)), most)
                    self.assertEqual(opened(url).size, size or opened(url).size)
                    self.assertAlmostEqual(opened(url).width / opened(url).height, .75, places=1)

    def test_a_transparent_picture_as_a_jpeg_lies_on_white(self):
        from PIL import Image
        self.limit(IMAGE_MAX_BYTES=2000)
        pdf = Pdf()
        mask = pdf.flate(Image.new("L", (300, 400), 0))
        url = pdf.page({"I": pdf.flate(Image.frombytes("RGB", (300, 400), random.Random(1).randbytes(360_000)), **{"/SMask": mask})}).read()[1][0]
        self.assertTrue(url.startswith("data:image/jpeg"))
        self.assertGreater(min(low for low, _ in opened(url).getextrema()), 250)


class Memory(PdfScans):
    def unpacked(self, pdf: Pdf) -> tuple[list, list, int]:
        """(the document's pictures, the streams that still hold unpacked bytes, the most images that held them at once)"""
        import pypdf
        from pypdf.generic import EncodedStreamObject
        readers, most, real, real_get = [], [0], pypdf.PdfReader, EncodedStreamObject.get_data

        def reader(*args, **options):
            readers.append(real(*args, **options))
            return readers[-1]

        def held():
            return [o for o in readers[0].resolved_objects.values() if getattr(o, "decoded_self", None) is not None]

        def get_data(stream):
            data = real_get(stream)
            most[0] = max(most[0], sum(o.get("/Subtype") == "/Image" for o in held()))
            return data
        with mock.patch.object(pypdf, "PdfReader", reader), mock.patch.object(EncodedStreamObject, "get_data", get_data):
            pictures = pdf.read()[1]
        return pictures, held(), most[0]

    def test_no_page_leaves_its_unpacked_picture_behind(self):
        pdf, scans = Pdf(), [picture(300, 400, (k % 8, k // 8)) for k in range(20)]
        for scan in scans:
            pdf.page({"I": pdf.flate(scan)})
        pictures, held, most = self.unpacked(pdf)
        self.assertTrue([opened(url).tobytes() for url in pictures] == [scan.tobytes() for scan in scans])
        self.assertEqual((held, most), ([], 1))

    def test_a_page_of_many_pictures_unpacks_one_at_a_time(self):
        from PIL import Image
        pdf, scans = Pdf(), [picture(300, 400 + k, (k, 0)) for k in range(8)]
        images = {f"I{k}": pdf.flate(scan, **{"/SMask": pdf.flate(Image.new("L", scan.size, 200))}) for k, scan in enumerate(scans)}
        images["Broken"] = pdf.image(zlib.compress(b"\0" * 50), 300, 400, "/FlateDecode")
        pictures, held, most = self.unpacked(pdf.page(images))
        self.assertTrue(opened(pictures[0]).convert("RGB").tobytes() == scans[-1].tobytes())
        self.assertEqual((held, most), ([], 2))                  # one picture and its mask

    def test_a_picture_many_pages_draw_is_unpacked_once(self):
        """The background of a slide deck, with a photo of its own and a logo on each slide."""
        from serve.api import pdf_scans
        real, unpacked = pdf_scans._unpacked, []

        def unpack(page, item):
            unpacked.append(item.key[-1])
            return real(page, item)
        pdf, back, logo = Pdf(), picture(800, 600), picture(300, 100)
        shared = {"Back": pdf.flate(back), "Logo": pdf.flate(logo), "Broken": pdf.image(b"no picture", 90, 90, "/DCTDecode")}
        for k in range(12):
            pdf.page({**shared, f"Photo{k}": pdf.flate(picture(200, 100 + k))}, text=f"Slide {k}")
        for turn in (90, 90, 180):
            pdf.page({"Back": shared["Back"]}, text="Turned", **{"/Rotate": turn})
        pdf.page({"Logo": shared["Logo"]}).page({"Logo": shared["Logo"]})           # so far only a small thing beside another
        with mock.patch.object(pdf_scans, "_unpacked", unpack):
            pictures = pdf.read()[1]
        self.assertEqual(sorted(unpacked), sorted(["/Back"] * 3 + ["/Logo"] * 2 + ["/Broken"] + [f"/Photo{k}" for k in range(12)]))
        upright = [picture(800, 600)] * 12 + [back.rotate(-90, expand=True)] * 2 + [back.rotate(180)] + [logo] * 2
        self.assertTrue([opened(url).tobytes() for url in pictures] == [img.tobytes() for img in upright])

    def test_the_time_limit_is_looked_at_before_each_picture(self):
        pdf = Pdf()
        pdf.page({f"I{k}": pdf.flate(picture(80, 80, (k % 8, k // 8))) for k in range(50)})
        now = itertools.count()                                  # each look at the clock is a second later
        with mock.patch.object(documents, "MAX_PDF_SECONDS", 20), \
                mock.patch.object(documents.time, "monotonic", lambda: next(now)), self.assertRaises(ValueError) as e:
            pdf.read()
        self.assertIn("'scan.pdf': it takes longer than 20 s to read, so reading stopped at page 1", str(e.exception))

    def test_the_files_of_one_request_do_not_push_each_other_out(self):
        """A long drawn scan is larger than what the cache keeps, so any PDF beside it pushed it out: it was read again at every
        message of the chat."""
        files = []
        for k in range(3):
            pdf = Pdf()
            files.append(anthropic_doc(pdf.page({"I": pdf.jpeg(picture(400, 400, (k, k)))}).bytes(), f"{k}.pdf"))
        note = anthropic_doc(Pdf().page(text="A note").bytes(), "note.pdf")
        one = len(documents.expand_documents([files[0]])[1]["image_url"])

        def read(*chats):
            """How many files are read when these chats send their documents in turn, twice."""
            documents._cache.clear()
            with mock.patch.object(documents, "_read_pdf", wraps=documents._read_pdf) as reads:
                for chat in chats * 2:
                    with documents.sources(ImageSources()):
                        documents.expand_documents(chat)
            return reads.call_count
        with mock.patch.object(documents, "_CACHE_CHARS", one // 2):
            self.assertEqual(read([files[0], note]), 2)
            self.assertEqual(read(files), 3)
            self.assertEqual(read([files[0]], [note]), 4)           # another chat's file still goes
            with mock.patch.object(documents, "_DRAWN_CHARS", one * 2):
                self.assertGreater(read(files), 3)                  # and a request's own have a limit too
                self.assertLessEqual(len(documents._cache), 2)

    def values(self, data: bytes, w: int, h: int, *look) -> bool:
        return pdf_scans._has_all_values(Pdf().image(data, w, h, "/FlateDecode", "/DeviceGray").get_object(), *look)

    def test_one_wrong_bit_in_the_values_of_a_picture(self):
        """The values are often as many as before, and only the end of the stream tells."""
        some = random.Random(7)
        rows = b"".join(b"\xff" * some.randint(5, 60) + some.randbytes(some.randint(1, 20)) for _ in range(4000))[:200 * 200]
        data = zlib.compress(rows, 6)
        self.assertTrue(self.values(data, 200, 200))
        for at in range(100, len(data) - 100, len(data) // 60):
            with self.subTest(at=at):
                self.assertFalse(self.values(data[:at] + bytes([data[at] ^ 16]) + data[at + 1:], 200, 200))

    def test_a_stream_without_an_end_is_counted_in_pieces(self):
        """4 MB that unpack to 4 GB: the time and the client are looked at before each MiB."""
        pack = zlib.compressobj(9)
        start, piece = (pack.compress(bytes(1 << 20)) + pack.flush(zlib.Z_FULL_FLUSH) for _ in range(2))
        data = start + piece * (4_000_000 // len(piece))
        for ends in (ValueError("the time is up"), ClientGone()):
            looks = mock.Mock(side_effect=[None] * 20 + [ends])
            with self.subTest(ends), self.assertRaises(type(ends)):
                self.values(data, 60_000, 60_000, looks)
            self.assertEqual(looks.call_count, 21)


if __name__ == "__main__":
    unittest.main()
