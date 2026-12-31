"""Pictures of a PDF page that pypdf hands on without their colours, and the masks they are seen through."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import threading
import time
import unittest
import zlib
from unittest import mock

from pypdf.generic import ByteStringObject

from serve.api import documents, pdf_draw, pdf_scans
from serve.engine.beat import Beat, Wait
from serve.engine.errors import ClientGone
from serve.engine.image_source import ImageRefused, ImageSources, load_image
from serve.frontend import anthropic_to_messages, openai_to_messages
from serve.handler import serve
from serve.tests import test_encode_groups, test_pdf_draw
from serve.tests.test_documents import FormPdf, anthropic_doc
from serve.tests.test_earlier_media import document_part
from serve.tests.test_pdf_draw import A4, LINES, Drawing, jbig2
from serve.tests.test_pdf_scans import RED, Pdf, as_jpeg, opened, picture


class Values(Drawing):
    def test_values_without_their_colours_behind_a_soft_mask_or_in_the_content(self):
        """The same fault where the finished picture does not show it, or has no object of its own: black all over."""
        from PIL import Image
        w, h = 160, 200
        ramp, full = [x * 255 // (w - 1) for x in range(w)], zlib.compress(b"\xff" * w * h)

        def gray(bits: int) -> bytes:
            if bits == 16:
                return bytes(v for x in ramp for v in (x, x)) * h
            each = 8 // bits
            return bytes(sum(ramp[x + k] >> (8 - bits) << (8 - bits * (k + 1)) for k in range(each)) for x in range(0, w, each)) * h
        lab = ["/Lab", {"/WhitePoint": [0.95, 1, 1.09], "/Range": [-128, 127, -128, 127]}]
        ink = {"/FunctionType": 2, "/Domain": [0, 1], "/C0": [0, 0, 0], "/C1": [100, 0, 0], "/N": 1}
        named = {f"gray of {bits} bits": ("/FlateDecode", "/DeviceGray", bits, zlib.compress(gray(bits))) for bits in (2, 4, 16)}
        named["Lab"] = ("/FlateDecode", lab, 8, zlib.compress(b"".join(bytes((v, 128, 128)) for v in ramp) * h))
        named["an ink given in Lab"] = ("/FlateDecode", ["/Separation", "/Spot", lab, ink], 8, zlib.compress(gray(8)))
        named["gray of 4 bits as text"] = ("/ASCIIHexDecode", "/DeviceGray", 4, gray(4).hex().encode() + b">")
        steps, black = bytes(x >> 4 for x in ramp) * h, {**ink, "/C0": [1, 1, 1], "/C1": [0, 0, 0]}      # a palette of 16, its numbers in 8 bits
        runs = b"".join(b"\x4f" + steps[k:k + 80] for k in range(0, len(steps), 80)) + b"\x80"
        for name, kind, data, base, table in (
                ("one ink", "/FlateDecode", zlib.compress(steps), ["/Separation", "/Spot", "/DeviceRGB", black], [255 - 17 * k for k in range(16)]),
                ("one ink, runs", "/RunLengthDecode", runs, ["/Separation", "/Spot", "/DeviceRGB", black], [255 - 17 * k for k in range(16)]),
                ("inks", "/FlateDecode", zlib.compress(steps), ["/DeviceN", ["/Spot"], "/DeviceRGB", black], [255 - 17 * k for k in range(16)]),
                ("Lab", "/FlateDecode", zlib.compress(steps), lab, [v for k in range(16) for v in (17 * k, 128, 128)]),
                ("gray as text", "/ASCIIHexDecode", steps.hex().encode() + b">", "/DeviceGray", [17 * k for k in range(16)])):
            named[f"a palette of {name}"] = (kind, ["/Indexed", base, 15, ByteStringObject(bytes(table))], 8, data)
        written = {f"gray of {bits} bits in the content": f"/CS /G /BPC {bits} /F /AHx ID {gray(bits).hex()}>" for bits in (2, 4, 16)}
        for bits in (4, 8):
            colours = bytes(k * 255 // ((1 << bits) - 1) for k in range(1 << bits) for _ in range(3))
            written[f"a palette of {bits} bits in the content"] = \
                f"/CS [/I /RGB {(1 << bits) - 1} <{colours.hex()}>] /BPC {bits} /F /AHx ID {gray(bits).hex()}>"

        def seen(url: str) -> list:
            img = opened(url).convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("L")
            return [img.getpixel((img.width * k // 16, img.height // 2)) for k in (1, 8, 15)]
        pages = []
        for name, (kind, space, bits, data) in named.items():
            pages.append((name, pdf := Pdf()))
            pdf.page({"I": pdf.image(data, w, h, kind, space, bits, **{"/SMask": pdf.image(full, w, h, "/FlateDecode", "/DeviceGray")})})
        for name, entries in written.items():
            pages.append((name, Pdf().page(None, f"q 612 0 0 792 0 0 cm BI /W {w} /H {h} {entries} EI Q")))
        for name, pdf in pages:
            with self.subTest(name):
                text, pictures = pdf.read()
                self.assertEqual(text, "[page 1: scanned, as an image]\n")
                dark, middle, light = seen(pictures[0])
                self.assertTrue(dark < 50 and 70 < middle < 190 and light > 200, (dark, middle, light))
                self.assertRegex(self.without(pdf.page(text="Cover"))[0], "^.page 1: a scan this server cannot read")
        pdf = Pdf()                                         # those that pypdf reads stay
        mask = {"/SMask": pdf.image(full, w, h, "/FlateDecode", "/DeviceGray")}
        pdf.page({"I": pdf.image(zlib.compress(b"\x0f\xff" * (w * h * 3 // 4)), w, h, "/FlateDecode", "/DeviceRGB", 4, **mask)})
        colours = ["/Indexed", "/DeviceRGB", 15, pdf.stream(bytes(range(48)), {})]
        pdf.page({"I": pdf.image(zlib.compress(gray(4)), w, h, "/FlateDecode", colours, 4, **mask)})
        pdf.page(None, f"q 612 0 0 792 0 0 cm BI /W {w} /H {h} /CS /G /BPC 8 /F /AHx ID {gray(8).hex()}> EI Q")
        pdf.page(None, f"q 612 0 0 792 0 0 cm BI /W {w} /H {h} /CS [/I /RGB 15 <{bytes(range(48)).hex()}>] /BPC 4 /F [/AHx /Fl] ID "
                       f"{zlib.compress(gray(4)).hex()}> EI Q")
        started, now = len(self.started), pdf.read()
        self.assertEqual((len(self.started), len(now[1])), (started, 4))
        self.assertTrue(now == self.without(pdf))

    def test_a_palette_as_text(self):
        """As Pillow writes a picture with a palette into a PDF: black all over for pypdf. One that ends too early keeps its note."""
        rows = (b"\0" * 80 + b"\1" * 80) * 200
        colours, fine = ["/Indexed", "/DeviceRGB", 1, ByteStringObject(bytes((255, 255, 255, *RED)))], rows.replace(b"\0", b"\xff")
        for part, note in ((1, "[page 1: scanned, as an image]\n"), (2, "cannot be read by this server")):
            end = len(rows) // part
            for name, image in (("palette", lambda pdf: pdf.image(rows[:end].hex().encode() + b">", 160, 200, "/ASCIIHexDecode", colours)),
                                ("gray", lambda pdf: pdf.image(zlib.compress(fine[:end]).hex().encode() + b">", 320, 200,
                                                               ["/ASCIIHexDecode", "/FlateDecode"], "/DeviceGray", 4))):
                with self.subTest(name, part=part):
                    pdf = Pdf()
                    text, pictures = pdf.page({"I": image(pdf)}).read()
                    self.assertIn(note, text)
                    left, right = (opened(pictures[0]).convert("RGB").getpixel((x, 100)) for x in (300, 1200))
                    self.assertEqual((left, right[1] < 50), ((255, 255, 255), True))
        out = io.BytesIO()
        picture(850, 1100).quantize(16).save(out, format="PDF")
        items = documents.expand_documents([anthropic_doc(out.getvalue(), "scan.pdf")])
        self.assertIn("[page 1: scanned, as an image]", items[0]["text"])
        self.assertMarked(next(i["image_url"] for i in items if i["type"] == "image_url"))

    def test_a_large_scan_is_whole_or_not_whatever_its_size(self):
        """An A1 page in colour at 300 dpi, stored without loss, unpacks to 209 MB."""
        def scan(pdf: Pdf, mark: tuple = RED, rows: int = 9933):
            pack = zlib.compressobj(1)
            top, rest = bytes(mark) * 877 + b"\xff" * 3 * 6139, b"\xff" * 3 * 7016
            data = b"".join(pack.compress(top if y < 1242 else rest) for y in range(rows)) + pack.flush()
            return {"I": pdf.image(data, 7016, 9933, "/FlateDecode")}
        pdf = Pdf()
        text, pictures = pdf.page(scan(pdf)).page(scan(pdf, (255, 255, 255))).page(scan(pdf, rows=5000)).read()
        self.assertEqual(text, "[page 1: scanned, as an image]\n[page 2: no text]\n\n[page 3: a scan; one of its layers (too large) cannot "
                         "be read by this server, only the rest follows as an image]\n")
        self.assertMarked(pictures[0])
        self.assertEqual(len(pictures), 2)

    def test_a_client_that_leaves_while_a_picture_is_counted(self):
        pdf, left, counted = Pdf(), threading.Event(), pdf_scans._has_all_values
        pdf.page({"I": pdf.flate(picture(5000, 6000))})
        with mock.patch.object(pdf_scans, "_has_all_values", lambda *of: left.set() or counted(*of)), \
                Wait(lambda: left).as_current(), self.assertRaises(ClientGone):
            pdf.read()
        self.assertEqual(len(documents._cache), 0)

    def test_a_mask_is_looked_through_once_for_the_file(self):
        """600 pages with one picture whose mask unpacks to 70 MB, a file of 0.3 MiB, took minutes. Pictures may share one too."""
        pdf, scan, hides = Pdf(), as_jpeg(picture(850, 1100)), pdf_scans._hides
        large = self.mask(pdf, zlib.compress(bytes(20_000_000)), 850, 1100)
        broken = self.mask(pdf, jbig2(picture(850, 1100)), 850, 1100, "/JBIG2Decode")      # for pypdf
        soft = pdf.image(zlib.compress(b"\xff" * 10_000), 100, 100, "/FlateDecode", "/DeviceGray")
        for entries in ({"/Mask": large}, {"/Mask": large, "/SMask": soft}, {"/Mask": broken}):
            shared = pdf.image(scan, 850, 1100, "/DCTDecode", **entries)
            for _ in range(3):
                pdf.page({"I": shared}).page({"I": pdf.image(scan, 850, 1100, "/DCTDecode", **entries)})
        looked = []
        with mock.patch.object(pdf_scans, "_hides", lambda mask, *of: looked.append(mask) or hides(mask, *of)):
            text, pictures = pdf.read()
        self.assertEqual((text.count("scanned, as an image]"), len(pictures)), (18, 18))
        self.assertEqual([opened(url).size for url in pictures], [(850, 1100)] * 12 + [A4] * 6)
        self.assertEqual(len(looked), 3)

    def test_only_the_bytes_of_a_masks_own_rows_count(self):
        pdf = Pdf()
        mask = self.mask(pdf, zlib.compress(bytes(107 * 1100) + b"\xff" * 5000), 850, 1100)
        pdf.page({"I": pdf.jpeg(picture(850, 1100))})
        pdf.page({"I": pdf.image(as_jpeg(picture(850, 1100)), 850, 1100, "/DCTDecode", **{"/Mask": mask})})
        self.assertEqual([opened(url).size for url in pdf.read()[1]], [(850, 1100)] * 2)
        self.assertEqual(self.started, [])

    def test_a_scan_behind_a_link_that_is_asked_again_is_drawn_for_the_user(self):
        """A link of the last turn that is remembered as dead is read once all messages are: a system message that was read
        last, itself with a file, has no page drawn, and must not decide so for the user's."""
        pdf, out, dead = Pdf(), io.BytesIO(), ImageRefused("it did not answer", "x")
        pdf.page({"I": pdf.image(jbig2(picture(850, 1100)), 850, 1100, "/JBIG2Decode", "/DeviceGray", 1)}).writer.write(out)
        dead.remembered = True
        ask = {"type": "text", "text": "What is on it?"}
        rules = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "Answer briefly."}}
        for turned, api in ((anthropic_to_messages, "anthropic"), (openai_to_messages, "openai")):
            for last in ([], [{"role": "system", "content": "Tokens left: 900"}], [{"role": "system", "content": [rules]}]):
                with self.subTest(api=api, last=last), mock.patch.object(documents, "remembered", lambda *of: dead), \
                        mock.patch.object(documents, "load_image", lambda *of: out.getvalue()), documents.sources(ImageSources()):
                    user = {"role": "user", "content": [document_part(api, "https://example.com/scan.pdf"), ask]}
                    messages = turned({"model": "m", "max_tokens": 9, "messages": [user, *last]}, late_system=True)[0]
                    said = [i for m in messages if m["role"] == "user" for i in m["content"]]
                    self.assertIn("[page 1: scanned, as an image]", "".join(i.get("text", "") for i in said))
                    self.assertEqual([i["type"] for i in said].count("image"), 1)

    def test_a_client_that_leaves_among_the_fields_of_a_form_leaves_no_half_form(self):
        """The look at the client stands where a damaged field is left out: the rest of the fields went, and the file was kept so."""
        pdf = FormPdf()
        for k in range(6):
            pdf.widget(700 - 30 * k, **{"/FT": "/Tx", "/T": f"field{k}", "/V": f"value {k}"})
        left, real, seen = threading.Event(), documents._field_value, []

        def value(*a):
            seen.append(a)
            if len(seen) == 3:
                left.set()
            return real(*a)
        with mock.patch.object(documents, "_field_value", value), Wait(lambda: left).as_current(), self.assertRaises(ClientGone):
            pdf.read()
        self.assertEqual((len(seen), len(documents._cache)), (3, 0))
        self.assertEqual(pdf.read().count(": value "), 6)

    def test_a_drawn_scan_outlasts_the_files_of_other_chats(self):
        """A long drawn scan is larger than what the cache keeps, and drawing it again takes seconds: chats used in turn with it lose
        their own files first, which are read again in no time."""
        scans, notes = [], [anthropic_doc(Pdf().page(text=f"Note {k}").bytes(), f"{k}.pdf") for k in range(2)]
        for k in range(2):
            pdf = Pdf()
            scan = pdf.image(jbig2(picture(850, 1100, (k, k))), 850, 1100, "/JBIG2Decode", "/DeviceGray", 1)
            scans.append(anthropic_doc(pdf.page({"I": scan}).bytes(), f"scan{k}.pdf"))
        one = max(len(documents.expand_documents([scan])[1]["image_url"]) for scan in scans)
        for chats, limit, drawn in (([scans[0], *notes], 4 * one, 1), (scans, 4 * one, 2), ([*scans, notes[0]], 4 * one, 2),
                                    (scans, one, 6)):           # they have a limit too: here none fits beside another
            with self.subTest(chats=len(chats), limit=limit // one), mock.patch.object(documents, "_CACHE_CHARS", one // 2), \
                    mock.patch.object(documents, "_DRAWN_CHARS", limit):
                documents._cache.clear()
                self.started.clear()
                for chat in chats * 3:
                    with documents.sources(ImageSources()):
                        documents.expand_documents([chat])
                self.assertEqual(len(self.started), drawn)

    def test_a_stream_hears_something_while_its_pages_are_read_and_drawn(self):
        """A hundred drawn pages take twenty seconds, and proxies drop a stream that is quiet for longer than fifteen."""
        drawn, text = Pdf(), Pdf()
        for k in range(3):
            drawn.page({"I": drawn.image(jbig2(picture(850, 1100, (k, k))), 850, 1100, "/JBIG2Decode", "/DeviceGray", 1)})
            text.page(text=f"Page {k}")
        page, take = pdf_draw.Drawer._page, documents._Room.take

        def slow(real):
            return lambda *a: time.sleep(0.4) or real(*a)

        def taken(timeout):
            return time.sleep(0.2) or time.monotonic() > self.free
        cases = {"a page is drawn": (drawn, mock.patch.object(pdf_draw.Drawer, "_page", staticmethod(slow(page)))),
                 "a page is read": (text, mock.patch.object(documents._Room, "take", slow(take))),
                 "others are read": (text, mock.patch.object(documents, "_parses", mock.Mock(acquire=taken))),
                 "others are drawn": (drawn, mock.patch.object(pdf_draw, "_places", mock.Mock(acquire=taken)))}
        for name, (pdf, slowly) in cases.items():
            for stays in (True, False):
                documents._cache.clear()
                self.free, left, said = time.monotonic() + 1, threading.Event(), []
                wait = Wait(lambda: left, Beat(), lambda: said.append(1) or (stays or left.set()))
                with self.subTest(name, stays=stays), slowly, mock.patch.object(Wait, "EVERY_S", 0.3), wait.as_current(), \
                        (contextlib.nullcontext() if stays else self.assertRaises(ClientGone)):
                    pdf.read()
                self.assertTrue(said, (name, stays))


class BeforeTheLoad(Drawing):
    def test_the_first_message_draws_what_the_later_ones_draw(self):
        """A model without max-context in its settings that its first message loads: nobody has said yet how long its context is, and the
        engine will take its own 8,192. Half of that is one page with Qwen4 and none with Muse."""
        ask, held = {"type": "text", "text": "What does it say?"}, test_encode_groups.Pictures()
        self.addCleanup(held.doCleanups)
        for model, rows, drawn in (("qwen4exp", 3969, 1), ("museglimmer", 4096, 0)):
            for pages in (1, 3):
                with self.subTest(model, pages=pages), mock.patch.object(test_encode_groups, "rows_of", lambda data: rows):
                    pdf = Pdf()
                    scan = pdf.image(jbig2(picture(850, 1100)), 850, 1100, "/JBIG2Decode", "/DeviceGray", 1)
                    for k in range(pages):
                        pdf.page({"I": scan}, text=f"Page {k + 1}")
                    service, dialect = held.service(0), test_pdf_draw.Share.service(self, model, 0).dialect
                    service.dialect.picture_rows, service.dialect.picture_cell = dialect.picture_rows, dialect.picture_cell
                    self.enterContext(mock.patch("serve.engine.vision.load_image", load_image))     # not the pictures of that test
                    engine = service.engine
                    engine.up, engine.alive = False, lambda: engine.up
                    engine.restart = lambda: vars(engine).update(up=True, max_context=8192, known_ctx=8192)
                    server = serve(service, port=0)
                    self.addCleanup(server.server_close)
                    self.addCleanup(server.shutdown)
                    prompts, turns = [], [{"role": "user", "content": [anthropic_doc(pdf.bytes(), "book.pdf"), ask]}]
                    for _ in range(2):
                        client = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=100)
                        self.addCleanup(client.close)
                        client.request("POST", "/v1/messages", json.dumps({"model": service.model, "max_tokens": 16, "messages": turns}),
                                       {"Content-Type": "application/json"})
                        reply = client.getresponse()
                        self.assertEqual(reply.status, 200, reply.read()[:300])
                        prompts.append(list(engine.last_prompt))
                        turns += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "And then?"}]
                    self.assertTrue(engine.up)
                    self.assertEqual([len(p) // rows for p in prompts], [drawn, drawn])
                    same = next((k for k, (a, b) in enumerate(zip(*prompts)) if a != b), len(prompts[0]))
                    self.assertGreater(same, len(prompts[0]) - 100)


class SecondTry(Drawing):
    """A file with a page that could not be drawn is read again a minute later, then after ten and a hundred."""
    child = test_pdf_draw.Contained.child
    PAGE = "    out.write(struct.pack('<IIQ', 64, 64, 0) + bytes(range(256)) * 48); out.flush()\n"
    ASKED = "pages({0})\nwhile True:\n    k, _ = ask()\n"

    def setUp(self):
        super().setUp()
        self.now = 1000.0
        self.enterContext(mock.patch.object(documents, "_now", lambda: self.now))
        self.enterContext(mock.patch.object(pdf_draw, "PAGE_SECONDS", 1))
        self.enterContext(mock.patch.object(pdf_draw, "START_SECONDS", 20))

    def drawing(self, count: int, fault: str = "") -> object:
        """A process that draws the pages of a file of `count`, but for its `fault`."""
        return self.child(self.ASKED.format(count) + (f"    {fault}\n" if fault else "") + self.PAGE)

    def at(self, later: float, pdf: Pdf, child, most: int | None = None) -> tuple[int, int]:
        """(processes started, pictures) of a request `later` seconds after the last one, which may have `most` pages drawn."""
        self.now += later
        before = len(self.started)
        with mock.patch.object(pdf_draw, "_CHILD", child), documents.sources(ImageSources(), None, most):
            self.pictures = pdf.read()[1]
        return len(self.started) - before, len(self.pictures)

    def test_a_worse_second_try_leaves_the_first_reading(self):
        lines, scans = Pdf(), Pdf()
        for _ in range(6):
            lines.page(None, LINES)
            scans.page({"I": scans.jbig2()})
        good, first = self.drawing(6), self.drawing(6, "if k == 2: os._exit(1)")
        hangs, hangs_later = self.child("pages(6); ask(); time.sleep(60)"), self.drawing(6, "if k == 1: time.sleep(60)")
        for name, pdf, worse in (("no picture", lines, hangs), ("fewer pictures", lines, hangs_later), ("it raises", scans, hangs)):
            for most in (None, 6, 4):                               # 4: the others are not drawn, and that reading has a place of its own
                with self.subTest(name, most=most):
                    documents._cache.clear()
                    drawn = most or 6
                    self.assertEqual(self.at(0, pdf, first, most), (2, drawn - 1))
                    self.assertEqual(self.at(61, pdf, worse, most), (1, drawn - 1))
                    self.assertEqual(self.at(500, pdf, worse, most), (0, drawn - 1))        # not at every message now
                    self.assertEqual(self.at(101, pdf, worse, most), (1, drawn - 1))
                    self.assertEqual(self.at(5999, pdf, worse, most), (0, drawn - 1))
                    self.assertEqual(self.at(2, pdf, good, most), (1, drawn))
                    self.assertEqual(self.at(1e6, pdf, worse, most), (0, drawn))
                    self.assertEqual(len(documents._cache), 1)

    def test_a_piece_of_a_page_is_no_drawing_of_it(self):
        """Undrawn, a scan in strips gives its largest strip: as many pictures as before, and less of the page."""
        pdf, scan = Pdf(), picture(1760, 2200)
        strips = {f"I{k}": pdf.jpeg(scan.crop((0, k * 440, 1760, (k + 1) * 440))) for k in range(5)}
        pdf.page(strips, "".join(f"q 612 0 0 158.4 0 {792 - 158.4 * (k + 1)} cm /I{k} Do Q " for k in range(5))).page(None, LINES)
        self.assertEqual(self.at(0, pdf, self.drawing(2, "if k == 1: os._exit(1)")), (1, 1))
        whole = self.pictures
        self.assertEqual(opened(whole[0]).size, (64, 64))
        self.assertEqual(self.at(61, pdf, self.child("pages(2); ask(); time.sleep(60)")), (1, 1))
        self.assertTrue(self.pictures == whole)

    def test_a_request_beside_it_that_reads_the_file_well_counts(self):
        """Two chats send the file when its time has come: the one that fails ends last."""
        pdf, real = Pdf(), documents._read_pdf
        for _ in range(3):
            pdf.page(None, LINES)
        good = self.drawing(3)
        self.assertEqual(self.at(0, pdf, self.drawing(3, "if k == 2: os._exit(1)")), (1, 2))

        def beside(*of):
            with mock.patch.object(documents, "_read_pdf", real):
                pdf.read()
            raise ValueError("it takes longer than 300 s to read")
        with mock.patch.object(documents, "_read_pdf", beside):
            self.assertEqual(self.at(61, pdf, good), (1, 3))
        self.assertEqual(self.at(1e6, pdf, good), (0, 3))

    def test_a_smaller_request_does_not_have_the_whole_file_tried_early(self):
        """The same scan in a chat that may have fewer pages drawn. A page that hangs costs twenty seconds each time."""
        pdf = Pdf()
        for _ in range(6):
            pdf.page(None, LINES)
        good, hangs = self.drawing(6), self.drawing(6, "if k == 2: time.sleep(60)")
        self.assertEqual(self.at(0, pdf, hangs, 6), (1, 2))
        self.assertEqual(self.at(10, pdf, hangs, 4), (1, 2))
        self.assertEqual(self.at(10, pdf, hangs, 6), (0, 2))
        self.assertEqual(self.at(41, pdf, good, 6), (1, 6))         # the failure has passed: at its next try the file is whole
        self.assertEqual(self.at(10, pdf, good, 4), (1, 4))


if __name__ == "__main__":
    unittest.main()
