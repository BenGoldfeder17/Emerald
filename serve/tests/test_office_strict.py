"""Office files as other programs save them: Japanese reading hints in Excel, tab stops in a Word paragraph, "Strict Open
XML" (other names for the same elements, and Excel's dates written out), and a file no text can be read from."""
from __future__ import annotations

import io
import time
import unittest
import zipfile
from unittest import mock
from xml.etree import ElementTree
from xml.parsers import expat

from serve.api import documents, office_formats
from serve.tests.test_documents import PR, A, R, S, W, anthropic_doc, office
from serve.tests.test_office_formats import M, read, styles, workbook, word

# "Toukyou", as Japanese Excel stores it above the word 東京
P = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
HINT = '<rPh sb="0" eb="2"><t>トウキョウ</t></rPh><phoneticPr fontId="1"/>'


def strict(data: bytes) -> bytes:
    """`data` as the same program saves it as Strict Open XML: the same parts under the ISO names."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(out, "w") as z:
        for info in source.infolist():
            text = source.read(info).decode("utf-8")
            for usual in ("wordprocessingml", "spreadsheetml", "drawingml", "presentationml"):
                text = text.replace(f"http://schemas.openxmlformats.org/{usual}/2006/main",
                                    f"http://purl.oclc.org/ooxml/{usual}/main")
            for usual in ("relationships", "math"):
                text = text.replace(f"http://schemas.openxmlformats.org/officeDocument/2006/{usual}",
                                    f"http://purl.oclc.org/ooxml/officeDocument/{usual}")
            z.writestr(info.filename, text)
    return out.getvalue()


class ReadingHints(unittest.TestCase):
    def test_a_shared_string_and_an_inline_string_leave_the_hint_out(self):
        shared = (f'<sst {S}><si><t>東京</t>{HINT}</si>'
                  f'<si><r><t>東</t></r><r><rPr/><t>京都</t></r>{HINT}</si></sst>')
        rows = ('<row><c t="s"><v>0</v></c><c t="s"><v>1</v></c>'
                f'<c t="inlineStr"><is><t>東京</t>{HINT}</is></c></row>')
        data = workbook(rows, more={"xl/sharedStrings.xml": shared})
        self.assertEqual(read(data, "j.xlsx"), "[sheet S]\n東京 | 東京都 | 東京")

    def test_hints_between_the_runs_of_a_string(self):
        """A hint may stand anywhere among them, and the string may have nothing beside it."""
        for name, inner, want in (("between", f"<r><t>東</t></r>{HINT}<r><t>京</t></r>{HINT}<r><t>都</t></r>", "東京都"),
                                  ("before", f"{HINT}<t>東京</t>", "東京"), ("only a hint", HINT, "")):
            with self.subTest(name):
                row = f'<row><c t="s"><v>0</v></c><c t="inlineStr"><is>{inner}</is></c><c><v>7</v></c></row>'
                data = workbook(row, more={"xl/sharedStrings.xml": f"<sst {S}><si>{inner}</si></sst>"})
                self.assertEqual(read(data, "j.xlsx"), f"[sheet S]\n{want} | {want} | 7")

    def test_a_cell_of_very_many_hints_does_not_hold_the_server(self):
        """Taking them out one by one searched the string again for each: 20,000 took 4 s, twice as many four times as long."""
        many = 60_000
        inner = "<t>a</t>" * many + "<rPh><t>b</t></rPh>" * many
        data = workbook('<row><c t="s"><v>0</v></c></row>', more={"xl/sharedStrings.xml": f"<sst {S}><si>{inner}</si></sst>"})
        began = time.process_time()
        text = read(data, "h.xlsx")
        took = time.process_time() - began
        self.assertTrue(text == "[sheet S]\n" + "a" * many, len(text))
        self.assertLess(took, 5)


class OwnAbbreviations(unittest.TestCase):
    """A document type declaration can give a few bytes the text of a book. No Office program writes one."""
    HEAD, DTD = '<?xml version="1.0" encoding="{}"?>', '<!DOCTYPE d [<!ENTITY a "Spec">]>'
    BODY = f'<w:document {W}><w:body><w:p><w:r><w:t>{{}}</w:t></w:r></w:p></w:body></w:document>'

    def docx(self, part: str | bytes) -> bytes:
        return office({"word/document.xml": part})

    def assertRefused(self, data: bytes, name: str, part: str):
        with self.assertRaises(ValueError) as cm:
            read(data, name)
        self.assertEqual(str(cm.exception), f"document {name!r} could not be read as a {name.partition('.')[2]} file: "
                                            f"{part} has a document type declaration, which no Office file has")

    def test_a_part_with_a_declaration_is_refused(self):
        body, long = self.BODY.format("&a;"), "x" * (1 << 20)
        for name, before in (("at once", ""), ("behind a comment", "<!-- a > b --><?x y?>\n"), ("behind a long comment", f"<!--{long}-->"),
                             ("behind a longer one", f"<!--{long * 3}-->"), ("behind many", "<!--x-->" * 200_000)):
            for code in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "iso-8859-1", "windows-1252", "cp866"):
                if len(before) > 99 and code not in ("utf-8", "utf-16"):
                    continue
                with self.subTest(name, code=code):
                    said = {"utf-8-sig": "utf-8", "utf-16-le": "utf-16", "utf-16-be": "utf-16"}.get(code, code)
                    text = (self.HEAD.format(said) + before + self.DTD + body).encode(code)
                    if code in ("utf-16-le", "utf-16-be"):
                        text = "\ufeff".encode(code) + text
                    self.assertRefused(self.docx(text), "d.docx", "word/document.xml")
        for name, dtd in (("without a set of its own", "<!DOCTYPE d>"), ("of a file elsewhere", '<!DOCTYPE d SYSTEM "http://127.0.0.1/d.dtd">')):
            with self.subTest(name):
                self.assertRefused(self.docx(dtd + self.BODY.format("x")), "d.docx", "word/document.xml")

    def test_in_any_part_that_is_read(self):
        shared = f'{self.DTD}<sst {S}><si><t>&a;</t></si></sst>'
        rows = '<row><c t="s"><v>0</v></c></row>'
        self.assertRefused(workbook(rows, more={"xl/sharedStrings.xml": shared}), "d.xlsx", "xl/sharedStrings.xml")
        # a style sheet that cannot be read leaves the numbers as they are stored, whatever is wrong with it
        self.assertEqual(read(workbook('<row><c s="1"><v>46016</v></c></row>', self.DTD + styles(14)), "d.xlsx"), "[sheet S]\n46016")

    def test_what_it_stands_for_is_never_written_out(self):
        """2.4 KB, two hundred million characters."""
        part = f'<!DOCTYPE d [<!ENTITY a "{"x" * 290}">]>' + self.BODY.format("&a;" * ((2 << 20) // 3))
        data = self.docx(part)
        began = time.process_time()
        self.assertRefused(data, "d.docx", "word/document.xml")
        self.assertLess(time.process_time() - began, 1)

    def test_a_text_that_shows_the_words_is_read(self):
        said = '<!DOCTYPE html [<!ENTITY a "b">]>'
        shown = said.replace("<", "&lt;")
        for name, before, inner in (("escaped", "", shown), ("as it is", "", f"<![CDATA[{said}]]>"), ("in a comment", f"<!--{said}-->", shown),
                                    ("in a comment of the text", "", f"<!--{said}-->{shown}"), ("in an instruction", f"<?x {said}?>", shown)):
            for code in ("utf-8", "utf-16"):
                with self.subTest(name, code=code):
                    text = (self.HEAD.format(code) + before + self.BODY.format(inner)).encode(code)
                    self.assertEqual(read(self.docx(text), "d.docx"), said)

    def test_a_part_that_is_no_xml_keeps_its_message(self):
        for part in ("", "no xml", "<!--", "<a>", self.BODY.format("&b;"), self.BODY.format("x")[:-3]):
            with self.subTest(part=part[:9]):
                with self.assertRaises(ElementTree.ParseError) as wrong:
                    ElementTree.fromstring(part)
                with self.assertRaises(ValueError) as cm:
                    read(self.docx(part), "d.docx")
                self.assertEqual(str(cm.exception), f"document 'd.docx' could not be read as a docx file: {wrong.exception}")


class WordTabStops(unittest.TestCase):
    STOPS = '<w:tabs><w:tab w:val="left" w:pos="1440"/><w:tab w:val="left" w:pos="2880"/></w:tabs>'

    def p(self, inner: str, properties: str = "") -> str:
        return f"<w:p><w:pPr>{properties or self.STOPS}</w:pPr>{inner}</w:p>"

    def test_the_tab_stops_of_a_paragraph_are_no_text(self):
        run = "<w:r><w:t>Hello</w:t></w:r>"
        self.assertEqual(word(self.p(run)), "Hello")
        self.assertEqual(word(self.p("<w:r><w:t>Name</w:t><w:tab/><w:t>Value</w:t></w:r>")), "Name\tValue")
        # in a list, a heading, a table cell and in what a tracked change of the formatting keeps
        everything = ('<w:pStyle w:val="Heading1"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
                      f'{self.STOPS}<w:rPr><w:del w:id="1"/></w:rPr><w:pPrChange w:id="2"><w:pPr>{self.STOPS}</w:pPr></w:pPrChange>')
        self.assertEqual(word(self.p(run, everything) + self.p(run)), "Hello\nHello")
        self.assertEqual(word(f"<w:tbl><w:tr><w:tc>{self.p(run)}</w:tc><w:tc>{self.p(run)}</w:tc></w:tr></w:tbl>"),
                         "Hello | Hello")


class WordReadingHints(unittest.TestCase):
    def test_a_word_stands_without_the_reading_above_it(self):
        def run(text: str) -> str:
            return f"<w:r><w:t>{text}</w:t></w:r>"
        ruby = ('<w:r><w:ruby><w:rubyPr><w:rubyAlign w:val="distributeSpace"/><w:lid w:val="ja-JP"/></w:rubyPr>'
                f'<w:rt>{run("とうきょう")}</w:rt><w:rubyBase>{run("東京")}</w:rubyBase></w:ruby></w:r>')
        body = f'<w:p>{ruby}{run("は晴れ")}</w:p><w:tbl><w:tr><w:tc><w:p>{ruby}</w:p></w:tc><w:tc><w:p>{run("9")}</w:p></w:tc></w:tr></w:tbl>'
        data = office({"word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>"})
        for form in (data, strict(data)):
            self.assertEqual(read(form, "j.docx"), "東京は晴れ\n東京 | 9")


class StrictOpenXml(unittest.TestCase):
    def same(self, data: bytes, name: str) -> str:
        """The text of the file, which its Strict form has to give too."""
        self.assertNotEqual(strict(data), data)
        usual = read(data, name)
        self.assertEqual(read(strict(data), name), usual)
        return usual

    def test_word(self):
        body = ('<w:p><w:r><w:t>Limit </w:t><w:sym w:font="Cambria Math" w:char="2264"/><w:t> 5</w:t></w:r></w:p>'
                '<w:p><m:oMath><m:f><m:fPr><m:type m:val="noBar"/></m:fPr><m:num><m:r><m:t>n</m:t></m:r></m:num>'
                '<m:den><m:r><m:t>k</m:t></m:r></m:den></m:f></m:oMath></w:p>'
                '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>key</w:t></w:r></w:p></w:tc></w:tr></w:tbl>')
        data = office({"word/document.xml": f"<w:document {W} {M}><w:body>{body}</w:body></w:document>"})
        self.assertEqual(self.same(data, "s.docx"), "Limit ≤ 5\nn¦k\nkey")

    def test_powerpoint(self):
        data = office({"ppt/presentation.xml": f'<p:presentation {P} {R}><p:sldIdLst><p:sldId r:id="rId1"/>'
                       '</p:sldIdLst></p:presentation>',
                       "ppt/_rels/presentation.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
                       'Target="slides/slide1.xml"/></Relationships>',
                       "ppt/slides/slide1.xml": f'<p:sld {P} {A}><a:p><a:r><a:t>Roadmap</a:t></a:r></a:p></p:sld>'})
        self.assertEqual(self.same(data, "s.pptx"), "[slide 1]\nRoadmap")

    def test_excel(self):
        rows = ('<row><c t="s"><v>0</v></c><c s="1"><v>46016</v></c><c t="b"><v>1</v></c></row>')
        data = workbook(rows, styles(14), more={"xl/sharedStrings.xml": f"<sst {S}><si><t>東京</t>{HINT}</si></sst>"})
        self.assertEqual(self.same(data, "s.xlsx"), "[sheet S]\n東京 | 2025-12-25 | TRUE")

    def test_a_text_that_names_the_strict_namespace_stays_as_it_is(self):
        said = "http://purl.oclc.org/ooxml/wordprocessingml/main"
        self.assertEqual(word(f"<w:p><w:r><w:t>{said}</w:t></w:r></w:p>"), said)


class StrictExcelDates(unittest.TestCase):
    """What Excel 365 wrote on 26 December 2026 as t="d", beside the number it stores in an ordinary file."""

    def compare(self, cases: tuple, pr: str = ""):
        for code, number, iso in cases:
            with self.subTest(code=code, iso=iso, pr=pr):
                sheet = styles(code)
                usual = read(workbook(f'<row><c s="1"><v>{number}</v></c></row>', sheet, pr), "d.xlsx")
                written = read(workbook(f'<row><c s="1" t="d"><v>{iso}</v></c></row>', sheet, pr), "d.xlsx")
                self.assertEqual(written, usual)

    def test_dates_times_and_durations_read_like_the_numbers(self):
        self.compare((("yyyy-mm-dd", 46016, "2025-12-25"), ("yyyy-mm-dd hh:mm", 46016.5625, "2025-12-25T13:30:00.000"),
                      ("hh:mm", 0.5625, "13:30:00.000"), ("hh:mm", 1.5625, "1899-12-31T13:30:00.000"),
                      ("hh:mm", 1, "1899-12-31"), ("yyyy-mm-dd", 0, "1899-12-30"), ("yyyy-mm-dd", 1, "1899-12-31"),
                      ("yyyy-mm-dd", 15, "1900-01-14"), ("yyyy-mm-dd", 61, "1900-03-01"),
                      ("yyyy-mm-dd hh:mm", 1.5625, "1899-12-31T13:30:00.000"),
                      ("[h]:mm", 1.5625, "PT37H30M0.000S"), ("[h]:mm", 46016, "PT1104384H0M0.000S"),
                      ("hh:mm:ss.000", 25569.000011574, "1970-01-01T00:00:00.9999936330132186675")))

    def test_the_calendar_of_1904(self):
        self.compare((("yyyy-mm-dd", 0, "1904-01-01"), ("yyyy-mm-dd", 46016, "2029-12-26"),
                      ("yyyy-mm-dd hh:mm", 1.5625, "1904-01-02T13:30:00.000"),
                      # a duration stays counted from 1899 there: 1462 days more than the number
                      ("[h]:mm", 1, "PT35112H0M0.000S"), ("[h]:mm", 1.5625, "PT35125H30M0.000S"), ("[h]:mm", 0, "PT35088H0M0.000S")),
                     '<workbookPr date1904="1"/>')

    def test_a_day_in_a_time_s_format_stays_as_it_is_written(self):
        """The number of an ordinary file names no day there (46016); this text does."""
        for iso in ("2025-12-25", "2025-12-25T00:00:00"):
            for pr in ("", '<workbookPr date1904="1"/>'):
                with self.subTest(iso=iso, pr=pr):
                    row = f'<row><c s="1" t="d"><v>{iso}</v></c></row>'
                    self.assertEqual(read(workbook(row, styles("hh:mm"), pr), "d.xlsx"), f"[sheet S]\n{iso}")

    def test_a_value_no_calendar_reads_stays_as_it_is_written(self):
        rows = "".join(f'<row><c s="{s}" t="d"><v>{v}</v></c></row>' for s, v in
                       ((1, "soon"), (1, "2025-13-45"), (1, "1812-01-01"), (0, "2025-12-25"), (1, "PT"), (1, ""),
                        (1, "25:00:00"), (1, "12:60:00"), (1, "12:00:60"), (1, "99:99:99"),
                        (1, "2025-12-25T25:00:00"), (1, "2025-12-25T")))
        self.assertEqual(read(workbook(rows, styles(14)), "d.xlsx"),
                         "[sheet S]\nsoon\n2025-13-45\n1812-01-01\n2025-12-25\nPT\n25:00:00\n12:60:00\n12:00:60\n"
                         "99:99:99\n2025-12-25T25:00:00\n2025-12-25T")
        # Out-of-range whole durations stay as written instead of leaking huge raw serial numbers.
        for fmt, val, pr in (("hh:mm", "PT999999984H", ""),
                             ("[h]:mm", "PT999999984H", ""),
                             ("yyyy-mm-dd", "PT999999984H", ""),
                             ("yyyy-mm-dd", "PT71027088H", '<workbookPr date1904="1"/>')):
            with self.subTest(fmt=fmt, val=val, pr=pr):
                row = f'<row><c s="1" t="d"><v>{val}</v></c></row>'
                self.assertEqual(read(workbook(row, styles(fmt), pr), "d.xlsx"), f"[sheet S]\n{val}")

    def test_non_ascii_and_oversized_shared_string_indices_do_not_crash(self):
        shared = f"<sst {S}><si><t>zero</t></si></sst>"
        huge = "9" * 5000
        rows = f'<row><c t="s"><v>0</v></c><c t="s"><v>²</v></c><c t="s"><v>{huge}</v></c></row>'
        data = workbook(rows, more={"xl/sharedStrings.xml": shared})
        self.assertEqual(read(data, "u.xlsx"), f"[sheet S]\nzero | ² | {huge}")


class NoText(unittest.TestCase):
    NOTE = "[no text could be read from this file"

    def test_a_file_without_text_says_so(self):
        empty_word = office({"word/document.xml": f"<w:document {W}><w:body><w:p><w:r><w:drawing/></w:r></w:p></w:body></w:document>"})
        empty_table = office({"word/document.xml": f"<w:document {W}><w:body><w:tbl><w:tr><w:tc><w:p/></w:tc><w:tc><w:p/></w:tc></w:tr></w:tbl></w:body></w:document>"})
        empty_nested = office({"word/document.xml": f"<w:document {W}><w:body><w:tbl><w:tr><w:tc><w:tbl><w:tr><w:tc><w:p/></w:tc></w:tr><w:tr><w:tc><w:p/></w:tc></w:tr></w:tbl></w:tc><w:tc><w:p/></w:tc></w:tr></w:tbl></w:body></w:document>"})
        other_word = office({"word/document.xml": '<document xmlns="urn:not-a-word-we-know"><body><p/></body></document>'})
        pictures = office({"ppt/presentation.xml": f'<p:presentation xmlns:p="x" {R}><p:sldIdLst><p:sldId r:id="rId1"/>'
                           '</p:sldIdLst></p:presentation>',
                           "ppt/_rels/presentation.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
                           'Target="slides/slide1.xml"/></Relationships>',
                           "ppt/slides/slide1.xml": f'<p:sld xmlns:p="x" {A}/>'})
        for name, data, before in (("e.docx", empty_word, ""), ("t.docx", empty_table, ""), ("n.docx", empty_nested, ""),
                                   ("o.docx", other_word, ""),
                                   ("p.pptx", pictures, "[slide 1]\n\n\n"),
                                   ("e.xlsx", workbook('<row><c s="1"/></row>'), "[sheet S]\n\n\n")):
            with self.subTest(name), mock.patch("builtins.print") as said:
                text = read(data, name)
                self.assertTrue(text.startswith(before + self.NOTE), text)
                self.assertIn(name, said.call_args.args[0])

    def test_a_table_with_text_keeps_its_blank_rows_and_cells(self):
        def table(*rows):
            return "<w:tbl>" + "".join("<w:tr>" + "".join(f"<w:tc>{c}</w:tc>" for c in row) + "</w:tr>" for row in rows) + "</w:tbl>"

        def p(text=""):
            return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" if text else "<w:p/>"

        nested = table((p("n1"), p()), (p(), p()), (p(), p("n2")))
        for name, body, want in (("rows", table((p("Name"), p("Date")), (p(), p()), (p("c"), p())), "Name | Date\n |\nc |"),
                                 ("nested", table((p("x"), nested)), "x | n1 ;  ;  n2"),
                                 ("nested, no text", table((p("x"), table((p(),), (p(),)))), "x |")):
            with self.subTest(name):
                data = office({"word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>"})
                self.assertEqual(read(data, "t.docx"), want)

    def test_a_file_with_text_has_no_note(self):
        for name, data in (("d.docx", office({"word/document.xml": f"<w:document {W}><w:body><w:p><w:r><w:t>a</w:t></w:r></w:p>"
                                                                   "</w:body></w:document>"})),
                           ("d.xlsx", workbook('<row><c><v>0</v></c></row>'))):
            with self.subTest(name):
                self.assertNotIn(self.NOTE, documents.expand_documents([anthropic_doc(data, name, "")])[0]["text"])

    def test_the_look_for_a_document_type_stops_there(self):
        """An entity that stands for 1,000 elements, named 25,000 times, in one piece with the declaration: a file of 2 KB. Read on, it
        cost 3 seconds and 350 MB before the file was refused."""
        real, made = expat.ParserCreate, []
        named = b"<r><!--" + b"x" * 900_000 + b"-->" + b"&a;" * 25_000 + b"</r>"
        for name, pad in (("first piece", b""), ("a later one", b"<!--" + b"x" * 4100 + b"-->")):
            part = b'<?xml version="1.0"?>' + pad + b'<!DOCTYPE d [<!ENTITY a "' + b"<b/>" * 1000 + b'">]>' + named
            with self.subTest(name), mock.patch.object(expat, "ParserCreate", lambda: made.append(real()) or made[-1]):
                began = time.perf_counter()
                self.assertTrue(office_formats.has_doctype(part))
                self.assertLess(time.perf_counter() - began, 1.0)
                self.assertLess(made[-1].CurrentByteIndex, part.index(b"<r>"))


if __name__ == "__main__":
    unittest.main()
