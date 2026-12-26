"""What an Office file shows without storing it as text: dates and times in an Excel sheet, line breaks on a slide,
fixed hyphens, symbols and formulas in a Word text."""
from __future__ import annotations

import unicodedata
import unittest
from unittest import mock

from serve.api import documents, office_formats
from serve.tests.test_documents import PR, A, R, S, W, anthropic_doc, office

M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def read(data: bytes, name: str) -> str:
    """The text inside the document frame."""
    text = documents.expand_documents([anthropic_doc(data, name, "")])[0]["text"]
    return text.split("\n", 1)[1].rsplit("\n", 1)[0]


def workbook(rows: str, styles: str | None = None, pr: str = "", more: dict | None = None) -> bytes:
    parts = {"xl/workbook.xml": f'<workbook {S} {R}>{pr}<sheets><sheet name="S" r:id="rId1"/></sheets></workbook>',
             "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
             'Target="worksheets/sheet1.xml"/></Relationships>',
             "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData>{rows}</sheetData></worksheet>'}
    if styles is not None:
        parts["xl/styles.xml"] = styles
    return office(parts | (more or {}))


def styles(*formats, codes: dict | None = None) -> str:
    """styles.xml whose cell style k has the number format formats[k - 1]; style 0 is General. A str is a custom code."""
    codes = dict(codes or {})
    ids = [0]
    for f in formats:
        if isinstance(f, str):
            ids.append(164 + len(codes))
            codes[ids[-1]] = f
        else:
            ids.append(f)
    custom = "".join(f'<numFmt numFmtId="{k}" formatCode="{v.replace("&", "&amp;").replace(chr(34), "&quot;")}"/>'
                     for k, v in codes.items())
    return (f'<styleSheet {S}><numFmts>{custom}</numFmts><cellStyleXfs><xf numFmtId="14"/></cellStyleXfs><cellXfs>'
            + "".join(f'<xf numFmtId="{i}"/>' for i in ids) + "</cellXfs></styleSheet>")


def cells(*values) -> str:
    """One row per (style, value)."""
    return "".join(f'<row><c s="{s}"><v>{v}</v></c></row>' for s, v in values)


def shown(formats: tuple, values: tuple, pr: str = "", codes: dict | None = None) -> list[str]:
    """What each value reads as under the format beside it."""
    rows = cells(*((k + 1, v) for k, v in enumerate(values)))
    return read(workbook(rows, styles(*formats, codes=codes), pr), "f.xlsx").split("\n")[1:]


class ExcelDates(unittest.TestCase):
    def test_built_in_date_and_time_formats(self):
        self.assertEqual(shown((14, 20, 22, 17, 21, 22), (46016, 0.5625, 46016.5625, 46016, 0.5677199074, 46016)),
                         ["2025-12-25", "13:30", "2025-12-25 13:30", "2025-12-25", "13:37:31", "2025-12-25"])

    def test_formats_of_east_asian_excel_have_no_code_in_the_file(self):
        self.assertEqual(shown((31, 57, 27, 33, 36, 50, 58), (46016, 46016, 46016, 0.5625, 46016, 46016, 46016)),
                         ["2025-12-25"] * 3 + ["13:30"] + ["2025-12-25"] * 3)

    def test_custom_codes(self):
        codes = ('dd.mm.yyyy', 'yyyy"年"m"月"d"日"', '[$-409]mmmm d, yyyy;@', 'mmm\\-yy', 'h:mm AM/PM', 'mm:ss.0')
        self.assertEqual(shown(codes, (46016, 46016, 46016, 46016, 0.5625, 0.000965277777777778)),
                         ["2025-12-25"] * 4 + ["13:30", "00:01:23.400"])

    def test_durations_are_hours_and_minutes(self):
        self.assertEqual(shown(('[h]:mm', 46, '[mm]:ss', '[s]', '[hh]:mm'), (1.5625, 2, 0.0010416666666667, 0.5, 0)),
                         ["37:30", "48:00", "0:01:30", "12:00", "0:00"])

    def test_the_end_of_a_day_is_not_the_next_day(self):
        end = "46022.99999996528"                       # 2025-12-31 23:59:59.997, the last moment SQL Server's datetime has
        codes = (14, 22, 'yyyy-mm-dd', 'dd.mm.yyyy hh:mm:ss', 'yyyy-mm-dd hh:mm:ss.000')
        self.assertEqual(shown(codes, (end,) * 5), ["2025-12-31 23:59:59"] * 4 + ["2025-12-31 23:59:59.997"])
        self.assertEqual(shown((21, '[h]:mm:ss'), ("0.99999996528", "1.99999996528")), ["23:59:59", "47:59:59"])
        # what a float leaves under a millisecond is noise: these are 12:00:00 and midnight
        self.assertEqual(shown((22, 22), ("46016.49999999999", "46015.99999999999")), ["2025-12-25 12:00", "2025-12-25"])

    def test_a_time_stored_with_few_digits_is_the_full_minute(self):
        """Excel stores every digit; other programs write 18:30 as 0.770833, which is 18:29:59.97."""
        self.assertEqual(shown(('h:mm', 'h:mm', 'dd.mm.yyyy hh:mm', 'hh:mm:ss', '[h]:mm', 'hh:mm:ss.000'),
                               ("0.770833", "0.333333", "46016.770833", "0.35417", "0.316667", "0.770833")),
                         ["18:30", "08:00", "2025-12-25 18:30", "08:30", "7:36", "18:29:59.971"])
        for digits in (5, 6, 7, 8):
            stored = [round(m / 1440, digits) for m in range(1440)]
            self.assertEqual(shown(('h:mm',) * 1440, stored), [f"{m // 60:02}:{m % 60:02}" for m in range(1440)])

    def test_a_time_past_midnight_gets_no_day_of_1900(self):
        self.assertEqual(shown((20, 'h:mm', 'h:mm AM/PM', 21, 'h:mm'), ("1.0416666666666667", "1.25", "3.0625", "83.5", "46016.5625")),
                         ["01:00", "06:00", "01:30", "12:00", "2025-12-25 13:30"])
        self.assertEqual(shown((20,), ("1.0416666666666667",), '<workbookPr date1904="1"/>'), ["01:00"])

    def test_numbers_under_other_formats_stay_numbers(self):
        others = (0, 1, 3, 9, 10, 11, 12, 37, 44, 48, 49, '0.00', '#,##0.00_d;[Red]\\-#,##0.00_d', '_-* #,##0 [$€-407]_-;*d',
                  '0 "days"', '0.0\\ \\m', '0;"dry"', '[Red]0', '0.00E+00', 'General', '@', '"Std" #', '$#,##0_);($#,##0)')
        self.assertEqual(shown(others, (46016,) * len(others)), ["46016"] * len(others))

    def test_an_amount_with_an_unquoted_unit_stays_a_number(self):
        """Excel puts such letters in quotes; other programs write them as they are."""
        others = ('#,##0.00 USD', '0.00 USD', '#,##0 Std', '0.0 days', '0 mm', '0.0 m', '#,##0 dkk', 'USD 0.00', '# ?/? d', 'General d')
        for value in ("46016", "0.25"):
            self.assertEqual(shown(others, (value,) * len(others)), [value] * len(others))
        self.assertEqual(shown(('hh:mm:ss.000', 's.0', '[s].00', 'h:mm:ss.0 AM/PM'), (0.5,) * 4), ["12:00", "12:00", "12:00", "12:00"])

    def test_a_built_in_number_with_a_code_of_its_own_is_read_by_the_code(self):
        rows = cells((1, 46016), (2, 46016))
        data = workbook(rows, styles(31, 14, codes={31: '0.00', 14: '#,##0'}))
        self.assertEqual(read(data, "f.xlsx"), "[sheet S]\n46016\n46016")

    def test_only_numbers_are_converted(self):
        rows = ('<row><c s="1" t="d"><v>2025-12-25</v></c><c s="1" t="str"><v>46016</v></c><c s="1" t="s"><v>0</v></c>'
                '<c s="1" t="b"><v>1</v></c><c s="1" t="e"><v>#N/A</v></c><c s="1" t="inlineStr"><is><t>7</t></is></c>'
                '<c s="1" t="n"><v>46016</v></c><c s="1"><f>A1+1</f><v>46017</v></c></row>')
        data = workbook(rows, styles(14), more={"xl/sharedStrings.xml": f"<sst {S}><si><t>46016</t></si></sst>"})
        self.assertEqual(read(data, "f.xlsx"),
                         "[sheet S]\n2025-12-25 | 46016 | 46016 | TRUE | #N/A | 7 | 2025-12-25 | 2025-12-26")

    def test_the_calendar_of_1900_and_of_1904(self):
        self.assertEqual(shown((14,) * 4, (1, 59, 61, 2958465)), ["1900-01-01", "1900-02-28", "1900-03-01", "9999-12-31"])
        for flag in ("1", "true"):
            self.assertEqual(shown((14, 14, 20, '[h]:mm'), (0, 44554, 0.5, 1.5), f'<workbookPr date1904="{flag}"/>'),
                             ["1904-01-01", "2025-12-25", "12:00", "36:00"])
        self.assertEqual(shown((14,), (46016,), '<workbookPr date1904="0"/>'), ["2025-12-25"])

    def test_a_value_the_calendar_has_not_stays(self):
        values = ("-1", "0", "60", "2958466", "1e300", "nan", "inf", "x")
        self.assertEqual(shown((14,) * len(values), values), list(values))
        self.assertEqual(shown(('[h]:mm',) * 2, ("-0.5", "1e300")), ["-0.5", "1e300"])
        # a whole number in a time's format is not a day of 1900
        self.assertEqual(shown((20, 20), ("8", "46016")), ["8", "46016"])

    def test_a_missing_or_damaged_style_sheet_changes_nothing(self):
        rows = cells((1, 46016), (99, 46016), ("x", 46016), (-1, 46016))
        plain = "[sheet S]\n46016\n46016\n46016\n46016"
        for name, sheet in (("none", None), ("broken", "<styleSheet"), ("empty", f"<styleSheet {S}/>"),
                            ("bad ids", f'<styleSheet {S}><numFmts><numFmt formatCode="d"/></numFmts><cellXfs><xf/>'
                                        '<xf numFmtId="x"/></cellXfs></styleSheet>')):
            with self.subTest(name):
                self.assertEqual(read(workbook(rows, sheet), "f.xlsx"), plain)

    def test_a_style_number_of_any_length_refuses_nothing(self):
        long = "9" * 5000
        self.assertEqual(read(workbook(cells((long, 46016)), styles(14)), "f.xlsx"), "[sheet S]\n46016")
        data = workbook(cells((1, 46016)), f'<styleSheet {S}><cellXfs><xf numFmtId="{long}"/><xf numFmtId="14"/></cellXfs></styleSheet>')
        self.assertEqual(read(data, "f.xlsx"), "[sheet S]\n2025-12-25")

    def test_a_code_many_styles_share_is_read_once(self):
        sheet = styles(*[14] * 500, codes={14: "yyyy"})
        with mock.patch.object(office_formats, "_code_style", wraps=office_formats._code_style) as once:
            self.assertEqual(read(workbook(cells((1, 46016)), sheet), "f.xlsx"), "[sheet S]\n2025-12-25")
        self.assertEqual(once.call_count, 1)

    def test_the_style_sheet_does_not_count_against_the_sheets(self):
        sheet = styles(14) + " " * 5000
        data = workbook(cells((1, 46016)), sheet)
        with mock.patch.object(documents, "MAX_OFFICE_BYTES", len(sheet) + 100):
            self.assertEqual(read(data, "f.xlsx"), "[sheet S]\n2025-12-25")

    def test_a_date_does_not_count_longer_than_its_number(self):
        data = workbook('<row>' + '<c s="1"><v>46016</v></c>' * 100 + '</row>', styles(14))
        with mock.patch.object(documents, "MAX_OFFICE_BYTES", 6000):
            self.assertEqual(read(data, "f.xlsx").count("2025-12-25"), 100)


def slide(paragraphs: str) -> bytes:
    return office({"ppt/presentation.xml": f'<p:presentation xmlns:p="x" {R}><p:sldIdLst><p:sldId r:id="rId1"/></p:sldIdLst>'
                   '</p:presentation>',
                   "ppt/_rels/presentation.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
                   'Target="slides/slide1.xml"/></Relationships>',
                   "ppt/slides/slide1.xml": f'<p:sld xmlns:p="x" {A}>{paragraphs}</p:sld>'})


class SlideBreaks(unittest.TestCase):
    def test_a_line_break_is_a_new_line(self):
        data = slide('<a:p><a:r><a:t>Revenue 2025</a:t></a:r><a:br><a:rPr/></a:br><a:r><a:t>12 million</a:t></a:r></a:p>')
        self.assertEqual(read(data, "d.pptx"), "[slide 1]\nRevenue 2025\n12 million")

    def test_breaks_at_the_ends_of_a_paragraph_add_no_empty_lines(self):
        data = slide('<a:p><a:br/><a:r><a:t>a</a:t></a:r><a:br/></a:p><a:p><a:br/></a:p>'
                     '<a:p><a:r><a:t>b</a:t></a:r><a:br/><a:br/><a:r><a:t>c</a:t></a:r></a:p>')
        self.assertEqual(read(data, "d.pptx"), "[slide 1]\na\nb\n\nc")


def word(body: str) -> str:
    return read(office({"word/document.xml": f"<w:document {W} {M}><w:body>{body}</w:body></w:document>"}), "d.docx")


def t(text: str) -> str:
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def mr(text: str) -> str:
    return f"<m:r><w:rPr/><m:t>{text}</m:t></m:r>"


def m(tag: str, *parts: str, pr: str = "") -> str:
    return f"<m:{tag}>" + (f"<m:{tag}Pr>{pr}<m:ctrlPr/></m:{tag}Pr>" if pr else "") + "".join(parts) + f"</m:{tag}>"


def frac(num: str, den: str) -> str:
    return m("f", m("num", num), m("den", den))


def power(base: str, sup: str) -> str:
    return m("sSup", m("e", base), m("sup", sup))


def math(*parts: str) -> str:
    return word("<w:p>" + m("oMath", *parts) + "</w:p>")


class WordText(unittest.TestCase):
    def test_fixed_hyphens_stay(self):
        body = ('<w:p><w:r><w:t>Call 555</w:t><w:noBreakHyphen/><w:t>1234, pages 10</w:t><w:noBreakHyphen/><w:t>12</w:t>'
                '<w:softHyphen/></w:r></w:p>')
        self.assertEqual(word(body), "Call 555-1234, pages 10-12")

    def test_a_symbol_is_its_character_when_it_has_one(self):
        def sym(font: str, char: str) -> str:
            return f'<w:p><w:r><w:t>a</w:t><w:sym w:font="{font}" w:char="{char}"/><w:t>b</w:t></w:r></w:p>'
        self.assertEqual(word(sym("Cambria Math", "2264")), "a≤b")
        for font, char in (("Symbol", "F0B1"), ("Wingdings", "00E0"), ("Arial", "F0B1"), ("Arial", "0007"), ("Arial", "D800"),
                           ("Arial", "zz"), ("Arial", ""), ("Arial", "110000")):
            with self.subTest(font=font, char=char):
                self.assertEqual(word(sym(font, char)), "ab")

    def test_a_formula_is_in_its_place(self):
        body = "<w:p>" + t("The energy is ") + m("oMath", mr("E=mc^2")) + t(" joules") + "</w:p>"
        self.assertEqual(word(body), "The energy is E=mc^2 joules")
        self.assertEqual(math(mr("E=m"), power(mr("c"), mr("2"))), "E=mc^2")

    def test_fractions(self):
        self.assertEqual(math(mr("x="), frac(mr("1"), mr("2"))), "x=1/2")
        self.assertEqual(math(frac(mr("a+b"), mr("2c"))), "(a+b)/(2c)")
        self.assertEqual(math(frac(mr("a") + mr("b"), mr("rate"))), "ab/rate")
        # what stands against a fraction does not become part of it
        self.assertEqual(math(frac(mr("1"), mr("2")), mr("m"), power(mr("v"), mr("2"))), "(1/2)mv^2")
        self.assertEqual(math(mr("1"), frac(mr("1"), mr("2"))), "1(1/2)")

    def test_powers_and_indices(self):
        self.assertEqual(math(power(mr("x"), mr("n+1"))), "x^(n+1)")
        self.assertEqual(math(power(mr("10"), mr("-3"))), "10^-3")
        self.assertEqual(math(m("sSub", m("e", mr("x")), m("sub", mr("1")))), "x_1")
        self.assertEqual(math(m("sSubSup", m("e", mr("a")), m("sub", mr("i")), m("sup", mr("2")))), "a_i^2")
        self.assertEqual(math(power(frac(mr("a"), mr("b")), mr("2"))), "(a/b)^2")
        self.assertEqual(math(m("sPre", m("sub", mr("6")), m("sup", mr("14")), m("e", mr("C")))), "_6^14 C")

    def test_the_brackets_word_draws(self):
        self.assertEqual(math(power(m("d", m("e", mr("a+b"))), mr("2"))), "(a+b)^2")
        chars = '<m:begChr m:val="["/><m:sepChr m:val=","/><m:endChr m:val=""/>'
        self.assertEqual(math(m("d", m("e", mr("0")), m("e", mr("1")), pr=chars)), "[0,1")

    def test_roots_sums_functions_and_marks(self):
        hidden = '<m:degHide m:val="1"/>'
        self.assertEqual(math(m("rad", m("deg"), m("e", mr("2")), pr=hidden)), "√(2)")
        self.assertEqual(math(m("rad", m("deg", mr("3")), m("e", mr("x")))), "√[3](x)")
        chars = '<m:chr m:val="∑"/>'
        self.assertEqual(math(m("nary", m("sub", mr("i=1")), m("sup", mr("n")), m("e", mr("i")), pr=chars)), "∑_(i=1)^n i")
        self.assertEqual(math(m("nary", m("sub"), m("sup"), m("e", mr("f")))), "∫ f")
        self.assertEqual(math(m("func", m("fName", mr("sin")), m("e", mr("x")))), "sin x")
        self.assertEqual(math(m("func", m("fName", mr("ln")), m("e", mr("x+1")))), "ln(x+1)")
        self.assertEqual(math(m("acc", m("e", mr("x")))), "x̂")
        self.assertEqual(math(m("bar", m("e", mr("x")), pr='<m:pos m:val="top"/>')), "x̅")
        self.assertEqual(math(m("limLow", m("e", mr("lim")), m("lim", mr("n→∞")))), "lim_(n→∞)")

    def test_matrices_and_lines_of_equations(self):
        matrix = m("m", m("mr", m("e", mr("1")), m("e", mr("2"))), m("mr", m("e", mr("3")), m("e", mr("4"))))
        self.assertEqual(math(m("d", m("e", matrix))), "(1, 2; 3, 4)")
        self.assertEqual(math(m("eqArr", m("e", mr("x=1")), m("e", mr("y=2")))), "x=1; y=2")
        body = "<w:p>" + m("oMathPara", m("oMath", mr("a=1")), m("oMath", mr("b=2"))) + "</w:p>"
        self.assertEqual(word(body), "a=1\nb=2")

    def test_words_between_two_formulas_of_a_paragraph_stay(self):
        def para(*parts: str) -> str:
            return word("<w:p>" + m("oMathPara", "<m:oMathParaPr><m:jc/></m:oMathParaPr>", *parts) + "</w:p>")
        self.assertEqual(para(m("oMath", mr("a=1")), t(" where b "), m("oMath", mr("b=2"))), "a=1\nwhere b\nb=2")
        self.assertEqual(para(f"<w:ins>{m('oMath', mr('a=1'))}</w:ins>", f"<w:del>{m('oMath', mr('b=2'))}</w:del>"), "a=1")

    def test_tracked_changes_in_a_formula(self):
        self.assertEqual(math(mr("a"), f"<w:del>{mr('old')}</w:del>", f"<w:ins>{mr('+b')}</w:ins>"), "a+b")

    def test_a_formula_nested_too_deep_still_reads(self):
        inner = mr("x")
        for _ in range(400):
            inner = power(inner, mr("2"))
        self.assertIn("x", math(inner))

    def test_a_long_text_deep_in_a_formula_is_not_read_at_every_level(self):
        real, letters = unicodedata.combining, [0]

        def combining(c):
            letters[0] += 1
            if letters[0] >= 20_000:                        # stops here: read at every level it would be 1.2 million
                raise AssertionError("the text is read more than once")
            return real(c)
        for text in ("+" + "a" * 20_000, "(" + "a" * 20_000 + ")", "a" * 20_000):
            inner, letters[0] = mr(text), 0
            for _ in range(60):
                inner = power(inner, "")
            with self.subTest(text[:2]), mock.patch.object(office_formats.unicodedata, "combining", combining):
                self.assertIn(text, math(inner))


if __name__ == "__main__":
    unittest.main()
