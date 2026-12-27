"""The public texts say each thing once: which models the download runs, and how long the common waits are."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# False while installer/** still has the old waiting times: set it to True in the commit that corrects INSTALL.txt, install.ps1,
# install-lib.ps1, common.ps1, start-emerald.ps1 and tests/run-scenarios.ps1.
CHECK_INSTALLER = True
SPACE = r"(?: |&nbsp;|\u00a0)"
# waiting times of an older build; each pattern names the unit, so that "5 to 8 tokens" in a change log is not one of them
OUTDATED = {
    "a change of model": rf"\b7 to 17{SPACE}(?:s\b|seconds)",
    "loading at the start": rf"\b15 to 25{SPACE}seconds",
    "a picture on Mistral 5": rf"\b5 to 8{SPACE}(?:s\b|seconds|for a screenshot)",
    "Muse's long read with the 1M file": rf"\b137\.5{SPACE}s\b",
}
SWAP = rf"\b6 to 11{SPACE}(?:s\b|seconds)"


def pages() -> list[Path]:
    found = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "site").rglob("*.html")]
    if CHECK_INSTALLER:
        found += [p for p in (ROOT / "installer").rglob("*") if p.suffix in (".txt", ".ps1", ".cmd")]
    return found


def lines() -> list[tuple[str, str, str]]:
    """(file:line, the line, the line after it)"""
    out = []
    for page in pages():
        text = page.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        name = page.relative_to(ROOT).as_posix()
        out += [(f"{name}:{n + 1}", line, text[n + 1] if n + 1 < len(text) else "") for n, line in enumerate(text)]
    return out


def test_the_download_column_names_the_models_it_runs():
    rows = (ROOT / "docs/models/index.md").read_text(encoding="utf-8").splitlines()
    head = next(r for r in rows if r.startswith("|  |")).split(" | ")
    row = next(r for r in rows if r.startswith("| **In Emerald's download**")).split(" | ")
    yes = [name.strip(" |") for name, cell in zip(head[1:], row[1:]) if cell.strip(" |").startswith("yes")]
    assert sorted(yes) == sorted(["Qwen4-35B-A3B", "Mistral 5 Nano", "Muse Glimmer 1.5", "Nemotron-Labs Cascade-3"])


def test_no_waiting_time_of_an_older_build():
    found = [f"{where}: {what}" for where, line, _ in lines() for what, pattern in OUTDATED.items() if re.search(pattern, line)]
    assert not found, "\n".join(found)


def test_a_change_of_model_names_mistral_5_too():
    # 6 to 11 s was measured with Qwen4, Muse and Cascade-3; Mistral 5 takes longer. A line about a change to Muse alone may stay.
    bare = []
    for where, line, after in lines():
        for hit in re.finditer(SWAP, line):
            if "Mistral" not in (line[hit.end():] + " " + after)[:160] and "names Muse" not in line:
                bare.append(where)
    assert not bare, "\n".join(bare)


def test_k8v4_and_k8v5_are_told_apart():
    old = re.compile(r"k8v4`? and `?k8v5`? are accepted(?: as on Flash-Next)? and (?:are )?not measured")
    found = [where for where, line, _ in lines() if old.search(line)]
    assert not found, "\n".join(found)


# Sentences that promised more than was done; each has an entry in the list of known issues or a condition that has to stand beside it.
TOO_MUCH = {
    "a tag line can still end up in a file (tool-tags-in-files)": r"lines no longer end up in a file|without stray tag lines",
    "no sign of life while pictures are read or a model loads (video-holds-others)": r"request that waits hears something",
    "a very long chat needs free RAM (long-chat-save)": r"so a restart no longer means|very long Muse chats are saved\.\*\*|Muse saves very long chats too\.",
    "documents change the text of a saved chat too (pictures-read-again)": r"only (?:to )?Qwen4 chats with a transparent picture",
    "the list of what is read again is open (pictures-read-again)": r"Chats that hold none of this go on|reads differently: a transparent picture",
    "1.3.0 has an idle time already": r"made by an earlier version has no such time",
}


def test_no_sentence_promises_more_than_was_done():
    found = []
    for page in pages():
        text = re.sub(r"\s+", " ", page.read_text(encoding="utf-8-sig", errors="replace").replace("&nbsp;", " "))
        found += [f"{page.relative_to(ROOT).as_posix()}: {what}: {hit[0]}" for what, pattern in TOO_MUCH.items() for hit in re.finditer(pattern, text)]
    assert not found, "\n".join(found)


def test_both_pages_say_the_same_about_chats_that_are_read_again():
    # 1.3.1 reads some scans (strips, JBIG2, turned pages) and Office files (dates, formulas, fixed hyphens, symbols, line breaks)
    # differently than 1.3.0, and 1.3.0 read documents differently than 1.2.0: examples of kinds, for both versions
    entry = (ROOT / "docs/known-issues.md").read_text(encoding="utf-8").split('<a id="pictures-read-again">')[1].split("\n### ")[0]
    row = (ROOT / "site/install/index.html").read_text(encoding="utf-8").split("<dt>Conversations saved on the disk</dt>")[1].split("</div>")[0]
    for name, text in (("docs/known-issues.md", entry), ("site/install/index.html", row)):
        assert re.search(r"for example, a transparent picture on Qwen4, some scanned pages, some Word, Excel and PowerPoint files, or earlier thinking", text), name
        assert re.search(r"From 1\.2\.0 .{0,40}every picture and more documents", text), name


# since 1.3.2 the installer takes the settings of the old folder; the pages move from the second list to the first with their new text
TAKEN, COPIED = ("installer/INSTALL.txt",), ("README.md", "site/install/index.html")


def test_the_update_into_a_new_folder_says_what_stays_behind():
    # the settings of 1.2.0 and newer come along when the question is answered with Enter; up to 1.3.1 the old file had to be copied
    # before the installer ran. The models that are not picked again stay in the old folder
    for name in TAKEN + COPIED:
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>|[`*]", "", (ROOT / name).read_text(encoding="utf-8")))
        assert re.search(r"Models (?:that )?you did not choose in the new version are only in the old folder and are deleted with it", text), name
        if name in TAKEN:
            assert re.search(r"Take your settings from", text) and re.search(r"1\.0\.0 (?:or|and) 1\.1\.0.{0,160}no record", text), name
            assert "Change them?" not in text.split("Take your settings from")[1][:600], name
            continue
        assert re.search(r"[Cc]opy basalt_config\.json, and deskdive\.toml if there is one, from the old folder into the new one", text), name
        assert re.search(r"Change them\?.{0,80}1M context.{0,120}idle time again", text), name


# ---- one version: the one cmake/emerald_version.cmake builds ----

VERSION = re.search(r'set\(EMERALD_VERSION "([^"]+)"\)', (ROOT / "cmake/emerald_version.cmake").read_text(encoding="utf-8"))[1]
SUM_GAP = f"@@SHA256-OF-{VERSION}@@"
OLD_SUMS = {"1.3.0": "09a1d93c02d9c767f1c1a33d4b149f98bec8d731cfc6911154590fbfb20d9a7e"}


def site_pages() -> list[Path]:
    return sorted((ROOT / "site").rglob("*.html"))


def test_every_archive_name_and_download_is_the_version_of_the_build():
    wrong = []
    for page in [ROOT / "README.md", *site_pages()]:
        text = page.read_text(encoding="utf-8")
        names = re.findall(r"emerald-v(\d+\.\d+\.\d+)-windows-arm64", text) + re.findall(r"releases/download/v(\d+\.\d+\.\d+)/", text)
        names += re.findall(rf"Download (?:Emerald{SPACE})?(\d+\.\d+\.\d+)", text) + re.findall(rf"Emerald{SPACE}(\d+\.\d+\.\d+) for Windows", text)
        names += re.findall(r"prebuilt (\d+\.\d+\.\d+)", text) + re.findall(r"laptops\. .*Version (\d+\.\d+\.\d+)", text)
        wrong += [f"{page.relative_to(ROOT).as_posix()}: {n}" for n in names if n != VERSION]
    assert not wrong, "\n".join(sorted(set(wrong)))


def test_the_list_of_known_issues_is_that_of_the_version():
    assert (ROOT / "docs/known-issues.md").read_text(encoding="utf-8").startswith(f"# Known issues in Emerald {VERSION}\n")
    page = (ROOT / "site/known-issues/index.html").read_text(encoding="utf-8")
    assert f"<h1>Known issues in {VERSION}</h1>" in page


def test_no_page_names_a_release_day_of_this_version():
    # the owner decides on the day; a page that names one is wrong until then and has to be corrected at every delay
    day = rf"\d{{1,2}}{SPACE}(?:December|January|February)(?:{SPACE}\d{{4}})?"
    found = []
    for page in [ROOT / "README.md", ROOT / "docs/known-issues.md", *site_pages()]:
        text = page.read_text(encoding="utf-8")
        found += [f"{page.relative_to(ROOT).as_posix()}: {hit[0]}" for hit in re.finditer(rf"(?:[Rr]eleased|as of|came out on|published on) {day}", text)]
    assert not found, "\n".join(found)
    assert "<lastmod>" not in (ROOT / "site/sitemap.xml").read_text(encoding="utf-8")


def test_the_install_page_has_the_checksum_of_this_archive_or_a_marked_gap():
    text = (ROOT / "site/install/index.html").read_text(encoding="utf-8")
    sums = re.findall(r"\b[0-9a-f]{64}\b", text)
    assert not set(sums) & {s for v, s in OLD_SUMS.items() if v != VERSION}, "the checksum of an older archive"
    assert (SUM_GAP in text) != (len(sums) == 1), "either the gap or one checksum"


def test_the_site_cannot_go_out_with_a_gap():
    # the gap above passes the test before the archive exists; the workflow that publishes the site refuses it
    flow = (ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    guard = flow.index("grep -rn '@@' site")
    assert guard < flow.index("upload-pages-artifact")
