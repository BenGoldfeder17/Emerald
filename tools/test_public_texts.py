"""The public texts say each thing once: which models the download runs, and how long the common waits are."""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
# Checks README.md, docs/, site/, and installer/ public texts.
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
    "one that is not streamed, or that starts the loading of a model, still hears nothing (video-holds-others)": r"request that waits hears something",
    "a very long chat needs free RAM (long-chat-save)": r"so a restart no longer means|very long Muse chats are saved\.\*\*|Muse saves very long chats too\.",
    "documents change the text of a saved chat too (pictures-read-again)": r"only (?:to )?Qwen4 chats with a transparent picture",
    "the list of what is read again is open (pictures-read-again)": r"Chats that hold none of this go on|reads differently: a transparent picture",
    "26 tokens a second is each of two replies of Muse side by side; one alone writes 34 to 41": r"alone each writes about 26",
    "behind a block with three backticks around others they are still text (cascade3-calls-in-blocks)": r"every (?:tool )?call behind a code block arrives|Behind a block that shows other code blocks none did\.(?! Now they do when)",
    "1.3.0 has an idle time already": r"made by an earlier version has no such time",
    "other replies still write more slowly and in jerks (video-holds-others)": r"[Oo]ther (?:chats|replies) (?:go|write) on as before while",
    "the first shortening is still read from the system prompt on, and chats with pictures gain nothing": r"never read(?:s)? (?:the|a) (?:whole )?chat again",
    "more of a real shortage was tried and gained nothing (memory-limit, full-gpu)": r"survives? a full (?:GPU|page file)|no longer (?:stops|ends) when (?:Windows|the GPU) (?:runs out|is full)",
    "a scan from a scanner was not at hand": r"tested with (?:real )?(?:files|scans) from (?:a|office) scanners?",
}


def test_no_sentence_promises_more_than_was_done():
    found = []
    for page in pages():
        text = re.sub(r"\s+", " ", page.read_text(encoding="utf-8-sig", errors="replace").replace("&nbsp;", " "))
        found += [f"{page.relative_to(ROOT).as_posix()}: {what}: {hit[0]}" for what, pattern in TOO_MUCH.items() for hit in re.finditer(pattern, text)]
    assert not found, "\n".join(found)


def test_both_pages_say_the_same_about_chats_that_are_read_again():
    # 1.4.0 draws PDF pages that 1.3.2 could not read, 1.3.1 reads some scans (strips, JBIG2, turned pages) and Office files (dates, formulas,
    # fixed hyphens, symbols, line breaks) differently than 1.3.0, and 1.3.0 read documents differently than 1.2.0: examples of kinds
    entry = (ROOT / "docs/known-issues.md").read_text(encoding="utf-8").split('<a id="pictures-read-again">')[1].split("\n### ")[0]
    row = (ROOT / "site/install/index.html").read_text(encoding="utf-8").split("<dt>Conversations saved on the disk</dt>")[1].split("</div>")[0]
    for name, text in (("docs/known-issues.md", entry), ("site/install/index.html", row)):
        assert re.search(r"[Ff]rom 1\.3\.2 it can be, for example, a PDF page that is drawn now, a gray picture with more than 8 bits", text), name
        assert re.search(r"[Ff]rom 1\.3\.0 it can also be a transparent picture on Qwen4, some scanned pages, some Word, Excel and PowerPoint files, or earlier thinking", text), name
        assert re.search(r"From 1\.2\.0 .{0,40}every picture and more documents", text), name


# since 1.3.2 the installer takes the settings of the old folder
TAKEN = ("installer/INSTALL.txt", "README.md", "site/install/index.html")


def test_the_update_into_a_new_folder_says_what_stays_behind():
    # the settings of 1.2.0 and newer come along when the question is answered with Enter. The models that are not picked again stay in
    # the old folder
    for name in TAKEN:
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>|[`*]", "", (ROOT / name).read_text(encoding="utf-8")))
        assert re.search(r"Models (?:that )?you did not choose in the new version are only in the old folder and are deleted with it", text), name
        assert re.search(r"Take your settings from", text) and re.search(r"1\.0\.0 (?:or|and) 1\.1\.0.{0,160}no record", text), name
        assert "Change them?" not in text.split("Take your settings from")[1][:600], name


# ---- one version: the one cmake/emerald_version.cmake builds ----

VERSION = re.search(r'set\(EMERALD_VERSION "([^"]+)"\)', (ROOT / "cmake/emerald_version.cmake").read_text(encoding="utf-8"))[1]
SUM_GAP = f"@@SHA256-OF-{VERSION}@@"
OLD_SUMS = {
    "1.3.0": "09a1d93c02d9c767f1c1a33d4b149f98bec8d731cfc6911154590fbfb20d9a7e",
    "1.3.1": "e884b4390269ecb763011a57e5148cd0a7f151c28ca67497cbebfc83b3bd2003",   # built, not published when the texts of 1.4.0 were written
    "1.3.2": "c3c4257b9f8e8a9b128293ad001abf0d4746518c2c80f0f862a69d434db19211",   # the same
}


def site_pages() -> list[Path]:
    return sorted((ROOT / "site").rglob("*.html"))


def test_every_archive_name_and_download_is_the_version_of_the_build():
    wrong = []
    for page in [ROOT / "README.md", *site_pages()]:
        text = page.read_text(encoding="utf-8")
        names = re.findall(r"emerald-v(\d+\.\d+\.\d+)-windows-arm64", text) + re.findall(r"releases/download/v(\d+\.\d+\.\d+)/", text)
        names += re.findall(rf"Download (?:Emerald{SPACE})?(\d+\.\d+\.\d+)", text) + re.findall(rf"Emerald{SPACE}(\d+\.\d+\.\d+) for Windows", text)
        names += re.findall(r"prebuilt (\d+\.\d+\.\d+)", text) + re.findall(r"laptops\. .*Version (\d+\.\d+\.\d+)", text)
        # titles, headings and sentences that speak of the version the page is about
        for pattern in (r"\*\*Emerald (V)\*\* is the current", r"shipped in Emerald (V)", r"Emerald (V) ships", r"<title>[^<]*?(V)</title>",
                        r"<h[12]>(?:What is new in|Tests of|Known issues in) (V)</h[12]>", r"content=\"[^\"]*Emerald (V)[ .\"]", r"it does not say (V)"):
            names += re.findall(pattern.replace("V", r"\d+\.\d+\.\d+"), text)
        wrong += [f"{page.relative_to(ROOT).as_posix()}: {n}" for n in names if n != VERSION]
    assert not wrong, "\n".join(sorted(set(wrong)))


# Versions with a page under releases/tag, besides the one that is built. 1.3.1 and 1.3.2 are not among them: neither was published when the
# texts of 1.4.0 were written, so their changes stand in the README and in the release notes of 1.4.0.
PUBLISHED = {"0.5.67", "0.5.68", "1.0.0", "1.2.0", "1.3.0"}


def test_no_link_leads_to_a_release_that_may_not_exist():
    wrong = []
    for page in [ROOT / "README.md", ROOT / "docs/known-issues.md", *site_pages()]:
        for tag in re.findall(r"Emerald/releases/tag/v(\d+\.\d+\.\d+)", page.read_text(encoding="utf-8")):
            if tag not in PUBLISHED | {VERSION}:
                wrong.append(f"{page.relative_to(ROOT).as_posix()}: {tag}")
    assert not wrong, "\n".join(wrong)


def test_no_page_says_whether_1_3_1_and_1_3_2_were_published():
    # one of them may still go out before this version: a page that says "not published" is wrong from that day on
    wrong = []
    for page in [ROOT / "README.md", ROOT / "docs/known-issues.md", ROOT / "docs/precision/emerald-releases.md", *site_pages()]:
        text = re.sub(r"\s+", " ", page.read_text(encoding="utf-8").replace("&nbsp;", " "))
        for hit in re.finditer(r"[^|]{0,60}(?:unpublished|not published|never published)[^|]{0,40}", text):
            if re.search(r"1\.3\.[12]", hit[0]):
                wrong.append(f"{page.relative_to(ROOT).as_posix()}: {hit[0]}")
    assert not wrong, "\n".join(wrong)


# ---- the table of speeds stands in three places ----

def _number(cell: str) -> str:
    return re.search(r"\d[\d,.]*", re.sub(r"<[^>]+>|\*", "", cell))[0].replace(",", "")


def test_the_three_tables_of_speeds_have_the_same_figures():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").split("| | Ready | GPU memory |")[1].split("\n\n")[0].splitlines()[2:]
    home = re.findall(r'<tr data-model="[^"]+">(.+?)</tr>', (ROOT / "site/index.html").read_text(encoding="utf-8"))
    models = (ROOT / "site/models/index.html").read_text(encoding="utf-8")
    assert len(readme) == len(home) == 5
    columns = {"Essay": [], "New code": [], "Edited file, Python": [], "Edited file, C++": [], "Four code requests at once": [], "New document": []}
    for row, line in zip(readme, home):
        _, _name, _ready, _memory, essay, code, files, document, four, _ = row.split("|")[:10]
        python, cpp = files.replace("tok/s", "").split("/")
        want = [_number(c) for c in (essay, code, python, cpp, four, document)]
        assert want == [_number(c) for c in re.findall(r"<td[^>]*>(.+?)</td>", line)[:6]], row[:60]
        for name, figure in zip(columns, want):
            columns[name].append(figure)
    for name, want in columns.items():
        line = re.search(rf'<th role="rowheader" scope="row">{re.escape(name)}\b.*?</tr>|<th role="rowheader" scope="row">{re.escape(name)}<.*?</tr>', models)[0]
        assert want == re.findall(r'<span style="--v:[\d.]+">([\d.]+)(?:&nbsp;\(\*\))?</span>', line), name
        assert want == re.findall(r"--v:([\d.]+)", line), name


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


def test_no_gap_is_left_in_the_texts():
    # [[what is missing]] stands where the last round before a release gives the figure; README.md and docs/ go into the archive
    found = []
    for page in [ROOT / "README.md", ROOT / "docs/known-issues.md", ROOT / "docs/precision/emerald-releases.md", *site_pages()]:
        text = page.read_text(encoding="utf-8")
        found += [f"{page.relative_to(ROOT).as_posix()}:{text.count(chr(10), 0, hit.start()) + 1}: {hit[0]}" for hit in re.finditer(r"\[\[[^\[\]]+\]\]", text)]
    assert not found, "to be filled in:\n" + "\n".join(found)


def _bash() -> str | None:
    # on Windows the one of Git: what stands first on the PATH may be WSL's
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")
    if not git:
        return None
    home = Path(subprocess.run([git, "--exec-path"], capture_output=True, text=True, check=True).stdout.strip()).parents[2]
    return str(home / "bin/bash.exe") if (home / "bin/bash.exe").is_file() else None


def test_the_site_cannot_go_out_with_a_gap(tmp_path):
    # a gap passes the tests before the archive exists; the workflow that publishes the site refuses it. Its own command is run here, on a copy
    # of the site: it has to let the finished pages through (a picture or a font may hold the bytes @@) and stop at either kind of gap
    steps = yaml.safe_load((ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8"))["jobs"]["pack"]["steps"]
    names = [s["name"] for s in steps]
    guard = names.index("No page has a gap")
    assert guard < next(n for n, s in enumerate(steps) if "upload-pages-artifact" in s.get("uses", ""))
    bash = _bash()
    if not bash:
        pytest.skip("no bash here")
    shutil.copytree(ROOT / "site", tmp_path / "site")
    for page in (tmp_path / "site").rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        page.write_text(re.sub(r"@@[^@\n]+@@|\[\[[^\[\]]+\]\]", "filled in", text), encoding="utf-8")

    def run() -> subprocess.CompletedProcess:
        return subprocess.run([bash, "-e", "-c", steps[guard]["run"]], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", errors="replace")

    done = run()
    assert done.returncode == 0, "the finished site does not go out:\n" + done.stdout[-2000:] + done.stderr
    page = tmp_path / "site/install/index.html"
    whole = page.read_text(encoding="utf-8")
    # Ordinary syntax like a@@b or [[1], [2]] is not a placeholder and must not block publishing.
    for code in ("a@@b", "@@ -1,2 +1,3 @@", "[[1], [2]]", '[["a", "b"], ["c"]]', "[['x']]", "[[-1.5, 2], [3]]", "[[ 1, 2 ]]", "[[]]", "[[[0]]]",
                 '[["a", 1]]', "[[1, null], [true, 2]]", "[[1,\n2]]", '[["a", [1, 2]]]', "@@ -1 +1 @@ def f():", "@@ -1,2 +1,3 @@ class A:"):
        page.write_text(whole.replace("</main>", f"<p><code>{code}</code></p></main>"), encoding="utf-8")
        assert run().returncode == 0, f"non-placeholder syntax blocked publishing: {code}"
    # a gap may run over two lines, hold brackets of its own or have lost its end
    for gap in (SUM_GAP, "[[result: ...]]", "[[what is\nmissing]]", "[[\nthe figure]]", "[[result: [n] of 65]]", "[[65 of 65]]", "[[...]]",
                "@@SHA256-OF-1.3.2", "@@sha256@@", "@@1.3.2-SHA256@@", "@@1.3.2 SHA256@@", "@@ SHA256 @@", "@@sha256-of-1.3.2",
                "@@sha256 of 1.3.2@@", "@@_SHA_@@", "v@@version@@", '[["quoted" figure is missing]]', "[['quoted' figure is missing]]",
                "[[-- missing --]]", "[[- 5 % ?]]", "[[1.3.2: speed]]", "[[1.3.2]]", "[[3?]]", "[[7,110 tok/s]]", "[[65, the figure]]"):
        page.write_text(whole.replace("</main>", f"<p>{gap}</p></main>"), encoding="utf-8")
        assert gap in page.read_text(encoding="utf-8")
        assert run().returncode != 0, f"the site goes out with {gap}"
    # a search that fails has found nothing, which is not the same as no gap
    shutil.rmtree(tmp_path / "site")
    assert run().returncode != 0, "the site goes out though it could not be searched"


# What the update texts tell people to do, each tried as written (installer runs with stand-ins): the words that have to stand in both
# places, and words that sent people nowhere. installer/INSTALL.txt says the same in its own words.
FOLLOWED = {
    "back to the old version": (r"stop Emerald and run the installer in the old folder again\..{0,240}-SkipModel -Autostart",
        r"from its own folder"),
    "models that are a link to another drive": (r"If (?:the folder )?models in the old folder is a link to another drive, first make the same link in the new folder",
        None),
    "over the old folder": (r"copy everything (?:in|inside) (?:its|the) folder emerald-v[\d.]+-windows-arm64 into the old folder",
        rf"unzip (?:the new version|it|{re.escape(VERSION)})[^.]{{0,30}} over the old"),
    "the questions behind the list of models": (r"Press Enter at the questions that follow as well",
        None),
}


def test_the_steps_of_an_update_can_be_followed():
    wrong = []
    for name in ("README.md", "site/index.html", "site/install/index.html"):
        text = html.unescape(re.sub(r"<[^>]+>|[`*]", "", (ROOT / name).read_text(encoding="utf-8"))).replace("\u00a0", " ")
        text = re.sub(r"\s+", " ", text)
        for what, (needed, refused) in FOLLOWED.items():
            if name != "site/index.html" and not re.search(needed, text, re.IGNORECASE):
                wrong.append(f"{name} does not say it: {what}")
            if refused and (hit := re.search(refused, text, re.IGNORECASE)):
                wrong.append(f"{name}: {what}: {hit[0]}")
    assert not wrong, "\n".join(wrong)


def _entries() -> dict[str, str]:
    text = (ROOT / "docs/known-issues.md").read_text(encoding="utf-8")
    return {part.split('"')[0]: part.split("\n## ")[0] for part in text.split('### <a id="')[1:]}


def test_the_list_of_changed_replies_names_what_the_other_texts_name():
    entry = _entries()["changed-replies"]
    new = entry.split("new in 1.4.0")[1].split("In 1.3.2 and 1.3.1")[0]
    for change in ("drawn", "more than 8 bits", "reading of a Japanese word", "file_id", "tool", "format", "thinking_temperature", "/v1/responses"):
        assert change in new, change
    old = entry.split("In 1.3.2 and 1.3.1")[1].split("The others came with 1.3.0")[0]
    for change in ("Strict Open XML", "inputSchema", "Cascade-3", "Muse", "Qwen4", "transparent", "reasoning", "seed: -1"):
        assert change in old, change


# Entries of 1.3.2's list whose fault is repaired in 1.4.0. A page that brings one back says that a repaired fault is still there.
REPAIRED = {
    "thinking-temperature": r"also reaches the first words of the answer",
    "format-sampling": r"held to a format favor some values",
    "muse-tool-results": r"take the result of one tool for that of another",
    "cut-answer": r"does not say when an answer was cut off",
    "document-by-path": r"named by its path or address may have 32",
    "grey-16-bit": r"16 bits a pixel reach the model almost white",
    "scanned-pdf": r"read only in part, or not at all",
}


def test_a_repaired_fault_is_no_known_issue_any_more():
    entries, found = _entries(), []
    found += [f"docs/known-issues.md: {name}" for name in REPAIRED if name in entries]
    for page in [ROOT / "README.md", ROOT / "docs/known-issues.md", *site_pages()]:
        text = re.sub(r"\s+", " ", page.read_text(encoding="utf-8").replace("&nbsp;", " "))
        found += [f"{page.relative_to(ROOT).as_posix()}: {name}" for name, words in REPAIRED.items() if re.search(words, text)]
    # parts of entries that stay
    found += [f"docs/known-issues.md: {name}: {words}" for name, words in {
        "slower-cases": "When a limit ends the thinking",             # every pass of a reply has the second source of copies now
        "office-files": "furigana",                                   # the reading above a Japanese word is left out
        "video": "Muse refuses clips",                                # long clips in large pictures are read
        "video-holds-others": "nothing else runs meanwhile",          # running replies get a third of the time
    }.items() if words in entries[name]]
    assert not found, "\n".join(found)


def test_what_people_can_still_meet_is_in_the_list():
    entries = _entries()
    for name, words in {"mistral5-late-system": "confirmation", "qwen4-foreign-words": '"script-filter": "auto"', "pdf-drawings": "Charts",
                        "slow-gpu-clock": "Emerald tells you", "video": "10 minutes", "office-files": "Footnotes"}.items():
        assert name in entries, name
        assert words in entries[name], f"{name}: {words}"


def test_nobody_is_told_to_rename_the_file_of_counts_and_prices():
    # the server moves it by itself since 1.4.0; a file renamed by hand still works, but the long list of names is gone
    for name in ("README.md", "site/index.html", "site/install/index.html", "installer/INSTALL.txt"):
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>|[`*]", "", (ROOT / name).read_text(encoding="utf-8")))
        assert not re.search(r"basalt_config\.totals\.[a-z0-9.]{4,}\.json|rename the (?:totals )?file", text), name
        if name != "site/index.html":
            assert re.search(r"counts and prices(?: of Pricing and totals)? along by itself", text), name


def test_every_count_of_the_known_issues_is_right():
    # the release notes are not in the repository; a page here that counts the entries of this version has to count right
    count = len(_entries())
    for page in [ROOT / "README.md", *site_pages()]:
        for hit in re.finditer(r"(\d+) (?:known issues|entries) (?:in|of) (\d+\.\d+\.\d+)", page.read_text(encoding="utf-8")):
            assert hit[2] != VERSION or int(hit[1]) == count, f"{page.relative_to(ROOT).as_posix()}: {hit[0]}, the list has {count}"


# What the wave's own tests showed and the texts of 1.4.0 first said too kindly: (the words an entry needs, words it must not have)
SHOWN = {
    "memory-limit": (("Qwen4's engine ended at all five moments", "Muse's at two of five"), ("a refusal usually costs only",)),
    "full-gpu": (("mostly GPU memory that was refused first",), ("We read this in the code and never saw it",)),
    "video-holds-others": (("0.5 with Qwen4", "2.3 with Muse", "3 seconds with Muse", "also while their own files are fetched", "0.9 seconds with Qwen4", "5 to 9 seconds for each"),
                           ("0.2 with Qwen4", "1.9 with Muse", "0.8 seconds with Qwen4")),
    "changed-replies": (("On Qwen4 and Mistral 5 a chat that now goes on from a kept place", "`script-filter` switched on"), ()),
    "pdf-drawings": (("the letters themselves are drawn as lines", "such as a logo"), ()),
    "slow-gpu-clock": (("nothing on battery and in the first minute",), ()),
    "office-files": (("Footnotes, endnotes, comments, page headers and footers of a Word file",), ()),
    "mistral5-repeat": (("Cascade-3",), ()),
    "tool-tags-in-files": (("misspelled",), ()),
}


@pytest.mark.parametrize("name", SHOWN)
def test_an_entry_says_what_our_own_tests_showed(name):
    entry, (needed, refused) = _entries()[name], SHOWN[name]
    assert not [words for words in needed if words not in entry]
    assert not [words for words in refused if words in entry]


# Two repairs of 1.4.0 that people meet in everyday use, and sentences that the finished archive does not keep.
def test_the_changes_of_1_4_0_name_the_two_repairs_of_wrong_texts():
    row = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if line.startswith("| Changed in 1.4.0 |"))
    home = (ROOT / "site/index.html").read_text(encoding="utf-8").split('id="since"')[1].split('id="since-132"')[0]
    for name, text in (("README.md", row), ("site/index.html", home)):
        assert re.search(r"empty value", text), f"{name}: Qwen4's calls with an empty value"
        assert re.search(r"Cascade-3[^.]*sent again", text), f"{name}: Cascade-3 and a question that is sent again"


def test_no_figure_that_only_the_finished_archive_or_the_day_can_give():
    # Muse is told the day's date: its count of right calls moves by one or two, so the sum of the five models does too
    row = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if line.startswith("| Tested on ARM64, 1.4.0 |"))
    home = (ROOT / "site/index.html").read_text(encoding="utf-8").split("Tests of 1.4.0")[1].split("</ul>")[0]
    for name, text in (("README.md", row), ("site/index.html", home)):
        assert re.search(r"about 565", text) and "date" in text, name
        assert "faster on average" not in text, name
        assert not re.search(r"within \d+%", text), f"{name}: a limit of speed that this archive's own test has not shown yet"


def test_a_saved_chat_names_basalts_version_not_emeralds():
    # the page knows Basalt's number only, and the saved file says so
    for page in [ROOT / "README.md", *site_pages()]:
        text = re.sub(r"\s+", " ", page.read_text(encoding="utf-8"))
        assert not re.search(r"the date and the Emerald version", text), page.relative_to(ROOT).as_posix()


def _new_in_1_4_0() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8").split("### What is new (1.4.0)")[1].split("\n### ")[0]
    return re.sub(r"\s+", " ", text)


def test_wrong_answers_before_and_after_a_repair_are_counted_over_the_same_requests():
    # 4 of 12 lists were wrong before; the 20 of the run after it are these 12 and 8 short prompts that were right before too
    row = re.search(r"Cascade-3 mixed up details.*?(?= - )", _new_in_1_4_0())[0]
    assert re.search(r"\b4 of 12\b", row) and re.search(r"none of (?:the|these) 12\b", row), row


def test_no_development_figure_is_said_to_come_from_the_finished_version():
    # the archive that holds this README is built after it was written
    assert "finished version" not in _new_in_1_4_0()


def test_a_large_photo_is_not_promised_the_pause_of_a_page():
    # measured on Qwen4: 8.7 and 9.8 megapixels, 5 to 9 seconds; a plan in A1, 32. It takes up to 16.8 megapixels, and the time grows faster than the
    # picture, so the photo of a newer phone is as much work as the plan
    for name, text in (("README.md", _new_in_1_4_0()), ("docs/known-issues.md", _entries()["video-holds-others"])):
        assert "each large photo" not in text, name
        assert re.search(r"up to about 30 seconds[^.]*17 megapixels", text), name


@pytest.mark.parametrize("figure", ("21 of 34", "4 of 12"))
def test_figures_of_an_earlier_build_of_1_4_0_say_so(figure):
    # the section compares with 1.3.2, which was not measured for these two faults
    sentence = next(part for part in _new_in_1_4_0().split(". ") if figure in part)
    assert "earlier build of 1.4.0" in sentence, sentence


def test_the_page_of_the_known_issues_shows_no_markdown():
    # the site's list turns only links that begin with https:// into links; any other would stand there as it is typed
    for name in ("site/index.html", "site/known-issues/index.html"):
        assert not re.findall(r"\[[^\]\n]+\]\([^)\n]+\)", (ROOT / name).read_text(encoding="utf-8")), name
