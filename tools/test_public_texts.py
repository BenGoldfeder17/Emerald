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
    "no sign of life while pictures are read or a model loads (video-holds-others)": r"request that waits hears something",
    "a very long chat needs free RAM (long-chat-save)": r"so a restart no longer means|very long Muse chats are saved\.\*\*|Muse saves very long chats too\.",
    "documents change the text of a saved chat too (pictures-read-again)": r"only (?:to )?Qwen4 chats with a transparent picture",
    "the list of what is read again is open (pictures-read-again)": r"Chats that hold none of this go on|reads differently: a transparent picture",
    "26 tokens a second is each of two replies of Muse side by side; one alone writes 34 to 41": r"alone each writes about 26",
    "behind a block with three backticks around others they are still text (cascade3-calls-in-blocks)": r"every (?:tool )?call behind a code block arrives|Behind a block that shows other code blocks none did\.(?! Now they do when)",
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
    "1.3.1": "e884b4390269ecb763011a57e5148cd0a7f151c28ca67497cbebfc83b3bd2003",   # unpublished internal build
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
        wrong += [f"{page.relative_to(ROOT).as_posix()}: {n}" for n in names if n != VERSION]
    assert not wrong, "\n".join(sorted(set(wrong)))


# Versions with a page under releases/tag, besides the one that is built. 1.3.1 is not among them: it was not published when the texts of
# 1.3.2 were written, so its changes stand in the README and in the release notes of 1.3.2.
PUBLISHED = {"0.5.67", "0.5.68", "1.0.0", "1.2.0", "1.3.0"}


def test_no_link_leads_to_a_release_that_may_not_exist():
    wrong = []
    for page in [ROOT / "README.md", ROOT / "docs/known-issues.md", *site_pages()]:
        for tag in re.findall(r"Emerald/releases/tag/v(\d+\.\d+\.\d+)", page.read_text(encoding="utf-8")):
            if tag not in PUBLISHED | {VERSION}:
                wrong.append(f"{page.relative_to(ROOT).as_posix()}: {tag}")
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
        r"unzip (?:the new version|it|1\.3\.2)[^.]{0,30} over the old"),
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


def test_the_list_of_changed_replies_names_what_the_other_texts_name():
    entry = (ROOT / "docs/known-issues.md").read_text(encoding="utf-8").split('<a id="changed-replies">')[1].split("\n### ")[0]
    new = entry.split("new in 1.3.2")[1].split("The others came with 1.3.0")[0]
    for change in ("Strict Open XML", "inputSchema", "Cascade-3", "Muse", "Qwen4", "transparent", "reasoning", "seed: -1"):
        assert change in new, change
