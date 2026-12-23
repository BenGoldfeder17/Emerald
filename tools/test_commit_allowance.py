"""What Windows and the other programs keep of RAM plus page file beside Emerald is one number: what the engine leaves free
when it fills memory nobody uses (kOtherProgramsCommit), what the installer checks the page file with, and what the
page about the laptop says."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def engine_gib() -> int:
    text = (ROOT / "include" / "basalt" / "platform" / "memory.hpp").read_text(encoding="utf-8")
    found = re.search(r"kOtherProgramsCommit = (\d+)ull << 30;", text)
    assert found, "memory.hpp no longer sets kOtherProgramsCommit in GiB"
    return int(found[1])


def test_the_installer_sets_the_same_aside():
    text = (ROOT / "installer" / "install-memory.ps1").read_text(encoding="utf-8-sig")
    found = re.search(r"^\$script:OtherCommitMiB = (\d+) \* 1024", text, re.MULTILINE)
    assert found, "installer/install-memory.ps1 no longer sets $script:OtherCommitMiB"
    assert int(found[1]) == engine_gib()


def test_the_loan_of_the_table_keeps_it():
    text = (ROOT / "include" / "basalt" / "ngram" / "table_loan.hpp").read_text(encoding="utf-8")
    assert "host_keep = platform::kOtherProgramsCommit;" in text


def test_the_page_about_the_laptop_says_it():
    text = (ROOT / "docs" / "arm64.md").read_text(encoding="utf-8")
    section = text.split("### The page file", 1)[1].split("\n### ", 1)[0].split("\n## ", 1)[0]
    assert section.count(f"{engine_gib()} GiB") >= 2
