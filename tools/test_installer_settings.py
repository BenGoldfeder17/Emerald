"""The installer's own lists of settings against the server's: it takes a file of an older version along (installer/install-old.ps1)."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import flag_table  # noqa: E402
from serve.config import REMOVED_SETTINGS  # noqa: E402

SCRIPT = (ROOT / "installer" / "install-old.ps1").read_text(encoding="utf-8")


def listed(name: str) -> set[str]:
    """The strings of `$script:NAME = "a", "b", ...`, which may go on over several lines."""
    return set(re.findall(r'"([^"]+)"', re.search(rf'^\$script:{name} = ((?:"[^"]+",?\s*)+)', SCRIPT, re.M)[1]))


def test_it_leaves_out_what_the_server_ignores():
    assert listed("GoneSettings") == set(REMOVED_SETTINGS)


def test_it_knows_every_setting_that_names_a_file():
    """A relative path of the old folder has to become a full one. A new setting of that kind has to be added to the list."""
    found = set()
    for section in ("server", "engine"):
        for name, entry in flag_table.load()[section].items():
            facts = flag_table.facts(entry)
            if facts.get("scope") != "command-line" and (facts.get("path") or re.search(r"\b(FILE|DIR|PATH)\b", str(facts.get("value", "")))
                                                         or re.match(r"(file|directory|folder|path)\b", entry.get("doc", {}).get("type", ""))):
                found.add(name)
    assert listed("PathSettings") == found - {"model"}
