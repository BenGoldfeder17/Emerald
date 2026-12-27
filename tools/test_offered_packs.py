"""`basalt doctor --report` names a model only when its file is one the installer offers: data/offered-packs.txt, which is built
into the engine, holds the installer's file names (installer/common.ps1)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_report_knows_the_installers_models():
    names = (ROOT / "data" / "offered-packs.txt").read_text(encoding="ascii").split()
    text = (ROOT / "installer" / "common.ps1").read_text(encoding="utf-8-sig")
    offered = re.findall(r'^\s*FileName\s*=\s*"([^"]+)\.basalt"', text, re.MULTILINE)
    assert offered and names == offered
