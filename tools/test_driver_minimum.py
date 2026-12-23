"""The least NVIDIA driver release is one number: the engine's (cmake/doctor.cmake, `basalt doctor`), the platform
page's and the installer's copy (installer/common.ps1) are the same."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def engine_least_on_windows_arm64() -> str:
    text = (ROOT / "cmake" / "doctor.cmake").read_text(encoding="utf-8")
    found = re.search(r'if\(WIN32 AND BASALT_ARM64\)\s*\n\s*set\(BASALT_MIN_DRIVER "([0-9.]+)"\)', text)
    assert found, "cmake/doctor.cmake no longer sets BASALT_MIN_DRIVER for Windows on Arm"
    return found[1]


def test_the_platform_page_names_it():
    text = (ROOT / "docs" / "platforms.md").read_text(encoding="utf-8")
    assert f"({engine_least_on_windows_arm64()} " in text


def test_the_installer_has_the_same_number():
    text = (ROOT / "installer" / "common.ps1").read_text(encoding="utf-8-sig")
    found = re.search(r'^\$script:MinDriver\s*=\s*"([0-9.]+)"', text, re.MULTILINE)
    if not found:
        pytest.skip("installer/common.ps1 names no least driver release")
    assert found[1] == engine_least_on_windows_arm64()
