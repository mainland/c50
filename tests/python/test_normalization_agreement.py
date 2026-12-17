# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The two output normalizations strip the same trailing characters."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import compare

TESTS = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    shutil.which("sed") is None, reason="sed is not installed"
)

# Trailing bytes that include each white-space character that the C locale
# defines, the control characters next to them, and non-ASCII bytes.
LINES = [
    "plain",
    "tail \t\v\f\r",
    "x\x1c",
    "x\x1d ",
    "x\x1e\t",
    "x\x1f",
    "x\x1f \x1f",
    "x\x85",
    "x\u00a0",
    "x\u2003 ",
    " lead",
]


def script_expression() -> str:
    # The trailing-space expression of `tests/test_cli.sh`.
    text = (TESTS / "test_cli.sh").read_text()
    match = re.search(r"-e '(s/\[\[:space:\]\]\*\$//)'", text)
    assert match, "the trailing-space expression moved"
    return match.group(1)


def run_script(text: str) -> list[str]:
    stripped = subprocess.run(
        ["sed", "-e", script_expression()],
        input=text.encode("utf-8", errors="surrogateescape"),
        env={"LC_ALL": "C"},
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8", errors="surrogateescape")
    return stripped.split("\n")


def is_gnu_sed() -> bool:
    # BSD sed rejects --version. BusyBox accepts it but prints a line that does
    # not start with this prefix.
    version = subprocess.run(
        ["sed", "--version"], capture_output=True, text=True, check=False
    )
    return version.returncode == 0 and version.stdout.startswith(
        "sed (GNU sed)"
    )


def test_trailing_characters_match_the_script() -> None:
    text = "\n".join(LINES) + "\n"
    assert compare.normalize_output(text) == run_script(text)


def test_nul_byte_matches_gnu_sed() -> None:
    # GNU sed keeps a NUL byte, as normalize_output does. BSD sed on macOS
    # drops it.
    if not is_gnu_sed():
        pytest.skip("only GNU sed keeps a NUL byte in a line")
    text = "x\x00\n"
    assert compare.normalize_output(text) == run_script(text) == ["x\x00", ""]
