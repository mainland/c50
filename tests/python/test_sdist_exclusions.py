# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The sdist checker expects the files that the build omits."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_sdist

ROOT = Path(__file__).resolve().parents[2]


def pattern_regex(pattern: str) -> re.Pattern[str]:
    # A `**` in an `sdist.exclude` pattern crosses directories.
    parts = re.split(r"(\*\*|\*)", pattern)
    translated = "".join(
        ".*" if part == "**" else "[^/]*" if part == "*" else re.escape(part)
        for part in parts
    )
    return re.compile(translated + r"\Z")


def tracked_files() -> list[str]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a Git checkout")
    listing = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [name for name in listing.split("\0") if name]


def test_excluded_files_match_the_build_configuration() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    patterns = [
        pattern_regex(pattern)
        for pattern in project["tool"]["scikit-build"]["sdist"]["exclude"]
    ]

    def omitted(name: str) -> bool:
        return any(pattern.match(name) for pattern in patterns)

    # The retained release result is tracked only in a release, so EXCLUDED may
    # name files that the checkout lacks.
    assert {name for name in tracked_files() if omitted(name)} <= (
        check_sdist.EXCLUDED
    )
    assert all(omitted(name) for name in check_sdist.EXCLUDED)
