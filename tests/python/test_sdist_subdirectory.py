# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The source distribution checker reads the top level of the checkout."""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

CHECKER = Path(__file__).resolve().parents[1] / "check_sdist.py"


def test_run_from_a_subdirectory(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "check.py").touch()
    (tmp_path / "source.py").touch()
    subprocess.run(
        ["git", "add", "--", "source.py", "tests/check.py"],
        cwd=tmp_path,
        check=True,
    )
    archive_path = tmp_path / "c50.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for name in ("source.py", "tests/check.py", "PKG-INFO"):
            archive.addfile(tarfile.TarInfo("c50-1.0/" + name))

    result = subprocess.run(
        [sys.executable, "-I", str(CHECKER), str(archive_path)],
        cwd=tmp_path / "tests",
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
