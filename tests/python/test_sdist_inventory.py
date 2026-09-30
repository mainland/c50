# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The source distribution checker requires metadata at the package root."""

from __future__ import annotations

import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[1] / "check_sdist.py"


@pytest.mark.parametrize(
    ("metadata_path", "error"),
    [
        ("c50-1.0/PKG-INFO", ""),
        ("elsewhere/PKG-INFO", "sdist has more than one archive root"),
        ("PKG-INFO", "member outside the sdist root: PKG-INFO"),
        (None, "missing generated file in sdist: PKG-INFO"),
    ],
)
def test_metadata_location(
    tmp_path: Path, metadata_path: str | None, error: str
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "source.py").touch()
    subprocess.run(["git", "add", "--", "source.py"], cwd=tmp_path, check=True)
    archive_path = tmp_path / "c50.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.addfile(tarfile.TarInfo("c50-1.0/source.py"))
        if metadata_path is not None:
            archive.addfile(tarfile.TarInfo(metadata_path))

    result = subprocess.run(
        [sys.executable, "-I", str(CHECKER), str(archive_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if error:
        assert result.returncode == 1
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr


def add_special(
    archive: tarfile.TarFile, name: str, kind: bytes, target: str = ""
) -> None:
    member = tarfile.TarInfo(name)
    member.type = kind
    member.linkname = target
    archive.addfile(member)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("control", ""),
        ("directory", ""),
        ("duplicate-metadata", "repeated member in sdist: c50-1.0/PKG-INFO"),
        ("duplicate-source", "repeated member in sdist: c50-1.0/source.py"),
        (
            "symlink",
            "neither a directory nor a regular file: c50-1.0/extra",
        ),
        (
            "hardlink",
            "neither a directory nor a regular file: c50-1.0/extra",
        ),
        (
            "fifo",
            "neither a directory nor a regular file: c50-1.0/extra",
        ),
        (
            "symlink-over-source",
            "neither a directory nor a regular file: c50-1.0/source.py",
        ),
        (
            "hardlink-over-source",
            "neither a directory nor a regular file: c50-1.0/source.py",
        ),
        (
            "fifo-over-source",
            "neither a directory nor a regular file: c50-1.0/source.py",
        ),
    ],
)
def test_member_kinds(tmp_path: Path, case: str, error: str) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "source.py").touch()
    subprocess.run(["git", "add", "--", "source.py"], cwd=tmp_path, check=True)
    archive_path = tmp_path / "c50.tar.gz"
    root = "c50-1.0/"
    kinds = {
        "symlink": tarfile.SYMTYPE,
        "hardlink": tarfile.LNKTYPE,
        "fifo": tarfile.FIFOTYPE,
    }
    with tarfile.open(archive_path, "w:gz") as archive:
        if case.endswith("-over-source"):
            add_special(
                archive,
                root + "source.py",
                kinds[case.removesuffix("-over-source")],
                "PKG-INFO",
            )
        else:
            archive.addfile(tarfile.TarInfo(root + "source.py"))
        archive.addfile(tarfile.TarInfo(root + "PKG-INFO"))
        if case == "directory":
            add_special(archive, root + "docs", tarfile.DIRTYPE)
        elif case == "duplicate-metadata":
            archive.addfile(tarfile.TarInfo(root + "PKG-INFO"))
        elif case == "duplicate-source":
            archive.addfile(tarfile.TarInfo(root + "source.py"))
        elif case in kinds:
            add_special(archive, root + "extra", kinds[case], "source.py")

    result = subprocess.run(
        [sys.executable, "-I", str(CHECKER), str(archive_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if error:
        assert result.returncode == 1
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr
