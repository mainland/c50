# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The benchmark builds Release 2.07 through the reference build script."""

from __future__ import annotations

import io
import os
import stat
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

import run

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the benchmark requires Linux or macOS"
)

FAKE_GCC = """#!/bin/sh
# Record the arguments of each compile, and write the output file.
if test "$1" = --version; then
    echo "fake gcc 1.0"
    exit 0
fi
printf '%s\\n' "$*" >> "$FAKE_GCC_LOG"
while test $# -gt 0; do
    if test "$1" = -o; then
        echo program > "$2"
    fi
    shift
done
"""


def make_archive(path: Path) -> None:
    files = {
        "Makefile": "src =\\\n\ta.c\n\nall:\n",
        "defns.i": "int defns;\n",
        "a.c": "int main(void) { return 0; }\n",
    }
    with tarfile.open(path, "w:gz") as bundle:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))


def install(directory: Path, name: str, text: str) -> None:
    program = directory / name
    program.write_text(text)
    program.chmod(program.stat().st_mode | stat.S_IXUSR)


def test_both_builds_apply_the_platform_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    install(tools, "gcc", FAKE_GCC)
    install(tools, "uname", "#!/bin/sh\necho Darwin\n")
    log = tmp_path / "gcc.log"
    archive = tmp_path / "C50.tgz"
    make_archive(archive)
    monkeypatch.setattr(run, "ARCHIVE_SHA256", run.sha256(archive))
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GCC_LOG", str(log))
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    built = run.build_reference(archive, tmp_path / "work")

    assert set(built["programs"]) == {"reference", "reference_o3"}
    compiles = log.read_text().splitlines()
    assert len(compiles) == 2
    for command in compiles:
        assert "-Dfinite=isfinite" in command.split()
    flags = [command.split() for command in compiles]
    assert "-ffloat-store" in flags[0]
    assert "-ffloat-store" not in flags[1]
    for command in compiles:
        assert "-ffp-contract=off" in command.split()
    # The provenance record names the flags that the compiler received.
    for name, received in zip(
        ("reference", "reference_o3"), flags, strict=True
    ):
        passed = [
            flag
            for flag in received
            if flag.startswith("-") and flag not in {"-o", "-I.", "-lm"}
        ]
        recorded = built["records"][name]["command"].split()
        assert recorded[0] == "gcc"
        assert recorded[1:] == passed
