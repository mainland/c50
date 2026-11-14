# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check that a source distribution holds exactly the tracked source files.

Usage: python tests/check_sdist.py <sdist.tar.gz>

Run it from any directory of a Git checkout of the revision that built the
sdist. The archive must have one top-level directory containing the generated
PKG-INFO and every tracked file unless EXCLUDED names it, each as exactly one
regular member. Every other member must be a directory. EXCLUDED lists the
intended omissions from sdist.exclude in pyproject.toml.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile

# Tracked files that sdist.exclude in pyproject.toml deliberately omits. The
# retained release benchmark result is tracked for the performance tables and
# stays out of the archive.
EXCLUDED: set[str] = {"benchmarks/results/release.json"}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    archive_root = ""
    members: set[str] = set()
    seen: set[str] = set()
    problems: list[str] = []
    with tarfile.open(sys.argv[1]) as archive:
        for member in archive:
            root, _, relative_name = member.name.partition("/")
            if root in {"", ".", ".."} or (
                not relative_name and not member.isdir()
            ):
                print(
                    f"member outside the sdist root: {member.name}",
                    file=sys.stderr,
                )
                return 1
            if archive_root and root != archive_root:
                print(
                    f"sdist has more than one archive root: "
                    f"{archive_root}, {root}",
                    file=sys.stderr,
                )
                return 1
            archive_root = root
            identity = relative_name.rstrip("/")
            if identity in seen:
                problems.append(f"repeated member in sdist: {member.name}")
            seen.add(identity)
            if member.isfile():
                members.add(relative_name)
            elif not member.isdir():
                problems.append(
                    f"member of sdist is neither a directory nor a regular "
                    f"file: {member.name}"
                )
    top_level = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.rstrip("\n")
    # From a subdirectory, `git ls-files` lists only the files below it, with
    # names relative to it, but the archive members are relative to the top.
    tracked = set(
        subprocess.run(
            ["git", "ls-files", "-z"],
            check=True,
            cwd=top_level,
            capture_output=True,
            text=True,
        ).stdout.split("\0")
    ) - {""}
    metadata = "PKG-INFO"
    missing_metadata = metadata not in members
    unexpected = sorted(members - tracked - {metadata})
    missing = sorted(tracked - members - EXCLUDED)
    for problem in problems:
        print(problem, file=sys.stderr)
    for name in unexpected:
        print(f"untracked file in sdist: {name}", file=sys.stderr)
    for name in missing:
        print(f"tracked file missing from sdist: {name}", file=sys.stderr)
    if missing_metadata:
        print(f"missing generated file in sdist: {metadata}", file=sys.stderr)
    if problems or unexpected or missing or missing_metadata:
        return 1
    print(f"sdist holds the {len(members) - 1} tracked files and PKG-INFO")
    return 0


if __name__ == "__main__":
    sys.exit(main())
