#!/usr/bin/env python3
"""Run the benchmark smoke suite and check its result and report.

The suite builds the command-line program from this checkout and trains with
with the installed or ``PYTHONPATH`` c50 package, so it needs CMake, a C++
compiler, NumPy, pandas, and scikit-learn. It runs on POSIX systems only.

The benchmark driver records the Git revision of the source, so the suite needs
the source tree to be the top level of a Git checkout. The script exits with
status 77 otherwise, including for a tree extracted inside another checkout.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


def is_checkout_root() -> bool:
    """Check that the source tree is itself a Git checkout.

    A source tree extracted below an unrelated checkout does not count, because
    Git would report the revision of that enclosing checkout.

    Returns:
        Whether the top level of the enclosing checkout is the source tree.
    """
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=REPOSITORY,
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return False
    return Path(top).resolve() == REPOSITORY


def main() -> None:
    if not is_checkout_root():
        print("not a Git checkout", file=sys.stderr)
        sys.exit(77)
    with tempfile.TemporaryDirectory(prefix="c50-benchmark-smoke-") as scratch:
        scratch_path = Path(scratch)
        output = scratch_path / "results" / "smoke.json"
        subprocess.run(
            [
                sys.executable,
                str(REPOSITORY / "benchmarks" / "run.py"),
                "--suite",
                "smoke",
                "--installed-python",
                "--allow-dirty",
                "--jobs",
                "2",
                "--cache",
                os.path.relpath(scratch_path / "cache"),
                "--work",
                os.path.relpath(scratch_path / "work"),
                "--output",
                str(output),
            ],
            check=True,
        )
        result = json.loads(output.read_text())
        report = subprocess.run(
            [
                sys.executable,
                str(REPOSITORY / "benchmarks" / "report.py"),
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        portable = scratch_path / "portable.json"
        result["machine"].update(
            cpu=None, cpu_governor=None, memory_bytes=None
        )
        portable.write_text(json.dumps(result))
        portable_report = subprocess.run(
            [
                sys.executable,
                str(REPOSITORY / "benchmarks/report.py"),
                str(portable),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "an unreported CPU" in portable_report
        assert "frequency governor" not in portable_report
        assert "GiB of memory" not in portable_report
        pending = scratch_path / "pending.md"
        pending.write_text(
            "<!-- begin generated benchmark results -->\n\n"
            "No release result has been retained yet.\n\n"
            "<!-- end generated benchmark results -->\n"
        )
        pending_check = [
            sys.executable,
            str(REPOSITORY / "benchmarks/report.py"),
            str(scratch_path / "missing.json"),
            "--check",
            str(pending),
        ]
        subprocess.run(
            pending_check, check=True, capture_output=True, text=True
        )
        pending.write_text(
            pending.read_text().replace(
                "No release result has been retained yet.",
                "Measured results are here.",
            )
        )
        stale = subprocess.run(
            pending_check, capture_output=True, text=True, check=False
        )
        assert stale.returncode == 1
        assert "is missing" in stale.stderr

    assert result["format_version"] == 2
    assert result["suite"] == "smoke"
    assert [c["classifier"] for c in result["comparisons"]] == [
        "tree",
        "rules",
        "boost",
    ]
    for comparison in result["comparisons"]:
        assert comparison["same_classifier"], comparison["classifier"]
        (sample,) = comparison["samples"]["c50"]
        assert sample["wall_seconds"] > 0
        assert sample["peak_rss_bytes"] > 0
    assert [w["ties"] for w in result["workers"]] == ["reference", "stable"]
    for scaling in result["workers"]:
        assert scaling["same_classifier"], scaling["ties"]
        assert sorted(scaling["samples"]) == ["1", "2"]
    assert (
        "| synthetic-2000x12-c2 (2,000 rows, 12 attributes, 3 classes) "
        "| tree |" in report
    )
    assert "### Split workers and tie order" in report
    assert [e["classifier"] for e in result["estimator"]] == [
        "tree",
        "rules",
        "boost",
    ]
    for row in result["estimator"]:
        assert row["same_predictions"], row["classifier"]
        for interface in ("native", "estimator"):
            (sample,) = row["samples"][interface]
            assert sample["fit_seconds"] > 0
            assert sample["predict_seconds"] > 0
    assert "### Python estimator and low-level interface" in report
    assert len(result["source"]["commit"]) == 40
    assert result["source"]["commit"][:7] not in report


if __name__ == "__main__":
    main()
