#!/usr/bin/env python3
# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate the datasets of the Release 2.07 comparison.

Each dataset is a stem with a `.names` file, a `.data` file, a `.test` file,
and optionally a `.costs` file. The generator uses only the standard library
and fixed seeds, so every run writes the same bytes on every platform.

usage: generate.py OUTPUT_DIRECTORY
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Dataset:
    """Files of one generated dataset, keyed by extension.

    Attributes:
        stem: Filename stem shared by the dataset files.
        files: Contents of the generated files keyed by extension.
    """

    stem: str
    files: dict[str, str]


def _value(rng: random.Random, number: float, missing: float) -> str:
    if rng.random() < missing:
        return "?"
    return f"{number:.2f}"


def _rows_mixed(rng: random.Random, count: int, weighted: bool) -> str:
    """Rows of a four-class dataset with every attribute kind.

    Args:
        rng: Random generator for features, class noise, and missing values.
        count: Number of cases to generate.
        weighted: Include a case-weight field in each row.

    Returns:
        Generated cases as newline-delimited C5.0 data.
    """
    groups = ["a", "b", "c", "d", "e"]
    sizes = ["small", "medium", "large", "huge"]
    colors = ["red", "green", "blue", "cyan", "pink", "gray", "gold", "teal"]
    lines = []
    for _ in range(count):
        x1 = rng.gauss(5.0, 2.5)
        x2 = rng.gauss(0.0, 1.0)
        x3 = rng.uniform(0.0, 10.0)
        group = rng.choice(groups)
        size = rng.choice(sizes)
        color = rng.choice(colors)
        score = x1 + 2.0 * x2 + sizes.index(size) + rng.gauss(0.0, 0.8)
        if group in ("a", "b"):
            score -= 3.0
        if color in ("red", "blue", "gold"):
            score += 2.0
        if score < 3.0:
            label = "low"
        elif score < 6.0:
            label = "mid"
        elif score < 9.0:
            label = "high"
        else:
            label = "top"
        # x2 does not apply to group "e".
        x2_field = "N/A" if group == "e" else _value(rng, x2, 0.06)
        fields = [
            _value(rng, x1, 0.05),
            x2_field,
            _value(rng, x3, 0.10),
            "?" if rng.random() < 0.05 else group,
            "?" if rng.random() < 0.05 else size,
            color,
            f"{rng.gauss(0.0, 1.0):.2f}",
            f"{rng.gauss(0.0, 1.0):.2f}",
            f"{rng.gauss(0.0, 1.0):.2f}",
            f"{rng.choice([0.5, 1.0, 1.5, 2.0, 3.0]):.1f}",
            label,
        ]
        if not weighted:
            del fields[9]
        lines.append(",".join(fields))
    return "\n".join(lines) + "\n"


_NAMES_UNWEIGHTED = """\
low, mid, high, top.

x1: continuous.
x2: continuous.
x3: continuous.
group: a, b, c, d, e.
size: [ordered] small, medium, large, huge.
color: red, green, blue, cyan, pink, gray, gold, teal.
noise1: continuous.
noise2: continuous.
noise3: continuous.
{weight}spread := x1 - x3.
big := x1 > 5.
"""

_NAMES_MIXED = _NAMES_UNWEIGHTED.format(weight="case weight: continuous.\n")
_NAMES_PLAIN = _NAMES_UNWEIGHTED.format(weight="")

_COSTS_MIXED = """\
mid, low: 2
high, low: 4
top, low: 6
low, mid: 3
high, mid: 2
top, mid: 3
low, high: 5
mid, high: 2
top, high: 2
low, top: 8
mid, top: 4
high, top: 2
"""


def _rows_binary(rng: random.Random, count: int) -> str:
    """Rows of a two-class dataset with noisy continuous attributes.

    Args:
        rng: Random generator for features, class noise, and missing values.
        count: Number of cases to generate.

    Returns:
        Generated cases as newline-delimited C5.0 data.
    """
    lines = []
    for _ in range(count):
        values = [rng.gauss(0.0, 1.0) for _ in range(6)]
        flag = rng.choice(["yes", "no"])
        score = (
            values[0]
            + 0.8 * values[1]
            - 0.5 * values[2]
            + (1.0 if flag == "yes" else -1.0)
            + rng.gauss(0.0, 1.2)
        )
        label = "pos" if score > 0.3 else "neg"
        fields = [_value(rng, v, 0.03) for v in values]
        fields.append(flag)
        fields.append(label)
        lines.append(",".join(fields))
    return "\n".join(lines) + "\n"


_NAMES_BINARY = """\
neg, pos.

v1: continuous.
v2: continuous.
v3: continuous.
v4: continuous.
v5: continuous.
v6: continuous.
flag: yes, no.
"""

_COSTS_BINARY = """\
pos, neg: 4
neg, pos: 1
"""


def _rows_discrete(rng: random.Random, count: int) -> str:
    """Rows of a three-class dataset with only discrete attributes.

    Args:
        rng: Random generator for features, class noise, and missing values.
        count: Number of cases to generate.

    Returns:
        Generated cases as newline-delimited C5.0 data.
    """
    lines = []
    for _ in range(count):
        a = rng.choice("pqrs")
        b = rng.choice(["one", "two", "three"])
        c = rng.choice(["u", "v", "w", "x", "y", "z"])
        score = "pqrs".index(a) + ["one", "two", "three"].index(b)
        score += 2 if c in ("u", "w") else 0
        score += rng.randrange(3)
        label = ["alpha", "beta", "gamma"][min(score // 3, 2)]
        fields = [
            "?" if rng.random() < 0.08 else a,
            "N/A" if b == "three" and rng.random() < 0.3 else b,
            "?" if rng.random() < 0.08 else c,
            label,
        ]
        lines.append(",".join(fields))
    return "\n".join(lines) + "\n"


_NAMES_DISCRETE = """\
alpha, beta, gamma.

first: p, q, r, s.
second: one, two, three.
third: u, v, w, x, y, z.
"""


def datasets() -> list[Dataset]:
    """Return every dataset, generated from fixed seeds.

    Returns:
        Generated datasets in fixed seed order.
    """
    result = []
    # `mixed` has a case-weight attribute. `plain` holds the same kind of data
    # without one, because Release 2.07 winnows with case weights differently
    # from this project.
    for stem, seed, names, weighted in [
        ("mixed", 20260101, _NAMES_MIXED, True),
        ("plain", 20260104, _NAMES_PLAIN, False),
    ]:
        rng = random.Random(seed)
        result.append(
            Dataset(
                stem,
                {
                    "names": names,
                    "data": _rows_mixed(rng, 2000, weighted),
                    "test": _rows_mixed(rng, 1000, weighted),
                    "costs": _COSTS_MIXED,
                },
            )
        )
    rng = random.Random(20260102)
    result.append(
        Dataset(
            "binary",
            {
                "names": _NAMES_BINARY,
                "data": _rows_binary(rng, 2500),
                "test": _rows_binary(rng, 1000),
                "costs": _COSTS_BINARY,
            },
        )
    )
    rng = random.Random(20260103)
    result.append(
        Dataset(
            "discrete",
            {
                "names": _NAMES_DISCRETE,
                "data": _rows_discrete(rng, 1500),
                "test": _rows_discrete(rng, 600),
            },
        )
    )
    return result


def write(directory: Path) -> None:
    """Write every dataset into `directory`.

    Args:
        directory: Directory for the generated dataset files.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for dataset in datasets():
        for extension, text in dataset.files.items():
            path = directory / f"{dataset.stem}.{extension}"
            path.write_text(text, encoding="ascii", newline="\n")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    write(Path(argv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
