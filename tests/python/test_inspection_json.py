# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The JSON export of ``format_version`` 1 keeps every documented field.

The export is a stable interface. A release that removes a field, renames one,
or changes its type must change ``format_version``. The golden list below names
every path of the export with the JSON type of its value, taken from a tree and
a ruleset that between them have every kind of node and condition.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from c50 import ConditionKind, Model, ModelKind, Options, export_json

DOCUMENT = Path(__file__).parents[2] / "docs" / "model-inspection.md"

NAMES = (
    "no, yes.\n\n"
    "size: continuous.\n"
    "color: red, green, blue, amber, violet, teal.\n"
    "flag: N/A, a, b.\n"
)

# Every path of the export and the Python type of its parsed JSON value. A list
# element adds `[]` to the path, and an object member adds `.name`. A value
# that can be null has one entry for each type.
GOLDEN = [
    "class_names: list",
    "class_names[]: str",
    "feature_names: list",
    "feature_names[]: str",
    "format_version: int",
    "kind: str",
    "rulesets: list",
    "rulesets[].default_class: int",
    "rulesets[].feature_use: list",
    "rulesets[].feature_use[]: int",
    "rulesets[].rules: list",
    "rulesets[].rules[].conditions: list",
    "rulesets[].rules[].conditions[].cut: float",
    "rulesets[].rules[].conditions[].feature: int",
    "rulesets[].rules[].conditions[].includes_not_applicable: bool",
    "rulesets[].rules[].conditions[].kind: str",
    "rulesets[].rules[].conditions[].values: list",
    "rulesets[].rules[].conditions[].values[]: str",
    "rulesets[].rules[].conditions[]: dict",
    "rulesets[].rules[].correct: float",
    "rulesets[].rules[].cover: float",
    "rulesets[].rules[].predicted_class: int",
    "rulesets[].rules[].prior: float",
    "rulesets[].rules[].vote: int",
    "rulesets[].rules[]: dict",
    "rulesets[]: dict",
    "trees: list",
    "trees[].depth: int",
    "trees[].feature_use: list",
    "trees[].feature_use[]: int",
    "trees[].leaf_count: int",
    "trees[].nodes: list",
    "trees[].nodes[].branches: list",
    "trees[].nodes[].branches[].child: int",
    "trees[].nodes[].branches[].condition.cut: float",
    "trees[].nodes[].branches[].condition.feature: int",
    "trees[].nodes[].branches[].condition.includes_not_applicable: bool",
    "trees[].nodes[].branches[].condition.kind: str",
    "trees[].nodes[].branches[].condition.values: list",
    "trees[].nodes[].branches[].condition.values[]: str",
    "trees[].nodes[].branches[].condition: dict",
    "trees[].nodes[].branches[]: dict",
    "trees[].nodes[].case_weight: float",
    "trees[].nodes[].class_weights: list",
    "trees[].nodes[].class_weights[]: float",
    "trees[].nodes[].feature: NoneType",
    "trees[].nodes[].feature: int",
    "trees[].nodes[].kind: str",
    "trees[].nodes[].predicted_class: int",
    "trees[].nodes[].threshold.cut: float",
    "trees[].nodes[].threshold.lower: float",
    "trees[].nodes[].threshold.midpoint: float",
    "trees[].nodes[].threshold.upper: float",
    "trees[].nodes[].threshold: NoneType",
    "trees[].nodes[].threshold: dict",
    "trees[].nodes[]: dict",
    "trees[].supported_depth: int",
    "trees[].supported_leaf_count: int",
    "trees[]: dict",
]


def training_text() -> str:
    """Return a data file with continuous, categorical, and N/A attributes.

    Returns:
        Deterministic case rows for ``NAMES``.
    """
    generator = random.Random(3)
    colors = ["red", "green", "blue", "amber", "violet", "teal"]
    rows = []
    for _ in range(300):
        color = generator.choice(colors)
        size = round(generator.uniform(0, 10), 2)
        flag = generator.choice(["a", "b", "N/A"])
        positive = (color in ("red", "blue", "teal") and size > 4) or (
            flag == "a" and size < 2
        )
        rows.append(f"{size},{color},{flag},{'yes' if positive else 'no'}")
    return "\n".join(rows) + "\n"


def export(kind: ModelKind) -> dict[str, object]:
    """Train on ``training_text`` with every split kind and export the model.

    Args:
        kind: Whether to build a tree or a ruleset.

    Returns:
        The parsed JSON document.
    """
    options = Options()
    options.subset_splits = True
    options.probabilistic_thresholds = True
    model = Model.train(NAMES, training_text(), kind=kind, options=options)
    document: dict[str, object] = json.loads(export_json(model.inspect()))
    return document


def paths(value: object, prefix: str = "") -> set[str]:
    """Return the path and JSON type of every value in a document.

    Args:
        value: A parsed JSON value.
        prefix: Path of the value.

    Returns:
        Lines of the form ``path: type``.
    """
    found = {f"{prefix}: {type(value).__name__}"} if prefix else set()
    if isinstance(value, dict):
        for name, item in value.items():
            found |= paths(item, f"{prefix}.{name}" if prefix else name)
    elif isinstance(value, list):
        for item in value:
            found |= paths(item, f"{prefix}[]")
    return found


def conditions(value: object) -> list[dict[str, object]]:
    """Return every condition object of a document.

    Args:
        value: A parsed JSON value.

    Returns:
        The objects that have a ``kind`` and a ``cut`` and a ``feature``.
    """
    found: list[dict[str, object]] = []
    if isinstance(value, dict):
        if {"kind", "cut", "feature", "values"} <= value.keys():
            found.append(value)
        for item in value.values():
            found += conditions(item)
    elif isinstance(value, list):
        for item in value:
            found += conditions(item)
    return found


def test_export_json_fields_match_the_golden_list() -> None:
    found = paths(export(ModelKind.TREE)) | paths(export(ModelKind.RULES))
    assert sorted(found) == GOLDEN


def test_the_fixtures_cover_every_condition_kind() -> None:
    seen = {
        condition["kind"]
        for kind in (ModelKind.TREE, ModelKind.RULES)
        for condition in conditions(export(kind))
    }
    assert seen == {
        "not_applicable",
        "less_equal",
        "greater",
        "in_subset",
        "equals",
    }
    assert {kind.name.lower() for kind in ConditionKind} >= seen


def test_cut_and_not_applicable_flag_follow_the_documented_rule() -> None:
    for kind in (ModelKind.TREE, ModelKind.RULES):
        for condition in conditions(export(kind)):
            if condition["kind"] not in ("less_equal", "greater"):
                assert condition["cut"] == 0.0
            if condition["kind"] != "in_subset":
                assert condition["includes_not_applicable"] is False


def test_format_version_is_one() -> None:
    assert export(ModelKind.TREE)["format_version"] == 1


def test_every_field_is_documented() -> None:
    text = DOCUMENT.read_text(encoding="utf-8")
    names = {re.sub(r"\[\]|: .*", "", path).split(".")[-1] for path in GOLDEN}
    assert [name for name in sorted(names) if f"`{name}`" not in text] == []
