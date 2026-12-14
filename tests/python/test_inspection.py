# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Contracts for owned inspection metadata and readable exports."""

from __future__ import annotations

import decimal
import gc
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from c50 import (
    ConditionKind,
    Model,
    ModelKind,
    NodeKind,
    Options,
    export_json,
    export_text,
)

NAMES = "low, high.\nsignal: continuous.\n"
DATA = "0, low\n1, low\n2, low\n3, high\n4, high\n5, high\n"


def test_snapshot_lifetime_and_readonly_metadata() -> None:
    model = Model.train(NAMES, DATA)
    snapshot = model.inspect()
    del model
    gc.collect()

    tree = snapshot.trees[0]
    assert snapshot.class_names == ["low", "high"]
    assert snapshot.feature_names == ["signal"]
    assert len(tree.nodes) == 4
    assert tree.supported_leaf_count == 2
    assert tree.leaf_count == 3
    assert tree.depth == tree.supported_depth == 1
    assert tree.feature_use == [1]
    root = tree.nodes[0]
    assert root.kind == NodeKind.THRESHOLD
    assert root.feature == 0
    assert root.class_weights == [3, 3]
    assert root.case_weight == 6
    assert root.threshold is not None
    assert [branch.child for branch in root.branches] == [1, 2, 3]
    assert root.branches[0].condition.kind == ConditionKind.NOT_APPLICABLE
    copied_names = snapshot.feature_names
    copied_names[0] = "changed"
    assert snapshot.feature_names == ["signal"]
    with pytest.raises(AttributeError):
        root.case_weight = 99


def test_text_shows_single_precision_values_without_widening_digits() -> None:
    names = "low, high.\n\nvalue: continuous.\n"
    data = "42.0, low\n42.2, low\n42.3, high\n42.5, high\n"
    options = Options()
    options.minimum_cases = 1
    tree = Model.train(names, data, options=options).inspect()
    assert "'value' <= 42.2 ->" in export_text(tree)
    rules = Model.train(
        names, data, ModelKind.RULES, options=options
    ).inspect()
    text = export_text(rules)
    assert "<= 42.2 ->" in text
    # Each rule covers its two cases correctly, and each class has prior 1/2.
    assert "lift=1.5," in text


def test_text_uses_a_shorter_decimal_neighbor_for_a_stored_cut() -> None:
    cut = math.ldexp(1.0, 87)
    examples = (
        (cut / 2, "low"),
        (cut * 0.75, "low"),
        (cut, "low"),
        (cut * 1.25, "high"),
        (cut * 1.5, "high"),
        (cut * 1.75, "high"),
    )
    model = Model.train(
        NAMES,
        "".join(f"{value:.17g},{label}\n" for value, label in examples),
    )
    serialized = re.sub(
        r'cut="[^"]+"',
        'cut="1.5474251e+26"',
        model.serialized_data,
        count=1,
    )
    loaded = Model.load(model.names_data, serialized)
    assert "<= 1.5474251e+26 ->" in export_text(loaded.inspect())


def test_text_uses_shortest_stored_soft_bounds() -> None:
    from c50.sklearn import C50Classifier

    rng = np.random.default_rng(4)
    values = np.round(rng.uniform(0, 1, (140, 1)), 3)
    classes = (values[:, 0] > 0.5).astype(np.intp)
    classes[np.abs(values[:, 0] - 0.5) < 0.1] ^= 1
    classifier = C50Classifier(probabilistic_thresholds=True).fit(
        values, classes
    )
    assert "soft=(0.597, 0.602, 0.607)" in classifier.export_text()


def test_json_and_text_preserve_structure_and_escape_display_names() -> None:
    model = Model.train(NAMES, DATA)
    before = model.predict_scores("0, ?\n5, ?\n?, ?\n")
    snapshot = model.inspect()
    exported = export_json(snapshot, feature_names=['received "power"\n'])
    document = json.loads(exported)
    assert document["format_version"] == 1
    assert document["feature_names"] == ['received "power"\n']
    assert len(document["trees"][0]["nodes"]) == 4
    assert (
        document["trees"][0]["nodes"][0]["branches"][1]["condition"]["kind"]
        == "less_equal"
    )
    assert export_json(snapshot) == export_json(model.inspect())
    assert "empty leaves" in export_text(snapshot)
    assert "is N/A" in export_text(snapshot)
    assert "is N/A" not in export_text(snapshot, include_empty=False)
    assert "children omitted" in export_text(snapshot, max_depth=0)
    assert "'received power' <=" in export_text(
        snapshot, feature_names=["received power"]
    )
    assert model.predict_scores("0, ?\n5, ?\n?, ?\n") == before
    with pytest.raises(ValueError, match="schema length"):
        export_json(snapshot, feature_names=[])
    with pytest.raises(ValueError, match="max_depth"):
        export_text(snapshot, max_depth=-1)


def test_export_text_depth_follows_the_count_policy() -> None:
    snapshot = Model.train(NAMES, DATA).inspect()
    expected = export_text(snapshot, max_depth=1)

    assert export_text(snapshot, max_depth=np.int64(1)) == expected
    assert export_text(snapshot, max_depth=np.uint8(1)) == expected
    for bad in (
        True,
        np.True_,
        np.False_,
        Fraction(1, 1),
        Decimal(1),
        1.5,
        "1",
    ):
        with pytest.raises(TypeError, match="max_depth"):
            export_text(snapshot, max_depth=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_depth"):
        export_text(snapshot, max_depth=np.int64(-1))


def test_concurrent_inspection_matches_loaded_model() -> None:
    model = Model.train(NAMES, DATA)
    loaded = Model.load(NAMES, model.serialized_data)
    expected = export_json(loaded.inspect())
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(lambda _: export_json(model.inspect()), range(8))
        )
    assert results == [expected] * 8


@pytest.mark.parametrize("kind", [ModelKind.TREE, ModelKind.RULES])
def test_ensemble_inspection_roundtrip_and_exports(kind: ModelKind) -> None:
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "boost"
    names = (fixture / "boost.names").read_text()
    data = (fixture / "boost.data").read_text()
    options = Options()
    options.trials = 3
    model = Model.train(names, data, kind, options)
    original_scores = model.predict_scores(data)
    snapshot = model.inspect()
    components = (
        snapshot.trees if kind == ModelKind.TREE else snapshot.rulesets
    )
    assert len(components) == 3
    restored = Model.load(names, model.serialized_data, kind)
    assert export_json(restored.inspect()) == export_json(snapshot)
    assert model.predict_scores(data) == original_scores
    text = export_text(snapshot)
    if kind == ModelKind.RULES:
        assert not snapshot.trees
        assert "ruleset 2:" in text
        assert "default=" in text
        assert "vote=" in text
        assert len(json.loads(export_json(snapshot))["rulesets"]) == 3
        for ruleset in snapshot.rulesets:
            assert all(
                0 <= rule.correct <= rule.cover for rule in ruleset.rules
            )
            assert all(0 <= rule.vote <= 1000 for rule in ruleset.rules)
    else:
        assert not snapshot.rulesets
        assert "tree 2:" in text


@pytest.mark.parametrize("kind", [ModelKind.TREE, ModelKind.RULES])
def test_value_names_replace_native_category_names(kind: ModelKind) -> None:
    names = "no, yes.\nsize: continuous.\ncolor: red, green, blue.\n"
    rows = [
        f"{size}, {color}, {'yes' if color == 'red' else 'no'}"
        for size in range(4)
        for color in ("red", "green", "blue")
    ]
    options = Options()
    options.subset_splits = True
    options.minimum_cases = 1
    snapshot = Model.train(
        names, "\n".join(rows) + "\n", kind, options
    ).inspect()
    value_names = [None, {"red": "Rot", "green": "Gruen"}]

    text = export_text(snapshot, value_names=value_names)
    exported = json.loads(export_json(snapshot, value_names=value_names))

    assert "'Rot'" in text
    assert "'red'" not in text
    conditions = [
        branch["condition"]
        for tree in exported["trees"]
        for node in tree["nodes"]
        for branch in node["branches"]
    ] + [
        condition
        for ruleset in exported["rulesets"]
        for rule in ruleset["rules"]
        for condition in rule["conditions"]
    ]
    shown = {
        value for condition in conditions for value in condition["values"]
    }
    assert "Rot" in shown
    assert not shown & {"red", "green"}
    for invalid in ([None], [None, {"red": 1}], [None, ["red"]]):
        with pytest.raises(ValueError, match="value names"):
            export_text(snapshot, value_names=invalid)  # type: ignore[arg-type]


_HOSTILE_CONTEXTS = {
    "small exponent range": {"Emax": 2, "Emin": -2},
    "low precision": {"prec": 2},
    "round down": {"rounding": decimal.ROUND_DOWN, "prec": 3},
    "clamp": {"clamp": 1, "Emax": 5},
    "inexact traps": {
        "traps": [decimal.Inexact, decimal.Rounded],
        "prec": 4,
    },
}


@pytest.mark.parametrize(
    "settings", _HOSTILE_CONTEXTS.values(), ids=list(_HOSTILE_CONTEXTS)
)
def test_text_ignores_the_decimal_context_of_the_caller(
    settings: dict[str, object],
) -> None:
    from c50.sklearn import C50Classifier

    X = np.array([[0.0], [0.1234567], [0.2], [0.3]] * 4)
    y = [0, 1, 0, 1] * 4
    classifier = C50Classifier(minimum_cases=1).fit(X, y)
    snapshot = classifier.model_.inspect()

    for render in (classifier.export_text, lambda: export_text(snapshot)):
        expected = render()
        assert "> 0.1234567" in expected
        with decimal.localcontext(decimal.Context(**settings)) as context:
            before = (
                context.prec,
                context.rounding,
                context.Emin,
                context.Emax,
                context.clamp,
                dict(context.traps),
            )
            assert render() == expected
            assert not any(context.flags.values())
            assert before == (
                context.prec,
                context.rounding,
                context.Emin,
                context.Emax,
                context.clamp,
                dict(context.traps),
            )


def _rule_vote(correct: float, cover: float) -> int:
    return int(1000 * (correct + 1.0) / (cover + 2.0) + 0.5)


def _boost_rules() -> Model:
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "boost"
    names = (fixture / "boost.names").read_text()
    data = (fixture / "boost.data").read_text()
    return Model.train(names, data, ModelKind.RULES)


def test_trained_rule_votes_round_the_laplace_accuracy() -> None:
    rules = [
        rule
        for ruleset in _boost_rules().inspect().rulesets
        for rule in ruleset.rules
    ]
    assert rules
    for rule in rules:
        assert rule.vote == _rule_vote(rule.correct, rule.cover)


# (cover, correct, vote): with 14 cases each even count of correct cases falls
# on a half step, and with 30 cases every fourth count from 1 does.
_HALF_STEP_VOTES = [
    (14, 10, 688),
    (14, 11, 750),
    (14, 12, 813),
    (14, 13, 875),
    (30, 0, 31),
    (30, 1, 63),
    (30, 2, 94),
]


@pytest.mark.parametrize(("cover", "correct", "vote"), _HALF_STEP_VOTES)
def test_loaded_rule_votes_round_half_up(
    cover: int, correct: int, vote: int
) -> None:
    model = _boost_rules()
    text = re.sub(
        r'cover="[^"]*" ok="[^"]*"',
        f'cover="{cover}" ok="{correct}"',
        model.serialized_data,
    )
    loaded = Model.load(model.names_data, text, ModelKind.RULES)
    rules = [
        rule for ruleset in loaded.inspect().rulesets for rule in ruleset.rules
    ]
    assert rules
    assert {rule.vote for rule in rules} == {vote}
    assert vote == _rule_vote(correct, cover)


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _trainable_fixtures() -> list[tuple[str, str]]:
    """List the fixtures that rules can train.

    Returns:
        The names text and the data text of each such fixture.
    """
    result = []
    for directory in sorted(FIXTURES.iterdir()):
        names = list(directory.glob("*.names"))
        data = list(directory.glob("*.data"))
        if len(names) != 1 or len(data) != 1:
            continue
        try:
            Model.train(
                names[0].read_text(encoding="utf-8"),
                data[0].read_text(encoding="utf-8"),
                ModelKind.RULES,
            )
        except (ValueError, UnicodeDecodeError):
            continue
        result.append((names[0].read_text(), data[0].read_text()))
    return result


def _native_lifts(model: Model) -> list[str]:
    return re.findall(r'lift="([^"]*)"', model.serialized_data)


def _printed_lifts(model: Model) -> list[str]:
    return re.findall(r"lift=([^,)]*)", export_text(model.inspect()))


def test_text_lift_is_the_lift_that_the_native_writer_prints() -> None:
    fixtures = _trainable_fixtures()
    compared = 0
    for names, data in fixtures:
        for trials in (1, 3):
            options = Options()
            options.trials = trials
            trained = Model.train(names, data, ModelKind.RULES, options)
            loaded = Model.load(
                trained.names_data, trained.serialized_data, ModelKind.RULES
            )
            for model in (trained, loaded):
                native = _native_lifts(model)
                assert _printed_lifts(model) == native
                compared += len(native)
    assert len(fixtures) > 20
    assert compared > 100
