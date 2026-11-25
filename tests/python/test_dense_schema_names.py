# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Dense training rejects names that a model could not tell apart.

A tree or ruleset stores class and category names, and loading its text
resolves each name to the first slot that carries it. Dense training of either
kind therefore requires unique class names and unique explicit category names,
and it reserves the category name ``N/A``. Text training and loading keep their
behavior.
"""

from __future__ import annotations

import c50
import numpy as np
import pytest

KINDS = [c50.ModelKind.TREE, c50.ModelKind.RULES]
FEATURES = np.array([[0.0], [1.0]] * 4)
CLASSES = np.array([0, 1] * 4)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("names", "message"),
    [
        ("a, a.\nx: continuous.\n", "unique class names"),
        ("a, b.\nx: red, red.\n", "unique category names"),
        ("a, b.\nx: red, N/A.\n", "reserves N/A"),
    ],
)
def test_ambiguous_names_are_rejected(
    kind: c50.ModelKind, names: str, message: str
) -> None:
    for train in (c50.train_dense, c50.Model.train_dense):
        with pytest.raises(ValueError, match=message) as caught:
            train(names, FEATURES, CLASSES, kind)
        assert "rules" not in str(caught.value)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "names",
    ["a, b.\nx: red, blue.\n", "a, b.\nx: continuous.\n"],
)
def test_ordinary_two_level_input_trains(
    kind: c50.ModelKind, names: str
) -> None:
    model = c50.train_dense(names, FEATURES, CLASSES, kind)
    assert model.predict_details_dense(FEATURES).class_indices == list(CLASSES)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("subset_splits", [False, True])
def test_four_level_controls_keep_identity(
    kind: c50.ModelKind, subset_splits: bool
) -> None:
    features = np.tile(np.arange(4, dtype=float), 16).reshape(-1, 1)
    classes = np.tile([0, 1, 0, 1], 16)
    names = "no, yes.\nx: a, b, c, d.\n"
    options = c50.Options()
    options.subset_splits = subset_splits
    model = c50.train_dense(names, features, classes, kind, options)
    reloaded = c50.load(names, model.serialized_data, kind)
    expected = list(classes)
    for reader in (model, model.prepare_predictor(), reloaded):
        details = reader.predict_details_dense(features)
        assert details.class_indices == expected
    assert model.inspect().class_names == ["no", "yes"]
    assert reloaded.inspect().class_names == ["no", "yes"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "names",
    [
        "a, a.\nx: continuous.\n",
        "a, b.\nx: red, red.\n",
        "a, b.\nx: red, N/A.\n",
    ],
)
def test_text_training_keeps_ambiguous_names(
    kind: c50.ModelKind, names: str
) -> None:
    data = "red, a\nred, b\n" * 4 if "red" in names else "0, a\n1, a\n" * 4
    model = c50.train(names, data, kind)
    assert c50.load(names, model.serialized_data, kind).kind == kind
