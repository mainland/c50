# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests that coded and scalar prediction columns resolve categories alike."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
import pytest
from c50 import NOT_APPLICABLE
from c50.sklearn import C50Classifier

Policy = Literal["error", "missing"]
POLICIES: list[Policy] = ["error", "missing"]
LEVELS = list("abc")
# Training uses "a" and "b" only. The dtype also declares "c".
TRAIN_VALUES = ["a", "b"] * 8
LABELS = [0, 1] * 8


def fitted(policy: Policy) -> C50Classifier:
    frame = pd.DataFrame(
        {"a": pd.Categorical(TRAIN_VALUES, categories=LEVELS)}
    )
    return C50Classifier(unknown_categories=policy).fit(frame, LABELS)


def query(values: list[Any], dtype: str) -> pd.DataFrame:
    if dtype == "category":
        levels = [*LEVELS, "y", "z"]
        if NOT_APPLICABLE in values:
            levels.append(NOT_APPLICABLE)
        series = pd.Series(pd.Categorical(values, categories=levels))
    else:
        series = pd.Series(values, dtype=object)
    return pd.DataFrame({"a": series})


def outcome(model: C50Classifier, values: list[Any], dtype: str) -> object:
    try:
        return model.predict_proba(query(values, dtype)).tolist()
    except ValueError as error:
        return str(error)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "values",
    [
        ["a", "b"],
        ["c"],
        ["a", None, "b"],
        ["z"],
        ["a", "z", "b", "z"],
        [NOT_APPLICABLE, "a"],
        ["c", "z", "a"],
    ],
    ids=repr,
)
def test_coded_and_object_columns_agree(
    policy: Policy, values: list[Any]
) -> None:
    model = fitted(policy)
    coded = outcome(model, values, "category")
    scalar = outcome(model, values, "object")
    assert coded == scalar


@pytest.mark.parametrize("dtype", ["category", "object"])
def test_each_kind_of_category_has_one_result(dtype: str) -> None:
    for policy in POLICIES:
        model = fitted(policy)
        assert outcome(model, ["a", "b"], dtype) == [[1, 0], [0, 1]]
        # Declared but unused and missing values both pass as missing.
        assert outcome(model, ["c", None], dtype) == [[0.5, 0.5]] * 2
    unseen = outcome(fitted("missing"), ["z"], dtype)
    assert unseen == [[0.5, 0.5]]
    assert outcome(fitted("error"), ["z"], dtype) == (
        "X contains unseen category 'z' in feature 0"
    )


@pytest.mark.parametrize("dtype", ["category", "object"])
def test_error_names_first_offending_row(dtype: str) -> None:
    model = fitted("error")
    message = outcome(model, ["a", "y", "z"], dtype)
    # Both y and z are unseen. The row order decides, not the code order.
    assert message == "X contains unseen category 'y' in feature 0"
    message = outcome(model, ["a", "z", "z"], dtype)
    assert message == "X contains unseen category 'z' in feature 0"
