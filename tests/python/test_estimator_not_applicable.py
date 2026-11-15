# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The estimator marks not-applicable values with ``c50.NOT_APPLICABLE``."""

from __future__ import annotations

from typing import Any

import c50
import c50.sklearn
import numpy as np
import pandas as pd
import pytest
from c50.sklearn import C50Classifier
from model_text import without_date
from numpy.typing import NDArray

NA = c50.NOT_APPLICABLE
CLASSES = ("hi", "lo", "mid")
G_LEVELS = ("a", "b", "c")
H_LEVELS = ("p", "q", "r", "s", "t")
COLUMNS = ("x", "y", "g", "h")


def table(
    rows: int, seed: int, with_na: bool
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.intp]]:
    """Return values, a not-applicable mask, and class indices.

    NaN marks missing values. The class depends on N/A as well as on the
    values, so that the learner has a reason to split on N/A.

    Args:
        rows: Number of observations.
        seed: Seed for reproducible data generation.
        with_na: Whether to include not-applicable entries.

    Returns:
        Feature matrix, Boolean N/A mask, and zero-based class indices.
    """
    rng = np.random.default_rng(seed)
    values = np.empty((rows, 4))
    values[:, 0] = rng.integers(0, 80, rows) / 4
    values[:, 1] = rng.integers(0, 80, rows) / 4
    values[:, 2] = rng.integers(0, 3, rows)
    values[:, 3] = rng.integers(0, 5, rows)
    mask = np.zeros((rows, 4), dtype=np.bool_)
    if with_na:
        for column, period in enumerate((4, 6, 5, 4)):
            mask[:, column] = rng.integers(0, period, rows) == 0
        mask[3::17, :] = True
    values[rng.integers(0, 11, rows) == 0, 0] = np.nan
    values[rng.integers(0, 9, rows) == 0, 3] = np.nan
    labels = np.where(values[:, 0] > 12, 1, 0)
    labels = np.where(
        (values[:, 3] == 3) | (values[:, 3] == 4),
        1 + (values[:, 0] <= 10),
        labels,
    )
    labels = np.where(mask[:, 2], 2, labels)
    labels = np.where(mask[:, 0], 0, labels)
    labels = np.where(mask[:, 3], (labels + 1) % 3, labels)
    return values, mask, labels.astype(np.intp)


def cells(
    values: NDArray[np.float64],
    mask: NDArray[np.bool_],
    g_levels: tuple[str, ...] = G_LEVELS,
    h_levels: tuple[str, ...] = H_LEVELS,
) -> NDArray[Any]:
    """Return an object array with the sentinel under the mask.

    Missing values are NaN in the continuous and first categorical column and
    ``None`` in the second categorical column.

    Args:
        values: Input values in row order.
        mask: Boolean mask locating not-applicable cells.
        g_levels: Declared categories for the g feature.
        h_levels: Declared categories for the h feature.

    Returns:
        Object matrix encoding unavailable cells with the public sentinel.
    """
    result = np.empty(values.shape, dtype=object)
    for row, (line, flags) in enumerate(zip(values, mask, strict=True)):
        result[row, 0] = float(line[0])
        result[row, 1] = float(line[1])
        result[row, 2] = (
            np.nan if np.isnan(line[2]) else g_levels[int(line[2])]
        )
        result[row, 3] = None if np.isnan(line[3]) else h_levels[int(line[3])]
        for column in np.flatnonzero(flags):
            result[row, column] = NA
    return result


def names_of(
    g_levels: tuple[str, ...], h_levels: tuple[str, ...], ordered: bool
) -> str:
    """Return the names data that the estimator builds for this table.

    Args:
        g_levels: Declared categories for the g feature.
        h_levels: Declared categories for the h feature.
        ordered: Whether category order is significant.

    Returns:
        Schema text for the generated feature levels and class labels.
    """
    flag = "[ordered] " if ordered else ""
    classes = ", ".join(f"class_{k}" for k in range(len(CLASSES)))
    return (
        f"{classes}.\n\n"
        "feature_0: continuous.\n"
        "feature_1: continuous.\n"
        f"feature_2: {flag}"
        + ", ".join(f"value_{k}" for k in range(len(g_levels)))
        + ".\n"
        f"feature_3: {flag}"
        + ", ".join(f"value_{k}" for k in range(len(h_levels)))
        + ".\n"
    )


def text_of(
    values: NDArray[np.float64],
    mask: NDArray[np.bool_],
    classes: NDArray[np.intp] | None,
) -> str:
    """Return the data text of a table with ``N/A`` under the mask.

    Category ``k`` of a feature is the token ``value_k`` and class ``k`` is
    ``class_k``, as the estimator names them.

    Args:
        values: Input values in row order.
        mask: Boolean mask locating not-applicable cells.
        classes: Class labels or indices for the rows.

    Returns:
        C5.0 case rows suitable for the text interface.
    """
    lines = []
    for row, flags in zip(values, mask, strict=True):
        fields = []
        for column, (value, na) in enumerate(zip(row, flags, strict=True)):
            if na:
                fields.append("N/A")
            elif np.isnan(value):
                fields.append("?")
            elif column < 2:
                fields.append(repr(float(value)))
            else:
                fields.append(f"value_{int(value)}")
        lines.append(",".join(fields))
    if classes is None:
        return "".join(f"{line},?\n" for line in lines)
    return "".join(
        f"{line},class_{k}\n" for line, k in zip(lines, classes, strict=True)
    )


def labels_of(classes: NDArray[np.intp]) -> NDArray[Any]:
    return np.asarray([CLASSES[k] for k in classes], dtype=object)


def category_frame(
    objects: NDArray[Any],
    g_levels: tuple[str, ...],
    h_levels: tuple[str, ...],
    ordered: bool,
) -> pd.DataFrame:
    """Return a frame whose categorical columns list the sentinel.

    Args:
        objects: Table of Python scalar values.
        g_levels: Declared categories for the g feature.
        h_levels: Declared categories for the h feature.
        ordered: Whether category order is significant.

    Returns:
        DataFrame with the requested categorical levels and ordering.
    """
    frame = pd.DataFrame(objects, columns=list(COLUMNS))
    frame["g"] = pd.Categorical(
        frame["g"], categories=[*g_levels, NA], ordered=ordered
    )
    frame["h"] = pd.Categorical(
        frame["h"], categories=[*h_levels, NA], ordered=ordered
    )
    return frame


def native_probabilities(
    predictions: c50.Predictions,
) -> NDArray[np.float64]:
    """Normalize native scores as ``predict_proba`` does.

    Args:
        predictions: Native predictions and their class scores.

    Returns:
        Normalized class probabilities in native class order.
    """
    scores = np.asarray(predictions.scores, dtype=np.float64)
    totals = scores.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.asarray(scores / totals)
    # A row without a score assigns probability one to the predicted class.
    for row in np.flatnonzero(totals[:, 0] == 0):
        result[row] = 0.0
        result[row, int(predictions.class_indices[row])] = 1.0
    return result


SETTINGS: dict[str, dict[str, Any]] = {
    "tree": {},
    "rules": {"model_kind": "rules"},
    "boosted tree": {"trials": 4},
    "boosted rules": {"model_kind": "rules", "trials": 3},
    "subsets and winnowing": {"subset_splits": True, "winnow": True},
}


def native_options(settings: dict[str, Any]) -> dict[str, Any]:
    options = c50.Options()
    options.trials = settings.get("trials", 1)
    options.subset_splits = settings.get("subset_splits", False)
    options.winnow = settings.get("winnow", False)
    return {
        "kind": (
            c50.ModelKind.RULES
            if settings.get("model_kind") == "rules"
            else c50.ModelKind.TREE
        ),
        "options": options,
    }


def estimator(settings: dict[str, Any]) -> C50Classifier:
    # The reference tie order is the default of the text interface.
    return C50Classifier(ties="reference", **settings)


INPUTS = ["object array", "object frame", "category frame", "ordered frame"]


def build_input(
    kind: str, objects: NDArray[Any]
) -> NDArray[Any] | pd.DataFrame:
    if kind == "object array":
        return objects
    if kind == "object frame":
        return pd.DataFrame(objects, columns=list(COLUMNS))
    ordered = kind == "ordered frame"
    return category_frame(objects, LEVELS[kind][0], LEVELS[kind][1], ordered)


# Category order of each input kind. The pandas category kinds declare their
# levels in an order that differs from the sorted one.
LEVELS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "object array": (G_LEVELS, H_LEVELS),
    "object frame": (G_LEVELS, H_LEVELS),
    "category frame": (("c", "a", "b"), ("t", "p", "s", "q", "r")),
    "ordered frame": (("c", "a", "b"), ("t", "p", "s", "q", "r")),
}


def cases_for(kind: str, values: NDArray[np.float64]) -> NDArray[Any]:
    """Return object cells for ``values``, whose codes follow LEVELS.

    Args:
        kind: Input representation selecting the category levels.
        values: Input values in row order.

    Returns:
        Prediction input with category codes converted to feature values.
    """
    g_levels, h_levels = LEVELS[kind]
    return cells(
        values, np.zeros(values.shape, dtype=bool), g_levels, h_levels
    )


@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_estimator_matches_text_input_with_not_applicable(
    name: str, kind: str
) -> None:
    settings = SETTINGS[name]
    g_levels, h_levels = LEVELS[kind]
    ordered = kind == "ordered frame"
    values, mask, classes = table(160, 12345, True)
    case_values, case_mask, _ = table(70, 777, True)

    names = names_of(g_levels, h_levels, ordered)
    expected_model = c50.train(
        names, text_of(values, mask, classes), **native_options(settings)
    )
    assert any(
        "N/A" in line for line in expected_model.serialized_data.splitlines()
    )

    fitted = estimator(settings).fit(
        build_input(kind, cells(values, mask, g_levels, h_levels)),
        labels_of(classes),
    )
    assert without_date(fitted.model_.serialized_data) == without_date(
        expected_model.serialized_data
    )

    cases = build_input(
        kind, cells(case_values, case_mask, g_levels, h_levels)
    )
    expected = expected_model.predict_details(
        text_of(case_values, case_mask, None)
    )
    assert fitted.predict(cases).tolist() == [
        CLASSES[int(label.removeprefix("class_"))] for label in expected.labels
    ]
    np.testing.assert_array_equal(
        fitted.predict_proba(cases), native_probabilities(expected)
    )
    with np.errstate(divide="ignore"):
        np.testing.assert_array_equal(
            fitted.predict_log_proba(cases),
            np.log(fitted.predict_proba(cases)),
        )


@pytest.mark.parametrize("kind", ["object array", "category frame"])
@pytest.mark.parametrize("name", ["tree", "rules", "boosted tree"])
def test_not_applicable_only_at_prediction(name: str, kind: str) -> None:
    settings = SETTINGS[name]
    g_levels, h_levels = LEVELS[kind]
    values, mask, classes = table(160, 12345, False)
    assert not mask.any()
    expected_model = c50.train(
        names_of(g_levels, h_levels, False),
        text_of(values, mask, classes),
        **native_options(settings),
    )
    train = cells(values, mask, g_levels, h_levels)
    fitted = estimator(settings).fit(
        build_input(kind, train), labels_of(classes)
    )
    assert without_date(fitted.model_.serialized_data) == without_date(
        expected_model.serialized_data
    )

    case_values, case_mask, _ = table(70, 777, True)
    cases = build_input(
        kind, cells(case_values, case_mask, g_levels, h_levels)
    )
    expected = expected_model.predict_details(
        text_of(case_values, case_mask, None)
    )
    np.testing.assert_array_equal(
        fitted.predict_proba(cases), native_probabilities(expected)
    )
    if settings.get("model_kind") == "rules":
        # A ruleset trained without N/A has no condition that tests for it.
        return
    # N/A is not missing, and the two classify differently somewhere.
    as_missing = cells(case_values, case_mask, g_levels, h_levels)
    as_missing[case_mask] = None
    assert not np.array_equal(
        fitted.predict_proba(build_input(kind, as_missing)),
        fitted.predict_proba(cases),
    )


def test_training_attribute_usage_matches_text() -> None:
    values, mask, classes = table(160, 12345, True)
    model = c50.train(
        names_of(G_LEVELS, H_LEVELS, False), text_of(values, mask, classes)
    )
    fitted = estimator({}).fit(cells(values, mask), labels_of(classes))
    usage = np.asarray(
        model.attribute_usage(text_of(values, mask, classes))[:4]
    )
    np.testing.assert_allclose(fitted.attribute_usage_, usage / len(classes))


def test_batches_and_zero_weights_keep_the_mask() -> None:
    values, mask, classes = table(160, 12345, True)
    weights = np.ones(len(classes))
    weights[::5] = 0
    keep = weights > 0
    X = cells(values, mask)
    y = labels_of(classes)
    reference = estimator({}).fit(X[keep], y[keep])
    weighted = estimator({"prediction_batch_size": 7}).fit(
        X, y, sample_weight=weights
    )
    assert without_date(weighted.model_.serialized_data) == without_date(
        reference.model_.serialized_data
    )
    np.testing.assert_array_equal(
        weighted.predict_proba(X), reference.predict_proba(X)
    )
    np.testing.assert_array_equal(
        weighted.attribute_usage_, reference.attribute_usage_
    )
