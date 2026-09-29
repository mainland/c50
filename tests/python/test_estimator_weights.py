"""Tests for estimator sample weights and C5.0 case weights."""

from __future__ import annotations

import pickle

import c50
import numpy as np
import pandas as pd
import pytest
from c50.sklearn import C50Classifier
from model_text import without_date


def weighted_problem() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return overlapping classes whose weighted classifier differs.

    Returns:
        Features, labels, and sample weights for the overlapping classes.
    """
    rng = np.random.default_rng(29)
    count = 120
    X = rng.normal(size=(count, 3))
    y = np.where(
        X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=count) > 0, "yes", "no"
    )
    weights = np.where(X[:, 2] > 0, 4.0, 0.5) * rng.uniform(
        0.5, 1.5, size=count
    )
    return X, y, weights


def test_unit_and_scaled_weights_preserve_the_classifier() -> None:
    X, y, weights = weighted_problem()

    unweighted = C50Classifier().fit(X, y)
    unit = C50Classifier().fit(X, y, sample_weight=np.ones(len(y)))
    scalar = C50Classifier().fit(X, y, sample_weight=3.0)

    for fitted in (unit, scalar):
        assert without_date(fitted.model_.serialized_data) == without_date(
            unweighted.model_.serialized_data
        )
        np.testing.assert_array_equal(
            fitted.predict_proba(X), unweighted.predict_proba(X)
        )

    weighted = C50Classifier().fit(X, y, sample_weight=weights)
    for scale in (1e-30, 7.5, 1e30):
        scaled = C50Classifier().fit(X, y, sample_weight=weights * scale)
        assert without_date(scaled.model_.serialized_data) == without_date(
            weighted.model_.serialized_data
        )


def test_weights_change_the_classifier() -> None:
    X, y, weights = weighted_problem()

    unweighted = C50Classifier().fit(X, y)
    weighted = C50Classifier().fit(X, y, sample_weight=weights)

    assert without_date(weighted.model_.serialized_data) != without_date(
        unweighted.model_.serialized_data
    )
    assert "case weight: continuous." in weighted.model_.names_data
    assert "case weight" not in unweighted.model_.names_data


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"model_kind": "rules"},
        {"trials": 3},
        {"winnow": True},
        {"subset_splits": True, "global_pruning": False},
    ],
)
def test_weights_match_the_native_case_weight_attribute(
    options: dict[str, object],
) -> None:
    X, y, weights = weighted_problem()
    groups = np.asarray(["red", "green", "blue"], dtype=object)[
        (np.abs(X[:, 2]) * 3).astype(int) % 3
    ]
    X = np.column_stack((X.astype(object), groups))
    classifier = C50Classifier(**options).fit(X, y, sample_weight=weights)

    relative = weights / weights.mean()
    classes = {label: index for index, label in enumerate(classifier.classes_)}
    categories = {
        value: index for index, value in enumerate(classifier.categories_[3])
    }
    rows = [
        f"{float(row[0])!r}, {float(row[1])!r}, {float(row[2])!r}, "
        f"value_{categories[row[3]]}, {float(weight)!r}, "
        f"class_{classes[label]}"
        for row, weight, label in zip(X, relative, y, strict=True)
    ]
    native = c50.Model.train(
        classifier.model_.names_data,
        "\n".join(rows) + "\n",
        classifier.model_.kind,
        classifier._native_options(),
    )

    assert without_date(classifier.model_.serialized_data) == without_date(
        native.serialized_data
    )


def test_zero_weights_remove_samples() -> None:
    X, y, weights = weighted_problem()
    X = np.column_stack((X.astype(object), np.where(X[:, 2] > 0, "a", "b")))
    extra = np.asarray(
        [[9.0, 9.0, 9.0, "c"], [-9.0, -9.0, -9.0, "a"]], dtype=object
    )

    kept = C50Classifier().fit(X, y, sample_weight=weights)
    padded = C50Classifier().fit(
        np.vstack((X, extra)),
        np.concatenate((y, ["maybe", "yes"])),
        sample_weight=np.concatenate((weights, [0.0, 0.0])),
    )

    assert without_date(padded.model_.serialized_data) == without_date(
        kept.model_.serialized_data
    )
    assert padded.classes_.tolist() == ["no", "yes"]
    assert padded.categories_[3].tolist() == kept.categories_[3].tolist()
    np.testing.assert_array_equal(
        padded.predict_proba(X), kept.predict_proba(X)
    )


def test_dataframe_weights_and_weighted_model_round_trip() -> None:
    X, y, weights = weighted_problem()
    frame = pd.DataFrame(
        {
            "signal": X[:, 0],
            "noise": X[:, 1],
            "side": np.where(X[:, 2] > 0, "right", "left"),
        }
    )
    weights[::5] = 0

    classifier = C50Classifier(prediction_batch_size=7).fit(
        frame, y, sample_weight=weights
    )
    expected = C50Classifier().fit(
        frame.to_numpy(dtype=object), y, sample_weight=weights
    )

    assert without_date(classifier.model_.serialized_data) == without_date(
        expected.model_.serialized_data
    )
    probabilities = classifier.predict_proba(frame)
    np.testing.assert_array_equal(
        probabilities, expected.predict_proba(frame.to_numpy(dtype=object))
    )
    restored = pickle.loads(pickle.dumps(classifier))
    np.testing.assert_array_equal(restored.predict_proba(frame), probabilities)


@pytest.mark.parametrize(
    ("sample_weight", "message"),
    [
        (np.ones(7), "shape"),
        (np.ones((8, 1)), "shape"),
        (np.asarray([1, 1, 1, 1, 1, 1, 1, -1.0]), "nonnegative"),
        (np.asarray([1, 1, 1, 1, 1, 1, 1, np.nan]), "finite"),
        (np.asarray([1, 1, 1, 1, 1, 1, 1, np.inf]), "finite"),
        (np.zeros(8), "zero for every sample"),
        (np.asarray([1, 1, 1, 1, 1, 1, 1, 1e-60]), "single-precision"),
    ],
)
def test_invalid_weights_are_rejected(
    sample_weight: np.ndarray, message: str
) -> None:
    X = np.arange(8.0).reshape(-1, 1)
    y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1])

    with pytest.raises(ValueError, match=message):
        C50Classifier().fit(X, y, sample_weight=sample_weight)
