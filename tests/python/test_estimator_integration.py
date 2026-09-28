"""Integration checks for the scikit-learn estimator protocol."""

from __future__ import annotations

import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from c50.sklearn import C50Classifier
from model_text import without_date
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import get_tags
from sklearn.utils.estimator_checks import check_estimator

X = np.asarray(
    [
        [0.0, 0.0],
        [0.2, 0.1],
        [0.4, 0.3],
        [0.6, 0.4],
        [2.0, 2.1],
        [2.2, 2.0],
        [2.4, 2.3],
        [2.6, 2.5],
    ]
)
Y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1])


def test_common_estimator_checks() -> None:
    check_estimator(C50Classifier(minimum_cases=1))


def test_pipeline_and_grid_search() -> None:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("classify", C50Classifier(minimum_cases=1)),
        ]
    )
    search = GridSearchCV(
        pipeline,
        {
            "classify__model_kind": ["tree", "rules"],
            "classify__trials": [1, 2],
        },
        cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=7),
    )

    search.fit(X, Y)

    assert search.best_estimator_.predict(X).shape == Y.shape
    assert 0 <= search.best_score_ <= 1


def test_grid_search_accepts_multiple_evaluation_metrics() -> None:
    values = np.arange(24, dtype=float).reshape(-1, 1)
    labels = np.asarray([0] * 17 + [1, 0, 1, 0, 1, 1, 1])
    folds = list(
        StratifiedKFold(3, shuffle=True, random_state=11).split(values, labels)
    )
    search = GridSearchCV(
        C50Classifier(),
        {"minimum_cases": [1, 4]},
        scoring={
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro",
        },
        refit="balanced_accuracy",
        cv=folds,
    ).fit(values, labels)

    for index, parameters in enumerate(search.cv_results_["params"]):
        balanced_scores = []
        f1_scores = []
        for training, validation in folds:
            classifier = C50Classifier(**parameters).fit(
                values[training], labels[training]
            )
            predictions = classifier.predict(values[validation])
            balanced_scores.append(
                balanced_accuracy_score(labels[validation], predictions)
            )
            f1_scores.append(
                f1_score(labels[validation], predictions, average="macro")
            )
        assert search.cv_results_["mean_test_balanced_accuracy"][
            index
        ] == pytest.approx(np.mean(balanced_scores))
        assert search.cv_results_["mean_test_f1_macro"][
            index
        ] == pytest.approx(np.mean(f1_scores))
    assert search.best_score_ == max(
        search.cv_results_["mean_test_balanced_accuracy"]
    )
    assert (
        search.best_estimator_.get_params()["minimum_cases"]
        == search.best_params_["minimum_cases"]
    )


def test_clone_and_pickle_preserve_predictions() -> None:
    classifier = C50Classifier(minimum_cases=1, trials=2).fit(X, Y)
    copied = clone(classifier)
    restored = pickle.loads(pickle.dumps(classifier))

    assert not hasattr(copied, "model_")
    assert np.array_equal(restored.predict(X), classifier.predict(X))
    assert np.array_equal(
        restored.predict_proba(X), classifier.predict_proba(X)
    )


def test_independent_estimators_can_fit_concurrently() -> None:
    def fit_and_predict(labels: np.ndarray) -> list[int]:
        classifier = C50Classifier(minimum_cases=1).fit(X, labels)
        return classifier.predict(X).tolist()

    reversed_labels = 1 - Y
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(fit_and_predict, Y),
            executor.submit(fit_and_predict, reversed_labels),
        ]

    assert futures[0].result() == Y.tolist()
    assert futures[1].result() == reversed_labels.tolist()


def test_one_fitted_estimator_can_predict_concurrently() -> None:
    classifier = C50Classifier(minimum_cases=1).fit(X, Y)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(classifier.predict, X) for _ in range(8)]

    for future in futures:
        assert future.result().tolist() == Y.tolist()


def test_sampling_is_reproducible_for_a_fixed_seed() -> None:
    parameters = {
        "minimum_cases": 1,
        "sample_fraction": 0.75,
        "random_state": 13,
    }

    first = C50Classifier(**parameters).fit(X, Y)
    second = C50Classifier(**parameters).fit(X, Y)

    assert without_date(first.model_.serialized_data) == without_date(
        second.model_.serialized_data
    )
    assert np.array_equal(first.predict(X), second.predict(X))


def test_sparse_and_wrong_dimension_inputs_are_rejected() -> None:
    classifier = C50Classifier(minimum_cases=1)

    with pytest.raises(TypeError, match="Sparse data was passed"):
        classifier.fit(sparse.csr_matrix(X), Y)
    with pytest.raises(ValueError, match="2D array"):
        classifier.fit(X[:, 0], Y)


def test_pandas_categories_names_and_missing_values() -> None:
    frame = pd.DataFrame(
        {
            "signal": X[:, 0],
            "group": pd.Categorical(["a", "a", None, "a", "b", "b", "b", "b"]),
        }
    )
    classifier = C50Classifier(
        minimum_cases=1, categorical_features=["group"]
    ).fit(frame, pd.Series(Y))

    assert classifier.feature_names_in_.tolist() == ["signal", "group"]
    assert classifier.categorical_features_.tolist() == [1]
    assert classifier.categories_[1].tolist() == ["a", "b"]
    np.testing.assert_array_equal(classifier.predict(frame), Y)
    restored = pickle.loads(pickle.dumps(classifier))
    np.testing.assert_array_equal(
        restored.predict_proba(frame), classifier.predict_proba(frame)
    )
    with pytest.raises(ValueError, match="order"):
        classifier.predict(frame[["group", "signal"]])


def test_nullable_dataframe_values_are_missing() -> None:
    groups = ["a", "b"] * (len(Y) // 2) + ["a"] * (len(Y) % 2)
    frame = pd.DataFrame(
        {
            "signal": pd.array(X[:, 0], dtype="Float64"),
            "group": pd.array(groups, dtype="string"),
        }
    )
    frame.loc[1, "signal"] = pd.NA
    frame.loc[2, "group"] = pd.NA
    classifier = C50Classifier(minimum_cases=1).fit(frame, Y)

    assert classifier.feature_names_in_.tolist() == ["signal", "group"]
    assert classifier.categories_[1].tolist() == ["a", "b"]
    np.testing.assert_array_equal(
        classifier.predict(frame.drop(index=[1, 2])), np.delete(Y, [1, 2])
    )
    assert np.isfinite(classifier.predict_proba(frame)).all()


def test_estimator_declares_numpy_only_array_support() -> None:
    assert not get_tags(C50Classifier()).array_api_support
    classifier = C50Classifier(minimum_cases=1).fit(X, Y)
    assert isinstance(classifier.predict(X), np.ndarray)
    assert isinstance(classifier.predict_proba(X), np.ndarray)
