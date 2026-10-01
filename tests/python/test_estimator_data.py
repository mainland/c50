"""Tests for array-to-C5.0 data encoding."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from c50._data import dataframe_columns, encode_costs, fit_schema
from model_text import without_date


def test_schema_encodes_continuous_and_categorical_features() -> None:
    X = np.asarray(
        [
            [0.5, "red"],
            [1.25, "blue"],
            [2.0, "red"],
        ],
        dtype=object,
    )

    schema = fit_schema(X, categorical_features=(1,))

    assert schema.categorical_indices == (1,)
    assert schema.categories == ((), ("red", "blue"))
    assert schema.names_data(2) == (
        "class_0, class_1.\n\nfeature_0: continuous.\n"
        "feature_1: value_0, value_1.\n"
    )
    assert schema.dense_data(X, "error") == pytest.approx(
        np.asarray([[0.5, 0], [1.25, 1], [2, 0]], dtype=float)
    )


def test_schema_infers_categories_and_encodes_missing_values() -> None:
    X = np.asarray(
        [
            [1.0, "alpha"],
            [np.nan, None],
        ],
        dtype=object,
    )

    schema = fit_schema(X, categorical_features=None)

    assert schema.categorical_indices == (1,)
    encoded = schema.dense_data(X, "error")
    assert encoded[0] == pytest.approx([1.0, 0.0])
    assert np.all(np.isnan(encoded[1]))


def test_categorical_inference_agrees_for_object_and_coded_columns() -> None:
    frame = pd.DataFrame(
        {
            "absent": pd.Series([None, None, None], dtype=object),
            "numeric": pd.Series([1, 2, None], dtype=object),
            "mixed": pd.Series([1, "two", None], dtype=object),
        }
    )
    coded = frame.astype("category")
    coded["numeric"] = coded["numeric"].cat.add_categories(["unused"])

    expected = fit_schema(dataframe_columns(frame), categorical_features=None)
    actual = fit_schema(dataframe_columns(coded), categorical_features=None)

    assert expected.categorical_indices == actual.categorical_indices == (2,)
    assert expected.categories == actual.categories == ((), (), (1, "two"))


def test_schema_accepts_named_categorical_features() -> None:
    X = np.asarray([[1, 10], [2, 20]], dtype=float)

    schema = fit_schema(
        X,
        categorical_features=("code",),
        feature_names=("measurement", "code"),
    )

    assert schema.categorical_indices == (1,)
    assert schema.categories == ((), (10.0, 20.0))


def test_schema_rejects_invalid_categorical_selection() -> None:
    X = np.asarray([[1, 2], [3, 4]])

    with pytest.raises(ValueError, match="feature names"):
        fit_schema(X, categorical_features=("kind",))
    with pytest.raises(ValueError, match="outside"):
        fit_schema(X, categorical_features=(2,))
    with pytest.raises(ValueError, match="repeated"):
        fit_schema(X, categorical_features=(1, 1))


def test_categorical_feature_index_rejects_durations() -> None:
    X = np.asarray([[1, 2], [3, 4]])

    schema = fit_schema(X, categorical_features=(np.int64(0),))
    assert schema.categorical_indices == (0,)
    with pytest.raises(TypeError, match="integer indices or names"):
        fit_schema(X, categorical_features=(np.timedelta64(0, "ns"),))


def test_schema_controls_unseen_category_behavior() -> None:
    schema = fit_schema(
        np.asarray([["red"], ["blue"]], dtype=object),
        categorical_features=(0,),
    )
    unseen = np.asarray([["green"]], dtype=object)

    with pytest.raises(ValueError, match="unseen category 'green'"):
        schema.dense_data(unseen, "error")
    assert np.isnan(schema.dense_data(unseen, "missing")[0, 0])


def test_schema_rejects_nonfinite_continuous_values() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        fit_schema(
            np.asarray([[1.0], [np.inf]]),
            categorical_features=(),
        )


def test_strings_are_categories_not_missing_values() -> None:
    X = np.asarray([["nan"], [b"nan"], [""], [None], [np.nan]], dtype=object)

    schema = fit_schema(X, categorical_features=None)

    assert schema.categories == (("nan", b"nan", ""),)
    encoded = schema.dense_data(X, "error")[:, 0]
    np.testing.assert_array_equal(encoded, [0, 1, 2, np.nan, np.nan])


def test_dataframe_columns_keep_numeric_dtypes() -> None:
    frame = pd.DataFrame(
        {
            "real": [0.5, 1.5, 2.5],
            "count": np.asarray([1, 2, 3], dtype=np.uint8),
            "flag": [True, False, True],
            "word": pd.Series(["a", "b", "a"], dtype=object),
            "when": pd.to_datetime([0, 1, 0], unit="D"),
        }
    )

    columns = dataframe_columns(frame)

    assert columns.shape == (3, 5)
    assert [getattr(array, "dtype", None) for array in columns.arrays] == [
        np.dtype(np.float64),
        np.dtype(np.uint8),
        np.dtype(bool),
        np.dtype(object),
        np.dtype(object),
    ]
    assert columns[1:].shape == (2, 5)
    assert columns[1:].arrays[1].tolist() == [2, 3]

    schema = fit_schema(columns, categorical_features=None)
    assert schema.categorical_indices == (2, 3, 4)
    np.testing.assert_array_equal(
        schema.dense_data(columns[1:], "error"),
        np.asarray([[1.5, 2, 1, 1, 1], [2.5, 3, 0, 0, 0]]),
    )


def test_coded_columns_keep_first_occurrence_order() -> None:
    frame = pd.DataFrame(
        {
            "group": pd.Categorical(
                ["b", None, "c", "b", "a"], categories=["a", "b", "c", "d"]
            ),
            "word": pd.array(["y", "x", None, "y", "z"], dtype="string"),
            "count": pd.array([1, None, 3, 4, 5], dtype="Int64"),
        }
    )

    columns = dataframe_columns(frame)
    schema = fit_schema(columns[1:], categorical_features=None)

    assert [type(array).__name__ for array in columns.arrays] == [
        "CodedColumn",
        "CodedColumn",
        "NullableNumbers",
    ]
    assert schema.categories == (("c", "b", "a"), ("x", "y", "z"), ())
    np.testing.assert_array_equal(
        schema.dense_data(columns, "error"),
        np.asarray(
            [
                [1, 1, 1],
                [np.nan, 0, np.nan],
                [0, np.nan, 3],
                [1, 1, 4],
                [2, 2, 5],
            ]
        ),
    )
    declared = fit_schema(columns, categorical_features=(0, 1, 2))
    assert declared.categories[2] == (1, 3, 4, 5)
    assert all(type(value) is int for value in declared.categories[2])


def test_cost_matrix_encoding_uses_predicted_by_actual_order() -> None:
    assert encode_costs(2, [[0, 5], [2, 0]]) == (
        "class_0, class_1: 5\nclass_1, class_0: 2\n"
    )


def test_cost_matrix_validation() -> None:
    with pytest.raises(ValueError, match="shape"):
        encode_costs(2, [[0, 1]])
    with pytest.raises(ValueError, match="nonnegative"):
        encode_costs(2, [[0, -1], [1, 0]])
    with pytest.raises(ValueError, match="diagonal"):
        encode_costs(2, [[1, 1], [1, 0]])


def test_declared_unused_categories_predict_as_missing() -> None:
    from c50.sklearn import C50Classifier

    colors = ["red", "red", "blue", "blue", "red", "blue"] * 3
    size = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] * 3
    y = ["a", "a", "b", "b", "a", "b"] * 3
    used = pd.CategoricalDtype(["blue", "red"])
    declared = pd.CategoricalDtype(["blue", "green", "red"])
    train_used = pd.DataFrame(
        {"color": pd.Series(colors, dtype=used), "size": size}
    )
    train_declared = train_used.astype({"color": declared})

    options = {"categorical_features": "from_dtype", "minimum_cases": 1}
    reference = C50Classifier(**options).fit(train_used, y)
    fitted = C50Classifier(**options).fit(train_declared, y)
    # Declared categories do not change the classifier or fitted categories.
    assert fitted.model_.names_data == reference.model_.names_data
    assert without_date(fitted.model_.serialized_data) == without_date(
        reference.model_.serialized_data
    )
    assert [list(c) for c in fitted.categories_] == [
        list(c) for c in reference.categories_
    ]

    green = pd.DataFrame(
        {
            "color": pd.Series(["green", "green"], dtype=declared),
            "size": [1.0, 6.0],
        }
    )
    missing = pd.DataFrame(
        {"color": pd.Series([None, None], dtype=declared), "size": [1.0, 6.0]}
    )
    np.testing.assert_array_equal(
        fitted.predict_proba(green), fitted.predict_proba(missing)
    )
    # Object arrays carry no dtype, but the category was declared in fitting.
    np.testing.assert_array_equal(
        fitted.predict_proba(green.astype({"color": object})),
        fitted.predict_proba(missing),
    )

    undeclared = pd.DataFrame(
        {"color": pd.Series(["purple"], dtype="category"), "size": [1.0]}
    )
    with pytest.raises(ValueError, match="unseen category 'purple'"):
        fitted.predict(undeclared)
    with pytest.raises(ValueError, match="unseen category 'green'"):
        reference.predict(green)


def test_ordered_categoricals_are_ordered_attributes() -> None:
    from c50.sklearn import C50Classifier

    levels = ["tiny", "small", "medium", "large", "huge"]
    rng = np.random.default_rng(1)
    values = np.asarray(levels)[rng.integers(0, len(levels), 300)]
    y = np.where(np.isin(values, ["large", "huge"]), "big", "little")

    def fit(ordered: bool) -> C50Classifier:
        dtype = pd.CategoricalDtype(levels, ordered=ordered)
        X = pd.DataFrame({"size": pd.Series(values, dtype=dtype)})
        return C50Classifier(categorical_features="from_dtype").fit(X, y)

    ordered = fit(True)
    unordered = fit(False)
    assert "feature_0: [ordered] value_0," in ordered.model_.names_data
    assert "[ordered]" not in unordered.model_.names_data
    # Ordered categories follow the dtype rather than their first occurrence.
    assert list(ordered.categories_[0]) == levels
    assert list(unordered.categories_[0]) != levels

    # An ordered test has three branches: N/A, at or below a cut, and above.
    root = ordered.model_.inspect().trees[0].nodes[0]
    assert len(root.branches) == 3
    assert "'size' in {'tiny', 'small', 'medium'}" in ordered.export_text()
    query = pd.DataFrame(
        {
            "size": pd.Series(
                ["small", "huge"],
                dtype=pd.CategoricalDtype(levels, ordered=True),
            )
        }
    )
    assert ordered.predict(query).tolist() == ["little", "big"]


@pytest.mark.parametrize("value", [1e300, -1e300, 3.5e38, -3.5e38])
def test_values_beyond_single_precision_name_the_feature(value: float) -> None:
    X = np.asarray([[0.0, 1.0], [1.0, 2.0], [2.0, value]])

    with pytest.raises(
        ValueError, match=r"feature 1 .*single-precision.*row 2"
    ):
        fit_schema(X, categorical_features=())


@pytest.mark.parametrize("value", [1e300, -3.5e38])
def test_prediction_values_beyond_single_precision_name_the_feature(
    value: float,
) -> None:
    schema = fit_schema(
        np.asarray([[0.0, 1.0], [1.0, 2.0]]), categorical_features=()
    )
    cases = np.asarray([[0.0, 1.0], [value, 2.0]])

    with pytest.raises(
        ValueError, match=r"feature 0 .*single-precision.*row 1"
    ):
        schema.dense_data(cases, "error")


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
@pytest.mark.parametrize("value", [1e300, np.inf])
def test_prediction_range_errors_name_the_row_in_x(
    method: str, value: float
) -> None:
    from c50.sklearn import C50Classifier

    rng = np.random.default_rng(0)
    X = rng.random((40, 2))
    y = np.where(X[:, 0] > 0.5, "a", "b")
    classifier = C50Classifier(prediction_batch_size=2).fit(X, y)
    cases = rng.random((8, 2))
    cases[5, 1] = value

    with pytest.raises(ValueError, match=r"feature 1 .* in row 5$"):
        getattr(classifier, method)(cases)
    with pytest.raises(ValueError, match=r"feature 1 .* in row 5$"):
        classifier.predict_log_proba(cases)


def test_object_values_beyond_single_precision_name_the_feature() -> None:
    X = np.asarray([[0.0], [1e300], [10**400]], dtype=object)

    with pytest.raises(ValueError, match=r"feature 0 .*single-precision"):
        fit_schema(X, categorical_features=())
    with pytest.raises(ValueError, match=r"feature 0 .*single-precision"):
        fit_schema(X[[0, 2]], categorical_features=())


def test_largest_single_precision_value_is_accepted() -> None:
    limit = float(np.finfo(np.float32).max)
    X = np.asarray([[-limit], [0.0], [limit], [np.nan]])

    schema = fit_schema(X, categorical_features=())

    assert schema.dense_data(X, "error")[0, 0] == -limit

    rounded = np.asarray([[np.nextafter(limit, math.inf)]])
    assert schema.dense_data(rounded, "error")[0, 0] == rounded[0, 0]


def test_tuple_categories_keep_their_fitted_form() -> None:
    from c50.sklearn import C50Classifier

    first = (0.0,)
    second = (1,)
    values = [first, second, (0,), (1.0,)] * 10
    X = np.empty((len(values), 1), dtype=object)
    for row, value in enumerate(values):
        X[row, 0] = value
    y = [0, 1] * 20

    fitted = C50Classifier().fit(X, y)

    categories = fitted.categories_[0]
    assert categories.shape == (2,)
    assert categories.dtype == np.dtype(object)
    assert categories.tolist() == [first, second]
    assert all(type(category) is tuple for category in categories)
    assert categories[0] is first
    assert categories[1] is second
    text = fitted.export_text()
    assert "'(0.0,)'" in text
    assert "'(1,)'" in text
    np.testing.assert_array_equal(fitted.predict(X), y)


@pytest.mark.parametrize("container", ["array", "frame", "nullable"])
@pytest.mark.parametrize(
    ("value", "message"),
    [
        (np.inf, "non-finite value"),
        (1e40, "outside the single-precision range"),
    ],
)
def test_weighted_fit_reports_original_row(
    container: str, value: float, message: str
) -> None:
    from c50.sklearn import C50Classifier

    values = [np.inf, 0.0, value, 1.0]
    if container == "array":
        X = np.asarray(values).reshape(-1, 1)
    elif container == "frame":
        X = pd.DataFrame({"value": values})
    else:
        X = pd.DataFrame({"value": pd.array(values, dtype="Float64")})

    with pytest.raises(ValueError, match=rf"feature 0.*{message} in row 2"):
        C50Classifier().fit(X, [0, 0, 1, 1], sample_weight=[0, 1, 1, 1])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("operation", ["fit", "predict"])
@pytest.mark.parametrize("overflow", ["warn", "raise"])
@pytest.mark.parametrize("object_column", [False, True])
def test_extended_continuous_overflow_reports_original_rows(
    object_column: bool, overflow: str, operation: str
) -> None:
    from c50.sklearn import C50Classifier

    if np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp:
        pytest.skip("longdouble has no wider exponent range than float64")

    X = np.arange(8, dtype=np.longdouble).reshape(-1, 1)
    if object_column:
        X = X.astype(object)
    y = np.repeat([0, 1], 4)
    classifier = C50Classifier(prediction_batch_size=2).fit(X, y)
    X[5, 0] = np.longdouble(np.finfo(np.float64).max) * 2
    weights = np.asarray([1, 0, 1, 0, 1, 1, 1, 1])

    message = r"feature 0 .*single-precision range in row 5$"
    with np.errstate(over=overflow):
        if operation == "fit":
            with pytest.raises(ValueError, match=message):
                classifier.fit(X, y, sample_weight=weights)
        else:
            with pytest.raises(ValueError, match=message):
                classifier.predict(X)


@pytest.mark.parametrize("operation", ["fit", "predict"])
@pytest.mark.parametrize("kind", ["float64", "object", "longdouble"])
def test_continuous_underflow_follows_native_rounding(
    kind: str,
    operation: str,
) -> None:
    from c50.sklearn import C50Classifier

    X = np.arange(8, dtype=kind).reshape(-1, 1)
    X[2, 0] = 1e-40
    if kind == "longdouble":
        if np.finfo(np.longdouble).minexp >= np.finfo(np.float64).minexp:
            pytest.skip("longdouble has no wider exponent range than float64")
        X[1, 0] = np.longdouble(np.finfo(np.float64).tiny) / 3
    y = np.repeat([0, 1], 4)
    reference = C50Classifier().fit(X, y)
    expected = reference.predict(X)

    with np.errstate(under="raise"):
        if operation == "fit":
            classifier = C50Classifier().fit(X, y)
            assert without_date(
                classifier.model_.serialized_data
            ) == without_date(reference.model_.serialized_data)
        else:
            np.testing.assert_array_equal(reference.predict(X), expected)


@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize(
    ("unsigned", "signaling_nan"),
    [(np.uint32, 0x7F800001), (np.uint64, 0x7FF0000000000001)],
)
def test_signaling_nan_continuous_values_are_missing(
    unsigned: type[np.unsignedinteger], signaling_nan: int, nullable: bool
) -> None:
    from c50.sklearn import C50Classifier

    dtype = np.float32 if unsigned is np.uint32 else np.float64
    X = np.arange(8, dtype=dtype).reshape(-1, 1)
    X[2, 0] = np.nan
    y = np.repeat([0, 1], 4)

    def feature_table() -> np.ndarray | pd.DataFrame:
        if nullable:
            values = pd.arrays.FloatingArray(X[:, 0], np.zeros(8, dtype=bool))
            return pd.DataFrame({"feature": values})
        return X

    reference = C50Classifier().fit(feature_table(), y)
    expected = reference.predict(feature_table())
    X.view(unsigned)[2, 0] = signaling_nan

    with np.errstate(invalid="raise"):
        table = feature_table()
        classifier = C50Classifier().fit(table, y)
        actual = classifier.predict(table)
    assert without_date(classifier.model_.serialized_data) == without_date(
        reference.model_.serialized_data
    )
    np.testing.assert_array_equal(actual, expected)
