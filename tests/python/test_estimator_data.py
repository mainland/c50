# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for array-to-C5.0 data encoding."""

from __future__ import annotations

import dataclasses
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from c50 import NOT_APPLICABLE
from c50._data import (
    dataframe_columns,
    encode_costs,
    fit_schema,
    validate_costs,
)
from c50.sklearn import C50Classifier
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
    assert schema.categories == ((), ("blue", "red"))
    assert schema.names_data(2) == (
        "class_0, class_1.\n\nfeature_0: continuous.\n"
        "feature_1: value_0, value_1.\n"
    )
    assert schema.dense_data(X, "error").values == pytest.approx(
        np.asarray([[0.5, 1], [1.25, 0], [2, 1]], dtype=float)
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
    encoded = schema.dense_data(X, "error").values
    assert encoded[0] == pytest.approx([1.0, 0.0])
    assert np.all(np.isnan(encoded[1]))


def test_categorical_inference_agrees_for_object_and_coded_columns() -> None:
    frame = pd.DataFrame(
        {
            "absent": pd.Series([None, NOT_APPLICABLE, None], dtype=object),
            "numeric": pd.Series([1, 2, NOT_APPLICABLE], dtype=object),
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


def test_repeated_feature_name_cannot_select_a_column() -> None:
    X = np.asarray([[1, 10], [2, 20]], dtype=float)
    names = ("a", "a")

    with pytest.raises(ValueError, match=r"'a' labels columns \[0, 1\]"):
        fit_schema(X, categorical_features=("a",), feature_names=names)
    schema = fit_schema(X, categorical_features=(1,), feature_names=names)
    assert schema.categorical_indices == (1,)


def test_schema_rejects_invalid_categorical_selection() -> None:
    X = np.asarray([[1, 2], [3, 4]])

    with pytest.raises(ValueError, match="feature names"):
        fit_schema(X, categorical_features=("kind",))
    with pytest.raises(ValueError, match="outside"):
        fit_schema(X, categorical_features=(2,))
    with pytest.raises(ValueError, match="repeated"):
        fit_schema(X, categorical_features=(1, 1))


@pytest.mark.parametrize("value", [5, 2.5, object()])
def test_non_iterable_categorical_features_name_the_parameter(
    value: object,
) -> None:
    X = np.asarray([[1, 2], [3, 4]])

    with pytest.raises(TypeError, match="categorical_features must be"):
        fit_schema(X, categorical_features=value)  # type: ignore[arg-type]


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
    assert np.isnan(schema.dense_data(unseen, "missing").values[0, 0])


def test_schema_rejects_nonfinite_continuous_values() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        fit_schema(
            np.asarray([[1.0], [np.inf]]),
            categorical_features=(),
        )


def test_strings_are_categories_not_missing_values() -> None:
    X = np.asarray([["nan"], [b"nan"], [""], [None], [np.nan]], dtype=object)

    schema = fit_schema(X, categorical_features=None)

    assert schema.categories == ((b"nan", "", "nan"),)
    encoded = schema.dense_data(X, "error").values[:, 0]
    np.testing.assert_array_equal(encoded, [2, 0, 1, np.nan, np.nan])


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
        schema.dense_data(columns[1:], "error").values,
        np.asarray([[1.5, 2, 0, 1, 1], [2.5, 3, 1, 0, 0]]),
    )


def test_coded_columns_use_dtype_or_sorted_order() -> None:
    frame = pd.DataFrame(
        {
            "group": pd.Categorical(
                ["b", None, "c", "b", "a"], categories=["a", "b", "c", "d"]
            ),
            "word": pd.array(["y", "z", None, "y", "x"], dtype="string"),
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
    # A categorical dtype declares its order, and strings are sorted, so
    # neither depends on the order of the rows.
    assert schema.categories == (("a", "b", "c"), ("x", "y", "z"), ())
    np.testing.assert_array_equal(
        schema.dense_data(columns, "error").values,
        np.asarray(
            [
                [1, 1, 1],
                [np.nan, 2, np.nan],
                [2, np.nan, 3],
                [1, 1, 4],
                [0, 0, 5],
            ]
        ),
    )
    declared = fit_schema(columns, categorical_features=(0, 1, 2))
    assert declared.categories[2] == (1, 3, 4, 5)
    assert all(type(value) is int for value in declared.categories[2])


def test_cost_matrix_encoding_uses_predicted_by_actual_order() -> None:
    assert encode_costs(validate_costs(2, [[0, 5], [2, 0]])) == (
        "class_0, class_1: 5\nclass_1, class_0: 2\n"
    )


def test_cost_matrix_validation() -> None:
    with pytest.raises(ValueError, match="shape"):
        validate_costs(2, [[0, 1]])
    with pytest.raises(ValueError, match="nonnegative"):
        validate_costs(2, [[0, -1], [1, 0]])
    with pytest.raises(ValueError, match="diagonal"):
        validate_costs(2, [[1, 1], [1, 0]])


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
    # Both follow the dtype's category order rather than first occurrence.
    assert list(ordered.categories_[0]) == levels
    assert list(unordered.categories_[0]) == levels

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


def test_partially_ordered_categories_do_not_depend_on_row_order() -> None:
    # frozenset compares by inclusion, so incomparable values sort without an
    # error and would keep the order of the rows.
    values = [frozenset({index}) for index in range(6)]
    rng = np.random.default_rng(0)
    orders = []
    for _ in range(8):
        column = np.empty((len(values), 1), dtype=object)
        for row, value in enumerate(rng.permutation(len(values))):
            column[row, 0] = values[value]
        schema = fit_schema(column, categorical_features=(0,))
        orders.append(list(schema.categories[0]))

    assert all(order == orders[0] for order in orders)


def test_category_order_does_not_depend_on_row_order() -> None:
    frame = pd.DataFrame(
        {
            "word": pd.Series(
                ["pear", "fig", None, "apple", "fig"], dtype=object
            ),
            "text": pd.array(["y", "z", None, "y", "x"], dtype="string"),
            "group": pd.Categorical(
                ["b", None, "c", "b", "a"], categories=["c", "a", "b", "d"]
            ),
            "mixed": pd.Series(["b", 2, "a", 1, True], dtype=object),
        }
    )
    reversed_frame = frame.iloc[::-1].reset_index(drop=True)

    schema = fit_schema(dataframe_columns(frame), categorical_features=None)
    reversed_schema = fit_schema(
        dataframe_columns(reversed_frame), categorical_features=None
    )

    # Strings sort, a categorical dtype keeps its declared order without unused
    # categories, and mixed values group by type name: bool, int, then str.
    assert schema.categories == (
        ("apple", "fig", "pear"),
        ("x", "y", "z"),
        ("c", "a", "b"),
        (True, 1, 2, "a", "b"),
    )
    assert reversed_schema.categories == schema.categories
    assert reversed_schema.names_data(2) == schema.names_data(2)


def test_permuted_training_rows_train_the_same_classifier() -> None:
    from c50.sklearn import C50Classifier

    rng = np.random.default_rng(7)
    rows = 600
    colors = np.asarray(["red", "green", "blue", "cyan", "gray", "pink"])
    shapes = ["circle", "square", "star", "hex"]
    color = colors[rng.integers(0, len(colors), rows)]
    shape = np.asarray(shapes)[rng.integers(0, len(shapes), rows)]
    size = rng.normal(size=rows)
    y = np.where(
        np.isin(color, ["red", "pink"]) ^ (shape == "star") ^ (size > 0.5),
        "yes",
        "no",
    )
    frame = pd.DataFrame(
        {
            "color": pd.Series(color, dtype=object),
            "shape": pd.Categorical(shape, categories=shapes),
            "size": size,
        }
    )

    def body(X: pd.DataFrame, labels: np.ndarray) -> str:
        model = C50Classifier(minimum_cases=1).fit(X, labels).model_
        return without_date(model.serialized_data)

    reference = body(frame, y)
    for seed in range(3):
        order = np.random.default_rng(seed).permutation(rows)
        permuted = frame.iloc[order].reset_index(drop=True)
        assert body(permuted, y[order]) == reference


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


def test_lone_object_value_beyond_single_precision_names_the_feature() -> None:
    X = np.asarray([[0.0], [1e300]], dtype=object)

    with pytest.raises(ValueError, match=r"feature 0 .*single-precision"):
        fit_schema(X, categorical_features=())


def test_negative_categorical_feature_index_is_rejected() -> None:
    X = np.asarray([[1, 2], [3, 4]])

    with pytest.raises(ValueError, match=r"index -1 is outside \[0, 2\)"):
        fit_schema(X, categorical_features=(-1,))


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

    assert schema.dense_data(X, "error").values[0, 0] == -limit

    rounded = np.asarray([[np.nextafter(limit, math.inf)]])
    assert schema.dense_data(rounded, "error").values[0, 0] == rounded[0, 0]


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


@pytest.mark.parametrize(
    "zero",
    [
        np.longdouble(0),
        -np.longdouble(0),
        Decimal("-0"),
        Decimal("0E-500"),
        Fraction(0),
        "-0",
        "0e-9999",
    ],
)
def test_exact_zero_costs_stay_permitted(zero: object) -> None:
    matrix = np.empty((3, 3), dtype=object)
    matrix[:] = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    matrix[0, 1] = zero
    costs = validate_costs(3, matrix)
    assert costs is not None
    assert costs[0, 1] == 0


# An object that converts to float and defines no equality.
class _FloatOnly:
    def __init__(self, value: float) -> None:
        self.value = value

    def __float__(self) -> float:
        return self.value


def test_zero_cost_needs_no_equality_of_its_own() -> None:
    matrix = np.array(
        [
            [_FloatOnly(0.0), _FloatOnly(2.0)],
            [_FloatOnly(1.0), _FloatOnly(0.0)],
        ],
        dtype=object,
    )
    costs = validate_costs(2, matrix)
    assert costs is not None
    assert costs.tolist() == [[0.0, 2.0], [1.0, 0.0]]


@dataclasses.dataclass(frozen=True)
class _Money:
    amount: float

    def __float__(self) -> float:
        return float(self.amount)


class _UnequalMoney(_Money):
    def __eq__(self, other: object) -> bool:
        raise TypeError("cannot compare")

    __hash__ = _Money.__hash__


# A real number whose equality does not recognize the integer 0.
class _ExactReal:
    def __init__(self, value: str) -> None:
        self.value = Fraction(value)

    def __float__(self) -> float:
        return float(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ExactReal) and other.value == self.value

    __hash__ = None  # type: ignore[assignment]


def _cost_matrix(element: object, position: tuple[int, int]) -> object:
    matrix = np.empty((3, 3), dtype=object)
    matrix[:] = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    matrix[position] = element
    return matrix


@pytest.mark.parametrize("position", [(0, 1), (1, 1)])
@pytest.mark.parametrize(
    "zero",
    [
        _Money(0.0),
        _UnequalMoney(0.0),
        _ExactReal("0"),
        np.array(b"0"),
    ],
    ids=["no-equality", "raising-equality", "unequal-to-int", "0d-bytes"],
)
def test_exact_zero_cost_of_any_convertible_type_is_permitted(
    zero: object, position: tuple[int, int]
) -> None:
    costs = validate_costs(3, _cost_matrix(zero, position))
    assert costs is not None
    assert costs[position] == 0


def test_cost_below_the_float64_range_is_a_zero_cost() -> None:
    matrix = _cost_matrix(Decimal("1e-400"), (0, 1))
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.array([0, 1, 2, 0, 1, 2])

    fitted = C50Classifier(minimum_cases=1, cost_matrix=matrix).fit(X, y)

    assert fitted.cost_matrix_[0, 1] == 0.0


# A 0-d array whose index by () returns a new 0-d instance of itself, as the
# zero of a units library does. Unwrapping it never ends, so it fails after a
# bounded number of calls.
class _SelfWrappingZero(np.ndarray):
    calls = 0

    def __getitem__(self, key: object) -> object:
        type(self).calls += 1
        if type(self).calls > 100:
            raise RuntimeError("unwrapped without end")
        if key == ():
            return np.zeros((), dtype=float).view(type(self))
        return super().__getitem__(key)


def test_zero_cost_that_wraps_itself_is_a_zero_cost() -> None:
    _SelfWrappingZero.calls = 0
    zero = np.zeros((), dtype=float).view(_SelfWrappingZero)
    matrix = _cost_matrix(Decimal("2"), (0, 1))
    matrix[1, 0] = zero
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.array([0, 1, 2, 0, 1, 2])

    fitted = C50Classifier(minimum_cases=1, cost_matrix=matrix).fit(X, y)

    assert fitted.cost_matrix_[1, 0] == 0.0


@pytest.mark.parametrize("model_kind", ["tree", "rules"])
def test_one_category_feature_fits_and_hides_the_placeholder(
    model_kind: str,
) -> None:
    X = np.asarray(
        [["a"], ["a"], ["a"], [NOT_APPLICABLE], [NOT_APPLICABLE]] * 3,
        dtype=object,
    )
    y = np.asarray([0, 0, 0, 1, 1] * 3)

    classifier = C50Classifier(model_kind=model_kind, minimum_cases=1).fit(
        X, y
    )
    text = classifier.export_text()
    exported = classifier.export_json()

    assert classifier.categories_[0].tolist() == ["a"]
    assert classifier.predict(X).tolist() == y.tolist()
    assert "value_" not in text
    assert "value_" not in exported
    if model_kind == "tree":
        assert "'feature_0' == '<unused>'" in text
        assert '"<unused>"' in exported
