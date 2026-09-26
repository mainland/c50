"""Tests for array-to-C5.0 data encoding."""

from __future__ import annotations

import dataclasses
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from c50._data import encode_costs, fit_schema, validate_costs
from c50.sklearn import C50Classifier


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
    assert schema.dense_data(X, "error") == pytest.approx(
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
    encoded = schema.dense_data(X, "error")
    assert encoded[0] == pytest.approx([1.0, 0.0])
    assert np.all(np.isnan(encoded[1]))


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
    assert np.isnan(schema.dense_data(unseen, "missing")[0, 0])


def test_schema_rejects_nonfinite_continuous_values() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        fit_schema(
            np.asarray([[1.0], [np.inf]]),
            categorical_features=(),
        )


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

    assert schema.dense_data(X, "error")[0, 0] == -limit

    rounded = np.asarray([[np.nextafter(limit, math.inf)]])
    assert schema.dense_data(rounded, "error")[0, 0] == rounded[0, 0]


@pytest.mark.parametrize("dtype", [np.float64, np.longdouble, object])
def test_continuous_conversion_preserves_range_and_rows(dtype: type) -> None:
    values = np.arange(4, dtype=dtype).reshape(-1, 1)
    schema = fit_schema(values, categorical_features=())
    values[1, 0] = 1e-40
    with np.errstate(all="raise"):
        fit_schema(values, categorical_features=())
        assert schema.dense_data(values, "error")[1, 0] == float(values[1, 0])
    values[1, 0] = 1e40
    with (
        np.errstate(all="raise"),
        pytest.raises(ValueError, match="single-precision range in row 4"),
    ):
        schema.dense_data(values, "error", first_row=3)
    with (
        np.errstate(all="raise"),
        pytest.raises(ValueError, match="single-precision range in row 1"),
    ):
        fit_schema(values, categorical_features=())


@pytest.mark.parametrize(
    ("unsigned", "bits"),
    [(np.uint32, 0x7F800001), (np.uint64, 0x7FF0000000000001)],
)
def test_continuous_array_accepts_signaling_nan(
    unsigned: type[np.unsignedinteger], bits: int
) -> None:
    dtype = np.float32 if unsigned is np.uint32 else np.float64
    values = np.arange(4, dtype=dtype).reshape(-1, 1)
    values.view(unsigned)[1, 0] = bits
    with np.errstate(invalid="raise"):
        schema = fit_schema(values, categorical_features=())
        result = schema.dense_data(values, "error")
    assert np.isnan(result[1, 0])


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
