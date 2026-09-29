# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests of estimator input conversion and cost validation."""

from __future__ import annotations

import datetime
import warnings
from typing import Any, Literal

import numpy as np
import pytest
from c50.sklearn import C50Classifier
from model_text import without_date

_rng = np.random.default_rng(5)
X = _rng.normal(size=(60, 3))
Y = (X[:, 0] + 0.5 * X[:, 1] + _rng.normal(scale=0.5, size=60) > 0).astype(
    np.int64
)


class _Dtype:
    """A dtype that NumPy cannot interpret, as PyTorch's is."""

    def __repr__(self) -> str:
        return "fake.dtype"


class _Stub:
    """Base of the stubs, which hold a NumPy array and expose one protocol.

    Args:
        values: Input values in row order.
    """

    def __init__(self, values: np.ndarray) -> None:
        self._values = values


class _TensorLike(_Stub):
    """Has `__array__` and a `dtype` that is not a NumPy dtype.

    Attributes:
        dtype: NumPy dtype to inspect.
    """

    dtype = _Dtype()

    def __array__(
        self, dtype: Any = None, copy: bool | None = None
    ) -> np.ndarray:
        return np.asarray(self._values, dtype=dtype)


class _PolarsLike(_TensorLike):
    """A `_TensorLike` whose `to_numpy` accepts no `dtype`."""

    def to_numpy(self) -> np.ndarray:
        return self._values


def test_foreign_dtype_does_not_prevent_fit_or_prediction() -> None:
    values = _PolarsLike(X)
    classifier = C50Classifier(minimum_cases=1).fit(values, Y)
    reference = C50Classifier(minimum_cases=1).fit(X, Y)

    assert without_date(classifier.model_.serialized_data) == without_date(
        reference.model_.serialized_data
    )
    np.testing.assert_array_equal(
        classifier.predict(values), reference.predict(X)
    )
    np.testing.assert_array_equal(
        classifier.predict_proba(values), reference.predict_proba(X)
    )


def _same_classifier(a: C50Classifier, b: C50Classifier) -> None:
    assert without_date(a.model_.serialized_data) == without_date(
        b.model_.serialized_data
    )
    np.testing.assert_array_equal(a.classes_, b.classes_)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def _call(role: str, values: Any) -> Any:
    classifier = C50Classifier(minimum_cases=1)
    if role == "fit_X":
        return classifier.fit(values, Y)
    return classifier.fit(X, Y).predict(values)


class _FailsOnce:
    """A table whose first conversion raises and whose later ones succeed.

    Args:
        error: Exception the test double will raise.

    Attributes:
        columns: Column labels exposed by the table protocol.
        shape: Dimensions reported by the test double.
    """

    columns = (0, 1, 2)
    shape = X.shape

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    def __array__(
        self, dtype: Any = None, copy: bool | None = None
    ) -> np.ndarray:
        self.calls += 1
        if self.calls == 1:
            raise self.error
        return np.asarray(X, dtype=dtype)


@pytest.mark.parametrize("role", ["fit_X", "predict_X"])
def test_a_table_conversion_that_fails_once_raises_value_error(
    role: str,
) -> None:
    table = _FailsOnce(RuntimeError("the library failed"))
    with pytest.raises(ValueError, match="X cannot be converted") as caught:
        _call(role, table)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert table.calls == 1


@pytest.mark.parametrize("role", ["fit_X", "predict_X"])
def test_exhausted_memory_propagates_from_a_table_conversion(
    role: str,
) -> None:
    table = _FailsOnce(MemoryError("the table does not fit"))
    with pytest.raises(MemoryError, match="does not fit"):
        _call(role, table)
    assert table.calls == 1


@pytest.mark.parametrize("role", ["fit_X", "predict_X"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_a_base_exception_propagates_from_a_table_conversion(
    role: str, error: type[BaseException]
) -> None:
    # The time probe converts a table before scikit-learn does. An interrupt
    # during that conversion is not an `Exception`, so the estimator neither
    # translates nor ignores it.
    table = _FailsOnce(error())
    with pytest.raises(error):
        _call(role, table)
    assert table.calls == 1


_two_classes = (X[:, 0] > 0).astype(np.int64)


def _fit_costs(cost_matrix: Any) -> C50Classifier:
    return C50Classifier(minimum_cases=1, cost_matrix=cost_matrix).fit(
        X, _two_classes
    )


def _same_costs(candidate: C50Classifier, reference: C50Classifier) -> None:
    _same_classifier(candidate, reference)
    np.testing.assert_array_equal(
        candidate.cost_matrix_, reference.cost_matrix_
    )


# A cost that converts to a different float on each call.
class _ChangingCost(float):
    calls = 0

    def __float__(self) -> float:
        type(self).calls += 1
        return 2.0 if type(self).calls == 1 else -2.0


def test_costs_convert_once_for_training_and_the_fitted_matrix() -> None:
    _ChangingCost.calls = 0
    matrix = np.array([[0, _ChangingCost(2)], [1, 0]], dtype=object)
    fitted = _fit_costs(matrix)
    assert fitted.cost_matrix_[0, 1] == 2.0
    assert "class_0, class_1: 2\n" in fitted.model_.costs_data
    assert _ChangingCost.calls == 1


def test_fitted_cost_matrix_does_not_alias_the_callers_array() -> None:
    matrix = np.array([[0.0, 2.5], [1.5, 0.0]])
    fitted = _fit_costs(matrix)
    assert not np.shares_memory(fitted.cost_matrix_, matrix)
    matrix[0, 1] = 7.0
    assert fitted.cost_matrix_[0, 1] == 2.5


@pytest.mark.parametrize(
    "cost_matrix",
    [
        np.array([[0, 2 + 5j], [1, 0]]),
        [[0, 2 + 5j], [1, 0]],
        np.array([[0, 2], [1, 0]]).astype("timedelta64[D]"),
        np.array([[0, 2], [1, 0]]).astype("timedelta64[ns]"),
        np.array([[0, 2], [1, 0]]).astype("datetime64[D]"),
    ],
    ids=["complex-array", "complex-list", "days", "nanoseconds", "dates"],
)
def test_cost_matrix_of_another_kind_raises_value_error(
    cost_matrix: Any,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="real numbers"):
            _fit_costs(cost_matrix)


def _cost_matrix_with(element: object) -> np.ndarray:
    matrix = np.array([[0, 0], [1, 0]], dtype=object)
    matrix[0, 1] = element
    return matrix


class _FloatDate(datetime.date):
    def __float__(self) -> float:
        return 2.0


class _FloatDateTime(datetime.datetime):
    def __float__(self) -> float:
        return 2.0


class _FloatTimedelta(datetime.timedelta):
    def __float__(self) -> float:
        return 2.0


class _FloatComplex(complex):
    def __float__(self) -> float:
        return 2.0


_SCAN_MESSAGE = "not complex, datetime, or timedelta"
_CONVERSION_MESSAGE = "convert to float"


def _not_real_costs() -> dict[str, tuple[Any, str]]:
    """Cost matrices with a refused element, and the message of the refusal.

    The scan of `validate_costs` reaches only the elements that convert to
    `float`, and refuses those that have a refused type or dtype. The builtin
    date, duration, and complex values fail the conversion first.

    Returns:
        Invalid inputs and expected messages keyed by case name.
    """
    two = np.timedelta64(2, "ns")
    scan, conversion = _SCAN_MESSAGE, _CONVERSION_MESSAGE
    return {
        "timedelta64-object-array": (
            np.array([[0, two], [two, 0]], object),
            scan,
        ),
        "int-and-timedelta64-list": (
            [[0, two], [np.timedelta64(1, "ns"), 0]],
            scan,
        ),
        "datetime64-object-array": (
            _cost_matrix_with(np.datetime64(2, "ns")),
            scan,
        ),
        "complex128": (_cost_matrix_with(np.complex128(2)), scan),
        "complex64": (_cost_matrix_with(np.complex64(2)), scan),
        "clongdouble": (_cost_matrix_with(np.clongdouble(2)), scan),
        "date-subclass": (_cost_matrix_with(_FloatDate(2000, 1, 2)), scan),
        "datetime-subclass": (
            _cost_matrix_with(_FloatDateTime(2000, 1, 2)),
            scan,
        ),
        "timedelta-subclass": (
            _cost_matrix_with(_FloatTimedelta(days=2)),
            scan,
        ),
        "complex-subclass": (_cost_matrix_with(_FloatComplex(2)), scan),
        "0d-timedelta64-array": (_cost_matrix_with(np.array(two)), scan),
        "0d-datetime64-array": (
            _cost_matrix_with(np.array(np.datetime64(2, "ns"))),
            scan,
        ),
        "0d-complex128-array": (
            _cost_matrix_with(np.array(2 + 0j)),
            scan,
        ),
        "datetime": (
            _cost_matrix_with(datetime.datetime(2000, 1, 2)),
            conversion,
        ),
        "date": (_cost_matrix_with(datetime.date(2000, 1, 2)), conversion),
        "timedelta": (
            _cost_matrix_with(datetime.timedelta(days=2)),
            conversion,
        ),
        "complex": (_cost_matrix_with(2 + 0j), conversion),
    }


@pytest.mark.parametrize("name", list(_not_real_costs()))
def test_cost_matrix_with_time_or_complex_objects_raises_value_error(
    name: str,
) -> None:
    # NumPy converts a time scalar in an object array to a count of units, and
    # a complex scalar to its real part. Neither is a cost. The scan refuses
    # them by their type or dtype kind. Each type that only `_NOT_REAL` covers,
    # and each dtype kind that `_is_not_real` checks, has a case here. The
    # builtin values fail to convert, and the message says which refusal
    # raised.
    matrix, message = _not_real_costs()[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=message):
            _fit_costs(matrix)


def test_cost_matrix_with_a_0d_xarray_element_raises_value_error() -> None:
    xarray = pytest.importorskip("xarray")
    two = np.timedelta64(2, "ns")
    for element in (
        xarray.DataArray(two),
        xarray.DataArray(np.datetime64(2, "ns")),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match=_SCAN_MESSAGE):
                _fit_costs(_cost_matrix_with(element))


class _RaisingDtype:
    """Converts to float, and raises `error` when `dtype` is read.

    Args:
        error: Exception the test double will raise.
    """

    def __init__(self, error: Exception) -> None:
        self._error = error

    def __float__(self) -> float:
        return 2.0

    @property
    def dtype(self) -> np.dtype:
        raise self._error


class _GetattrKeyError:
    """Converts to float, and raises `KeyError` for every other attribute."""

    def __float__(self) -> float:
        return 2.0

    def __getattr__(self, name: str) -> object:
        raise KeyError(name)


class _RecursiveDtype:
    """Converts to float, and reads its own `dtype` without end."""

    def __float__(self) -> float:
        return 2.0

    @property
    def dtype(self) -> np.dtype:
        return self.dtype


class _WarningDtype:
    """Converts to float, and warns when `dtype` is read."""

    def __float__(self) -> float:
        return 2.0

    @property
    def dtype(self) -> np.dtype:
        warnings.warn("dtype is deprecated", DeprecationWarning, stacklevel=2)
        return np.dtype(np.float64)


def _dtype_read_failures() -> dict[str, tuple[Any, type[BaseException]]]:
    return {
        "runtime-error": (
            _RaisingDtype(RuntimeError("no dtype here")),
            RuntimeError,
        ),
        "type-error": (_RaisingDtype(TypeError("no dtype here")), TypeError),
        "not-implemented": (
            _RaisingDtype(NotImplementedError("no dtype here")),
            NotImplementedError,
        ),
        "getattr-key-error": (_GetattrKeyError(), KeyError),
        "recursion": (_RecursiveDtype(), RecursionError),
        "warning-as-error": (_WarningDtype(), DeprecationWarning),
    }


@pytest.mark.parametrize("name", list(_dtype_read_failures()))
def test_cost_element_whose_dtype_read_raises_value_error(name: str) -> None:
    # Reading `dtype` follows the policy of the conversion to float: any
    # exception but `AttributeError` and `MemoryError` becomes the documented
    # `ValueError`, chained to the original.
    element, cause = _dtype_read_failures()[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=_CONVERSION_MESSAGE) as caught:
            _fit_costs(_cost_matrix_with(element))
    assert isinstance(caught.value.__cause__, cause)
    assert str(caught.value.__cause__) in str(caught.value)


def test_cost_element_without_a_readable_dtype_trains() -> None:
    # `AttributeError` means that the element has no dtype.
    element = _RaisingDtype(AttributeError("no dtype here"))
    _same_costs(
        _fit_costs(_cost_matrix_with(element)),
        _fit_costs(_cost_matrix_with(2.0)),
    )


def test_memory_error_reading_a_cost_element_dtype_propagates() -> None:
    with pytest.raises(MemoryError):
        _fit_costs(_cost_matrix_with(_RaisingDtype(MemoryError())))


def test_cost_element_whose_dtype_read_warns_trains_without_a_filter() -> None:
    with pytest.warns(DeprecationWarning, match="dtype is deprecated"):
        candidate = _fit_costs(_cost_matrix_with(_WarningDtype()))
    _same_costs(candidate, _fit_costs(_cost_matrix_with(2.0)))


@pytest.mark.parametrize(
    ("element", "value"),
    [
        (np.array(2), 2.0),
        (np.array(2.5), 2.5),
        (np.float32(2), 2.0),
        (np.True_, 1.0),
    ],
    ids=["0d-int", "0d-float", "float32", "bool"],
)
def test_cost_matrix_with_a_real_numpy_element_still_trains(
    element: object, value: float
) -> None:
    reference = _fit_costs(np.array([[0.0, value], [1.0, 0.0]]))
    _same_costs(_fit_costs(_cost_matrix_with(element)), reference)


class _RealWithDtypeAttribute:
    """Converts to float, and has a `dtype` attribute of any kind.

    Args:
        dtype: NumPy dtype to inspect.
    """

    def __init__(self, dtype: object) -> None:
        self.dtype = dtype

    def __float__(self) -> float:
        return 2.0


class _RealWithComplexArray:
    """Converts to float, and to a complex array through `__array__`."""

    def __float__(self) -> float:
        return 2.0

    def __array__(
        self, dtype: Any = None, copy: bool | None = None
    ) -> np.ndarray:
        return np.asarray(2 + 0j, dtype=dtype)


@pytest.mark.parametrize(
    "element",
    [
        _RealWithDtypeAttribute("complex128"),
        _RealWithDtypeAttribute(np.complex128),
        _RealWithDtypeAttribute(None),
        _RealWithComplexArray(),
    ],
    ids=["dtype-string", "dtype-type", "dtype-none", "complex-array"],
)
def test_cost_element_converting_to_float_trains_with_that_value(
    element: object,
) -> None:
    # The scan refuses an element by its type, or by a NumPy dtype that it
    # carries as `dtype`. It converts no element to an array, and it reads no
    # other `dtype` as a NumPy dtype, so an object that converts to float is a
    # real cost.
    _same_costs(
        _fit_costs(_cost_matrix_with(element)),
        _fit_costs(_cost_matrix_with(2.0)),
    )


@pytest.mark.parametrize("name", ["Timestamp", "Timedelta"])
def test_cost_matrix_with_pandas_time_element_raises_value_error(
    name: str,
) -> None:
    pandas = pytest.importorskip("pandas")
    element = {
        "Timestamp": pandas.Timestamp("2000-01-02"),
        "Timedelta": pandas.Timedelta(days=2),
    }[name]
    with pytest.raises(ValueError, match=_CONVERSION_MESSAGE):
        _fit_costs(_cost_matrix_with(element))


def _cost_objects() -> dict[str, Any]:
    return {
        "complex-objects": np.array([[0, 2 + 5j], [1, 0]], dtype=object),
        "timedelta-objects": [[0, datetime.timedelta(days=2)], [1, 0]],
        "dict": {0: 1.0, 1: 2.0},
        "generator": (row for row in [[0, 2], [1, 0]]),
        "text": [["a", "b"], ["c", "d"]],
    }


@pytest.mark.parametrize("name", list(_cost_objects()))
def test_cost_matrix_that_does_not_convert_to_float_raises_value_error(
    name: str,
) -> None:
    with pytest.raises(ValueError, match="real numbers") as excinfo:
        _fit_costs(_cost_objects()[name])
    assert excinfo.value.__cause__ is not None


class _FloatRaises:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def __float__(self) -> float:
        raise self.error


def test_cost_matrix_that_exhausts_memory_propagates_memory_error() -> None:
    # The conversion of one element may exhaust memory. That is not a property
    # of the matrix, so it is not a ValueError.
    matrix = _cost_matrix_with(_FloatRaises(MemoryError("exhausted")))
    with pytest.raises(MemoryError, match="exhausted"):
        _fit_costs(matrix)
    matrix = _cost_matrix_with(_FloatRaises(ValueError("refused")))
    with pytest.raises(ValueError, match="real numbers") as excinfo:
        _fit_costs(matrix)
    assert isinstance(excinfo.value.__cause__, ValueError)


def test_sparse_frame_can_have_a_column_named_dtype() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "dtype": pd.Series(range(8), dtype="Int64"),
            "sparse": pd.arrays.SparseArray([0, 0, 0, 1, 2, 0, 0, 0]),
        }
    )
    labels = [0] * 4 + [1] * 4

    with pytest.warns(UserWarning, match="sparse columns"):
        estimator = C50Classifier().fit(frame, labels)
    with pytest.warns(UserWarning, match="sparse columns"):
        np.testing.assert_array_equal(estimator.predict(frame), labels)


def test_nullable_series_uses_the_feature_shape_check() -> None:
    pd = pytest.importorskip("pandas")
    values = pd.Series(range(8), dtype="Int64")
    with pytest.raises(ValueError, match=r"2D|2-dimensional"):
        C50Classifier().fit(values, [0] * 4 + [1] * 4)


@pytest.mark.parametrize("selection", [None, "from_dtype"])
def test_mixed_sparse_frame_preserves_ordered_categories(
    selection: Literal["from_dtype"] | None,
) -> None:
    pd = pytest.importorskip("pandas")
    levels = list("fedcba")
    labels = np.concatenate(
        [np.arange(8) < positives for positives in (4, 4, 6, 1, 5, 4)]
    )
    frame = pd.DataFrame(
        {
            "constant": np.zeros(len(labels)),
            "level": pd.Categorical(
                np.repeat(levels, 8),
                categories=[*levels, "unused"],
                ordered=True,
            ),
            "nullable": pd.array([pd.NA] * len(labels), dtype="Int64"),
        }
    )
    mixed = frame.assign(constant=pd.arrays.SparseArray(frame["constant"]))
    prediction = pd.DataFrame(
        {
            "constant": np.zeros(8),
            "level": pd.Categorical(
                [*levels, "unused", None],
                categories=["unused", *reversed(levels)],
            ),
            "nullable": pd.array([pd.NA] * 8, dtype="Int64"),
        }
    )
    mixed_prediction = prediction.assign(
        constant=pd.arrays.SparseArray(prediction["constant"])
    )
    dense = C50Classifier(categorical_features=selection).fit(frame, labels)
    with pytest.warns(UserWarning, match="sparse columns"):
        fitted = C50Classifier(categorical_features=selection).fit(
            mixed, labels
        )

    assert fitted.model_.names_data == dense.model_.names_data
    np.testing.assert_array_equal(fitted.categories_[1], levels)
    expected = dense.predict_proba(prediction)
    np.testing.assert_array_equal(expected[-2], expected[-1])
    with pytest.warns(UserWarning, match="sparse columns"):
        np.testing.assert_array_equal(
            fitted.predict_proba(mixed_prediction), expected
        )


def test_mixed_sparse_frame_preserves_categorical_integer_dtype() -> None:
    pd = pytest.importorskip("pandas")
    levels = [2**24, 2**24 + 1]
    labels = np.tile([0, 1], 8)
    frame = pd.DataFrame(
        {
            "constant": pd.arrays.SparseArray(np.zeros(len(labels))),
            "category": pd.Categorical(np.tile(levels, 8)),
            "nullable": pd.array([pd.NA] * len(labels), dtype="Float64"),
        }
    )
    with pytest.warns(UserWarning, match="sparse columns"):
        fitted = C50Classifier(categorical_features="from_dtype").fit(
            frame, labels
        )
    with pytest.warns(UserWarning, match="sparse columns"):
        np.testing.assert_array_equal(fitted.predict(frame), labels)


def test_mixed_sparse_frame_keeps_nullable_integer_categories_exact() -> None:
    pd = pytest.importorskip("pandas")
    levels = [2**53, 2**53 + 1]
    labels = np.tile([0, 1], 8)
    frame = pd.DataFrame(
        {
            "constant": pd.arrays.SparseArray(np.zeros(len(labels))),
            "level": pd.array(np.tile(levels, 8), dtype="Int64"),
        }
    )
    with pytest.warns(UserWarning, match="sparse columns"):
        fitted = C50Classifier(categorical_features=["level"]).fit(
            frame, labels
        )

    assert fitted.categories_[1].tolist() == levels
    with pytest.warns(UserWarning, match="sparse columns"):
        np.testing.assert_array_equal(fitted.predict(frame), labels)


def test_cost_matrix_with_a_nullable_pandas_value_raises_value_error() -> None:
    pd = pytest.importorskip("pandas")
    matrix = pd.DataFrame([[0, pd.NA], [1, 0]], dtype="Int64")
    with pytest.raises(ValueError, match=_CONVERSION_MESSAGE) as excinfo:
        _fit_costs(matrix)
    assert excinfo.value.__cause__ is not None


# Weight conversion must use the foreign array protocol. Its to_numpy method
# does not accept the keyword used for a pandas extension dtype.
def test_polars_like_weights_do_not_use_the_pandas_conversion() -> None:
    W = np.linspace(0.5, 2.0, 60)
    _same_weighted_classifier(_PolarsLike(W), W)


def _fit_with_weights(weights: Any) -> C50Classifier:
    return C50Classifier(minimum_cases=1).fit(X, Y, sample_weight=weights)


def _same_weighted_classifier(weights: Any, expected: np.ndarray) -> None:
    fitted = _fit_with_weights(weights)
    reference = _fit_with_weights(expected)
    assert without_date(fitted.model_.serialized_data) == without_date(
        reference.model_.serialized_data
    )
    np.testing.assert_array_equal(fitted.predict(X), reference.predict(X))
    np.testing.assert_array_equal(
        fitted.predict_proba(X), reference.predict_proba(X)
    )


def test_polars_series_weights_train() -> None:
    pl = pytest.importorskip("polars")
    W = np.linspace(0.5, 2.0, 60)
    for make in (pl.Series, lambda w: pl.DataFrame({"w": w})["w"]):
        _same_weighted_classifier(make(W), W)
    ints = np.arange(60) % 3 + 1
    _same_weighted_classifier(pl.Series(ints), ints)
    _same_weighted_classifier(pl.Series(ints % 2 == 0), ints % 2 == 0)


def test_polars_and_pyarrow_missing_weights_raise_value_error() -> None:
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    W = np.linspace(0.5, 2.0, 60)
    nulls = [None if i == 3 else float(w) for i, w in enumerate(W)]
    for weights in (
        pl.Series(nulls),
        pl.Series([np.nan, *W[1:]]),
        pa.array(nulls),
        pa.chunked_array([nulls]),
    ):
        with pytest.raises(ValueError, match="finite"):
            _fit_with_weights(weights)
