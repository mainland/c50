# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Encode array data for the C5.0 native interfaces."""

from __future__ import annotations

import contextlib
import datetime
import decimal
import math
import re
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from numbers import Integral, Real
from typing import Any, Literal, NamedTuple, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from ._sentinel import NOT_APPLICABLE

Array: TypeAlias = NDArray[Any]
CategoryKey: TypeAlias = tuple[type[object], object]
UnknownCategoryPolicy: TypeAlias = Literal["error", "missing"]
RowSelection: TypeAlias = slice | NDArray[np.bool_]


class DenseData(NamedTuple):
    """The native dense encoding of a table.

    ``not_applicable`` is ``None`` unless some value is not applicable. It is
    then a Boolean array with the shape of ``values``, true where the input
    held ``NOT_APPLICABLE``. ``values`` holds NaN under it.

    Attributes:
        values: Input values in row order.
        not_applicable: Boolean mask of N/A entries, or None if there are none.
    """

    values: NDArray[np.float64]
    not_applicable: NDArray[np.bool_] | None


@dataclass(frozen=True)
class CodedColumn:
    """A column stored as integer codes into its distinct values.

    Code -1 marks a missing value. pandas categorical and string columns use
    this form so that encoding examines each distinct value once instead of
    every row. ``ordered`` marks an ordered categorical dtype, whose codes
    follow the order of its categories.

    Attributes:
        codes: Integer code per row, with -1 for a missing value.
        values: Distinct values indexed by the nonnegative codes.
        categorical_dtype: Whether the column has a pandas categorical dtype.
        ordered: Whether category order is significant.
    """

    codes: NDArray[np.intp]
    values: Any
    categorical_dtype: bool
    ordered: bool = False

    def __len__(self) -> int:
        """Return the number of rows.

        Returns:
            Number of observations in this column.
        """
        return len(self.codes)

    def __getitem__(self, rows: RowSelection) -> CodedColumn:
        """Return the selected rows with the same distinct values.

        Args:
            rows: Slice or mask selecting the rows to keep.

        Returns:
            Column retaining the original lookup table and category ordering.
        """
        return CodedColumn(
            self.codes[rows], self.values, self.categorical_dtype, self.ordered
        )

    def present_codes(self) -> NDArray[np.intp]:
        """Return the codes that occur, in order of first occurrence.

        Returns:
            Codes ordered by their first row in the input.
        """
        codes, first = np.unique(
            self.codes[self.codes >= 0], return_index=True
        )
        ordered: NDArray[np.intp] = codes[np.argsort(first, kind="stable")]
        return ordered

    def value(self, code: int | np.integer[Any]) -> object:
        """Return the normalized value for a code.

        Args:
            code: Code indexing the distinct values.

        Returns:
            Category value corresponding to the supplied code.
        """
        return _normalize_scalar(self.values[int(code)])

    def objects(self) -> Array:
        """Return an object array with ``None`` for missing values.

        Returns:
            Decoded array with missing codes mapped to None.
        """
        result = np.full(len(self.codes), None, dtype=object)
        present = self.codes >= 0
        result[present] = np.asarray(self.values, dtype=object)[
            self.codes[present]
        ]
        return result


@dataclass(frozen=True)
class NullableNumbers:
    """A pandas numeric extension array, converted once its use is known.

    Continuous features use float64 values with NaN for missing values.
    Categorical features use the Python values, so integer categories remain
    integers.

    Attributes:
        array: Underlying pandas extension array.
    """

    array: Any

    def __len__(self) -> int:
        """Return the number of rows.

        Returns:
            Number of observations in this column.
        """
        return len(self.array)

    def __getitem__(self, rows: RowSelection) -> NullableNumbers:
        """Return the selected rows.

        Args:
            rows: Slice or mask selecting the rows to keep.

        Returns:
            Nullable column restricted to the selected rows.
        """
        return NullableNumbers(self.array[rows])

    def floats(self) -> NDArray[np.float64]:
        """Return float64 values with NaN for missing values.

        Returns:
            Float64 array with missing entries represented by NaN.
        """
        # Widening a signaling NaN may quiet it. It still marks a missing
        # value, even if the extension array did not mask it.
        with np.errstate(invalid="ignore"):
            return np.asarray(
                self.array.to_numpy(dtype=np.float64, na_value=np.nan),
                dtype=np.float64,
            )

    def objects(self) -> Array:
        """Return the object array that pandas produces for the column.

        Returns:
            Pandas object representation in the original row order.
        """
        return np.asarray(self.array.to_numpy(dtype=object), dtype=object)


Column: TypeAlias = Array | CodedColumn | NullableNumbers


@dataclass(frozen=True)
class Columns:
    """Two-dimensional input stored as one array per feature.

    A column keeps its own dtype, so numeric columns of a mixed table can be
    encoded without converting their values to Python objects.

    Attributes:
        arrays: Input columns in feature order.
        rows: Number of observations.
    """

    arrays: tuple[Column, ...]
    rows: int

    @property
    def shape(self) -> tuple[int, int]:
        """Return the number of rows and features."""
        return self.rows, len(self.arrays)

    def __getitem__(self, rows: RowSelection) -> Columns:
        """Return a range of rows, or the rows selected by a mask.

        Args:
            rows: Slice or mask selecting the rows to keep.

        Returns:
            Table with the same features and the selected observations.
        """
        if isinstance(rows, slice):
            count = len(range(*rows.indices(self.rows)))
        else:
            count = int(np.count_nonzero(rows))
        return Columns(tuple(array[rows] for array in self.arrays), count)


def dataframe_columns(frame: Any) -> Columns:
    """Convert pandas DataFrame columns without a common dtype.

    NumPy numeric and Boolean columns keep their dtype. Categorical and string
    columns become codes into their distinct values, and nullable numeric
    columns are converted when the schema determines their use. Other columns
    become object arrays, as they would in a conversion of the whole frame.
    Sparse columns are densified before encoding.

    Args:
        frame: DataFrame to convert.

    Returns:
        Feature columns in their original order.
    """
    # Only pandas creates DataFrames, so it is already imported.
    pandas = sys.modules["pandas"]
    arrays: list[Column] = []
    if any(isinstance(dtype, pandas.SparseDtype) for dtype in frame.dtypes):
        warnings.warn(
            "pandas.DataFrame with sparse columns found. Sparse columns will "
            "be converted to dense arrays.",
            UserWarning,
            stacklevel=3,
        )
    for position in range(frame.shape[1]):
        column = frame.iloc[:, position]
        if isinstance(column.dtype, pandas.SparseDtype):
            column = column.sparse.to_dense()
        dtype = column.dtype
        if isinstance(dtype, np.dtype):
            if dtype.kind in "iufb":
                arrays.append(column.to_numpy())
            else:
                arrays.append(column.to_numpy(dtype=object))
        elif isinstance(dtype, pandas.CategoricalDtype):
            arrays.append(
                CodedColumn(
                    column.cat.codes.to_numpy(dtype=np.intp),
                    dtype.categories,
                    categorical_dtype=True,
                    ordered=bool(dtype.ordered),
                )
            )
        elif isinstance(dtype, pandas.StringDtype):
            # Every value is a str, so equal values have equal category keys
            # and factorize() cannot merge distinct categories.
            codes, uniques = pandas.factorize(column)
            arrays.append(
                CodedColumn(
                    np.asarray(codes, dtype=np.intp),
                    uniques,
                    categorical_dtype=False,
                )
            )
        elif dtype.kind in "iuf":
            arrays.append(NullableNumbers(column.array))
        else:
            arrays.append(column.to_numpy(dtype=object))
    return Columns(tuple(arrays), frame.shape[0])


@dataclass(frozen=True)
class FeatureSchema:
    """Encoding state for one input feature.

    ``declared`` holds the keys of categories that a pandas categorical dtype
    declared during fitting but that no training row used. Prediction treats
    them as missing values instead of unseen categories. An ``ordered`` feature
    lists its categories in increasing order and is a C5.0 ordered discrete
    attribute.

    Attributes:
        categorical: Whether the feature uses category codes.
        categories: Category values in encoding order.
        lookup: Mapping from category keys to native codes.
        declared: Category keys declared by the input dtype.
        ordered: Whether category order is significant.
    """

    categorical: bool
    categories: tuple[object, ...]
    lookup: dict[CategoryKey, int]
    declared: frozenset[CategoryKey] = frozenset()
    ordered: bool = False


@dataclass(frozen=True)
class Schema:
    """Fitted conversion between array values and C5.0 case fields.

    With ``case_weight``, the C5.0 schema ends with a ``case weight`` attribute
    after the features. C5.0 does not use it in classifiers.

    Attributes:
        features: Fitted column encodings in feature order.
        case_weight: Whether the schema includes a case-weight attribute.
    """

    features: tuple[FeatureSchema, ...]
    case_weight: bool = False

    @property
    def categorical_indices(self) -> tuple[int, ...]:
        """Return the indices of categorical features."""
        return tuple(
            index
            for index, feature in enumerate(self.features)
            if feature.categorical
        )

    @property
    def categories(self) -> tuple[tuple[object, ...], ...]:
        """Return fitted categories, empty for continuous features."""
        return tuple(feature.categories for feature in self.features)

    def names_data(self, class_count: int) -> str:
        """Build a names buffer using internal, delimiter-safe identifiers.

        Args:
            class_count: Number of possible class labels.

        Returns:
            C5.0 names-file contents for this schema.

        Raises:
            ValueError: The requested class count is less than two.
        """
        if class_count < 2:
            raise ValueError(
                "C5.0 classification requires at least two classes"
            )

        lines = [
            ", ".join(_class_token(index) for index in range(class_count))
            + ".",
            "",
        ]
        for index, feature in enumerate(self.features):
            if feature.categorical:
                value_count = declared_value_count(len(feature.categories))
                values = ", ".join(
                    category_token(value_index)
                    for value_index in range(value_count)
                )
                ordered = "[ordered] " if feature.ordered else ""
                lines.append(f"feature_{index}: {ordered}{values}.")
            else:
                lines.append(f"feature_{index}: continuous.")
        if self.case_weight:
            lines.append("case weight: continuous.")
        return "\n".join(lines) + "\n"

    def dense_data(
        self,
        X: Array | Columns,
        unknown_categories: UnknownCategoryPolicy,
        case_weights: NDArray[np.float64] | None = None,
        first_row: int = 0,
    ) -> DenseData:
        """Encode features as the native dense matrix representation.

        A cell that holds ``NOT_APPLICABLE`` becomes a true element of the
        returned mask. The mask is built only when some cell does, and is
        ``None`` otherwise.

        A schema with a case-weight attribute encodes ``case_weights`` after
        the features, or missing values when none are given. ``first_row`` is
        the position of the first row of ``X`` in the caller's data, so that a
        range error names the row there.

        Args:
            X: Input features in sample-by-feature order.
            unknown_categories: Policy for categories absent from the fitted
                schema.
            case_weights: Optional per-row weights to encode.
            first_row: Original index of the first row in this batch.

        Returns:
            Encoded feature values and the optional N/A mask.

        Raises:
            TypeError: A feature value has an unsupported type.
            ValueError: The feature count or case weights disagree with the
                schema, a continuous value is out of range, or the category
                policy rejects an unseen value.
        """  # noqa: DOC503
        columns = _as_columns(X)
        if len(columns.arrays) != len(self.features):
            raise ValueError(
                f"X has {len(columns.arrays)} features, but the fitted schema "
                f"expects {len(self.features)}"
            )
        if case_weights is not None and not self.case_weight:
            raise ValueError("the fitted schema has no case-weight attribute")

        width = len(self.features) + self.case_weight
        encoded = np.empty((columns.rows, width), dtype=np.float64, order="C")
        if self.case_weight:
            encoded[:, -1] = math.nan if case_weights is None else case_weights
        not_applicable: NDArray[np.bool_] | None = None
        for feature_index, feature in enumerate(self.features):
            stored = columns.arrays[feature_index]
            if isinstance(stored, CodedColumn) and feature.categorical:
                encoded[:, feature_index], unavailable = _encode_coded(
                    feature, stored, feature_index, unknown_categories
                )
                if unavailable is not None:
                    if not_applicable is None:
                        not_applicable = np.zeros(
                            encoded.shape, dtype=np.bool_
                        )
                    not_applicable[:, feature_index] = unavailable
                continue
            if isinstance(stored, NullableNumbers) and not feature.categorical:
                column = stored.floats()
            else:
                column = _object_values(stored)
            if not feature.categorical and column.dtype.kind in "iuf":
                encoded[:, feature_index] = _continuous_array(
                    column, feature_index, first_row
                )
                continue

            for row_index, value in enumerate(column):
                if value is NOT_APPLICABLE:
                    if not_applicable is None:
                        not_applicable = np.zeros(
                            encoded.shape, dtype=np.bool_
                        )
                    not_applicable[row_index, feature_index] = True
                    encoded[row_index, feature_index] = math.nan
                    continue
                if feature.categorical:
                    encoded[row_index, feature_index] = _encode_category(
                        feature, value, feature_index, unknown_categories
                    )
                else:
                    encoded[row_index, feature_index] = _continuous_value(
                        value, feature_index, first_row + row_index
                    )
        return DenseData(encoded, not_applicable)


def fit_schema(
    X: Array | Columns,
    categorical_features: Sequence[int | str] | Literal["from_dtype"] | None,
    feature_names: Sequence[str] | None = None,
    *,
    input_rows: NDArray[np.intp] | None = None,
) -> Schema:
    """Infer or apply categorical feature selection and fit value mappings.

    ``"from_dtype"`` selects exactly the pandas categorical columns.
    ``input_rows`` holds the original positions when the caller filtered rows.

    Args:
        X: Input features in sample-by-feature order.
        categorical_features: Categorical feature selection.
        feature_names: Names of the input columns, in feature order.
        input_rows: Original row indices used to identify invalid values.

    Returns:
        Schema describing how to encode each fitted feature.
    """
    columns = _as_columns(X)
    if (
        isinstance(categorical_features, str)
        and categorical_features == "from_dtype"
    ):
        selected: set[int] | None = {
            index
            for index, column in enumerate(columns.arrays)
            if isinstance(column, CodedColumn) and column.categorical_dtype
        }
    else:
        selected = _resolve_categorical_features(
            categorical_features,
            len(columns.arrays),
            feature_names,
        )

    features = []
    for index, stored in enumerate(columns.arrays):
        if isinstance(stored, CodedColumn):
            categorical = (
                _infer_coded_categorical(stored)
                if selected is None
                else index in selected
            )
            if categorical:
                features.append(_fit_coded(stored, index))
                continue
            column = stored.objects()
        elif isinstance(stored, NullableNumbers):
            # Every value is a number, so inference selects a continuous
            # feature, and a selected categorical feature keeps integers.
            if selected is not None and index in selected:
                column = stored.objects()
            else:
                column = stored.floats()
        else:
            column = stored
        categorical = (
            _infer_categorical(column)
            if selected is None
            else index in selected
        )
        if categorical:
            categories, lookup = _fit_categories(column, index)
            features.append(FeatureSchema(True, categories, lookup))
        else:
            _validate_continuous(column, index, input_rows)
            features.append(FeatureSchema(False, (), {}))
    return Schema(tuple(features))


# The types of object elements that a cost matrix refuses. NumPy converts a
# `numpy.datetime64` or `numpy.timedelta64` to a float without complaint, as a
# count of units, and a `numpy.complexfloating` to its real part with a
# warning. A `datetime.date`, a `datetime.timedelta`, and a Python `complex`
# fail the conversion, but a subclass that defines `__float__` would not, so
# the scan lists them too. `datetime.date` covers `datetime.datetime` and
# `pandas.Timestamp`, and `datetime.timedelta` covers `pandas.Timedelta`.
# `_is_not_real` adds the elements with such a NumPy dtype.
_NOT_REAL = (
    np.datetime64,
    np.timedelta64,
    datetime.date,
    datetime.timedelta,
    complex,
    np.complexfloating,
)


def _cost_conversion_error(exc: Exception) -> ValueError:
    """Return the error that a cost matrix element failing to convert raises.

    The caller chains it to ``exc``. Reading an element's ``dtype`` and
    converting the matrix to float share this policy, because either can run
    code of an arbitrary object.

    Args:
        exc: Exception raised by the attempted conversion.

    Returns:
        ValueError with the cost-matrix context and conversion diagnostic.
    """
    return ValueError(
        f"cost_matrix must hold real numbers that convert to float: {exc}"
    )


def _is_not_real(element: object) -> bool:
    """Whether a cost matrix element is a date, a duration, or complex.

    Args:
        element: An element of an object array.

    Returns:
        True when the element has a type in ``_NOT_REAL`` or a NumPy complex,
        date, or duration dtype, as a 0-d array or an xarray ``DataArray`` has.

    Raises:
        ValueError: Reading the ``dtype`` of the element raised an exception
            other than ``AttributeError`` or ``MemoryError``.
        MemoryError: Reading the dtype ran out of memory.
    """  # noqa: DOC503
    if isinstance(element, _NOT_REAL):
        return True
    try:
        dtype = getattr(element, "dtype", None)
    except MemoryError:
        raise
    except Exception as exc:
        # `getattr` turns an `AttributeError` into no dtype. A property or a
        # `__getattr__` can raise anything else, as the conversion below can.
        raise _cost_conversion_error(exc) from exc
    return isinstance(dtype, np.dtype) and dtype.kind in "cmM"


def exact_text(element: str | bytes) -> str | None:
    """Return the text of a string value, or ``None`` if it cannot decode.

    NumPy's converter ignores the trailing NULs of a NumPy string or bytes
    scalar, as it does for the elements of a ``U`` or ``S`` array. The exact
    checks must read the same text, so they drop them from such a scalar. A
    Python string keeps them, and ``Decimal`` and ``float`` reject it.

    Args:
        element: Individual value being validated.

    Returns:
        Text to parse, or None if the value has no usable text representation.
    """
    if isinstance(element, np.str_):
        return str(element).rstrip("\x00")
    if isinstance(element, np.bytes_):
        element = bytes(element).rstrip(b"\x00")
    if isinstance(element, str):
        return element
    try:
        return element.decode()
    except UnicodeDecodeError:
        return None


# The context under which a string value is parsed. ``Decimal`` signals an
# unparsable string through the calling thread's context, so a caller who has
# untrapped ``InvalidOperation`` would get a NaN instead of the exception that
# the checks rely on, and every unparsable string would set the caller's flag.
# Every setting is explicit, so that a change to ``decimal.DefaultContext``
# does not reach it.
PARSE_CONTEXT = decimal.Context(
    prec=28,
    rounding=decimal.ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[InvalidOperation],
)


def is_exact_zero(element: Any) -> bool:
    """Return whether the exact value of an accepted value is zero.

    ``Decimal`` cannot parse a string with an exponent of very large magnitude,
    about ``10**18`` or more. Such a string is zero exactly when its mantissa
    is zero, whatever the exponent.

    Args:
        element: Individual value being validated.

    Returns:
        True if the value denotes exactly zero before rounding.
    """
    if isinstance(element, (str, bytes)):
        text = exact_text(element)
        if text is None:
            return False
        with decimal.localcontext(PARSE_CONTEXT):
            try:
                return Decimal(text) == 0
            except InvalidOperation:
                pass
            try:
                return Decimal(re.split("[eE]", text, maxsplit=1)[0]) == 0
            except InvalidOperation:
                return False
    return bool(element == 0)


def validate_costs(
    class_count: int, cost_matrix: object | None
) -> NDArray[np.float64] | None:
    """Convert a predicted-by-actual cost matrix to a validated snapshot.

    The elements convert to ``float64`` once, so a matrix whose elements
    convert differently on each call yields one answer. The snapshot owns its
    storage.

    Args:
        class_count: Number of possible class labels.
        cost_matrix: Costs indexed by predicted class, then actual class.

    Returns:
        A new ``float64`` array of shape ``(class_count, class_count)``, or
        ``None`` for default costs.

    Raises:
        MemoryError: NumPy cannot allocate storage for the conversion.
        ValueError: The cost matrix cannot be converted or violates the cost
            constraints.
    """  # noqa: DOC503
    if cost_matrix is None:
        return None

    try:
        array = np.asarray(cost_matrix)
        kind = array.dtype.kind
        # The policy of the caller for floating-point errors must not decide
        # the result. An overflow becomes an infinity, which the checks below
        # refuse. An underflow becomes a zero, which is the value of the cost.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            costs = (
                None if kind in "cMm" else np.array(cost_matrix, dtype=float)
            )
    except MemoryError:
        raise
    except Exception as exc:
        # NumPy raises TypeError, ValueError, or another exception, depending
        # on the object that fails to convert, such as a complex number in an
        # object array, a missing pandas value, or a dict.
        raise _cost_conversion_error(exc) from exc
    # An object array holds elements that the conversion above accepts but that
    # are not costs: a time scalar of NumPy becomes a count of units, a complex
    # scalar of NumPy becomes its real part, and an array of such a dtype, as
    # a 0-d array is, converts the same way. So does a subclass of `date`,
    # `timedelta`, or `complex` that defines `__float__`. Refuse them as the
    # arrays of those dtypes are refused. The builtin `date`, `timedelta`, and
    # `complex` values fail the conversion first. The matrix holds at most the
    # number of classes squared elements.
    if costs is None or (
        kind == "O" and any(_is_not_real(x) for x in array.flat)
    ):
        raise ValueError(
            "cost_matrix must hold real numbers, not complex, datetime, or "
            "timedelta values"
        )
    expected_shape = (class_count, class_count)
    if costs.shape != expected_shape:
        raise ValueError(
            f"cost_matrix has shape {costs.shape}, expected {expected_shape}"
        )
    if not np.all(np.isfinite(costs)) or np.any(costs < 0):
        raise ValueError("cost_matrix entries must be finite and nonnegative")
    if not np.all(costs.diagonal() == 0):
        raise ValueError("cost_matrix diagonal entries must be zero")
    return costs


def encode_costs(costs: NDArray[np.float64] | None) -> str:
    """Convert a validated cost matrix to C5.0 costs data.

    Args:
        costs: Validated costs from `validate_costs`, or ``None``.

    Returns:
        C5.0 costs text, or an empty string for default costs.
    """
    if costs is None:
        return ""
    class_count = costs.shape[0]
    lines = []
    for predicted in range(class_count):
        for actual in range(class_count):
            if predicted == actual or costs[predicted, actual] == 1:
                continue
            lines.append(
                f"{_class_token(predicted)}, {_class_token(actual)}: "
                f"{_format_number(costs[predicted, actual])}"
            )
    return "\n".join(lines) + ("\n" if lines else "")


def _object_values(column: Column) -> Array:
    return column if isinstance(column, np.ndarray) else column.objects()


def _infer_present_categorical(values: Sequence[object]) -> bool:
    return any(not is_real_number(value) for value in values)


def _infer_coded_categorical(column: CodedColumn) -> bool:
    values = [
        value
        for value in (column.value(code) for code in column.present_codes())
        if value is not NOT_APPLICABLE
    ]
    return _infer_present_categorical(values)


def _fit_coded(column: CodedColumn, feature_index: int) -> FeatureSchema:
    categories: list[object] = []
    keys: dict[CategoryKey, int] = {}
    # The codes of a pandas categorical dtype follow its category order, which
    # an ordered attribute needs and an unordered one keeps. Other coded
    # columns, such as strings, are sorted like object columns.
    codes = (
        np.unique(column.codes[column.codes >= 0])
        if column.categorical_dtype
        else column.present_codes()
    )
    for code in codes:
        value = column.value(code)
        # A category that marks not-applicable values is not a level.
        if value is not NOT_APPLICABLE:
            _add_category(categories, keys, value, feature_index)
    if not column.categorical_dtype:
        categories = _canonical_order(categories)
    lookup = {
        _category_key(value, feature_index): index
        for index, value in enumerate(categories)
    }
    declared: frozenset[CategoryKey] = frozenset()
    if column.categorical_dtype:
        declared = frozenset(
            key
            for key in (
                _category_key(_normalize_scalar(value), feature_index)
                for value in column.values
                if value is not NOT_APPLICABLE
            )
            if key not in lookup
        )
    return FeatureSchema(
        True, tuple(categories), lookup, declared, column.ordered
    )


# Resolutions of a category that is not fitted, and the mark of a
# not-applicable value in a coded column. A fitted category resolves to its
# non-negative index.
_REJECT = -1
_MISSING = -2
_NOT_APPLICABLE = -3


def _resolve_category(
    feature: FeatureSchema,
    value: object,
    feature_index: int,
    unknown_categories: UnknownCategoryPolicy,
) -> int:
    """Decide how prediction treats one normalized category value.

    A fitted category resolves to its index. A category that a dtype declared
    but training did not use always resolves to missing. An unseen category
    resolves to missing under the ``"missing"`` policy and is rejected under
    ``"error"``. Both encoders act on this answer only.

    Args:
        feature: Fitted encoding of this feature.
        value: Normalized value that is neither missing nor not-applicable.
        feature_index: Column index used in diagnostics.
        unknown_categories: Handling of levels missing from the fitted schema.

    Returns:
        The non-negative index of a fitted category, ``_MISSING``, or
        ``_REJECT``.
    """
    key = _category_key(value, feature_index)
    index = feature.lookup.get(key)
    if index is not None:
        return index
    if unknown_categories == "missing" or key in feature.declared:
        return _MISSING
    return _REJECT


def _unseen_category_message(value: object, feature_index: int) -> str:
    return f"X contains unseen category {value!r} in feature {feature_index}"


def _encode_coded(
    feature: FeatureSchema,
    column: CodedColumn,
    feature_index: int,
    unknown_categories: UnknownCategoryPolicy,
) -> tuple[NDArray[np.float64], NDArray[np.bool_] | None]:
    """Return the encoded column and its not-applicable rows, if any.

    The rows are ``None`` when no category of the column marks a value as not
    applicable.

    Args:
        feature: Fitted encoding of this feature.
        column: Column represented by codes and distinct values.
        feature_index: Column index used in diagnostics.
        unknown_categories: Handling of levels missing from the fitted schema.

    Returns:
        Encoded values and an optional Boolean mask of not-applicable entries.

    Raises:
        ValueError: The column contains an unseen category under the error
            policy.
    """
    # Map each code that occurs to its fitted index, to _MISSING if it is to be
    # passed as missing, to _REJECT if it is to be rejected, or to
    # _NOT_APPLICABLE if it marks not-applicable values.
    mapping = np.full(len(column.values), _REJECT, dtype=np.intp)
    marks_not_applicable = False
    for code in np.unique(column.codes[column.codes >= 0]):
        value = column.value(code)
        if value is NOT_APPLICABLE:
            mapping[code] = _NOT_APPLICABLE
            marks_not_applicable = True
            continue
        mapping[code] = _resolve_category(
            feature, value, feature_index, unknown_categories
        )

    encoded = np.full(len(column), math.nan)
    rows = np.flatnonzero(column.codes >= 0)
    unavailable: NDArray[np.bool_] | None = None
    if marks_not_applicable:
        unavailable = np.zeros(len(column), dtype=np.bool_)
        unavailable[rows] = mapping[column.codes[rows]] == _NOT_APPLICABLE
        rows = rows[~unavailable[rows]]
    rows = rows[mapping[column.codes[rows]] != _MISSING]
    indices = mapping[column.codes[rows]]
    rejected = indices == _REJECT
    if np.any(rejected):
        value = column.value(column.codes[rows[np.argmax(rejected)]])
        raise ValueError(_unseen_category_message(value, feature_index))
    encoded[rows] = indices
    return encoded, unavailable


def _as_columns(X: Array | Columns) -> Columns:
    if isinstance(X, Columns):
        return X
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    return Columns(
        tuple(X[:, index] for index in range(X.shape[1])),
        X.shape[0],
    )


def as_integer(value: object) -> int | None:
    """Return a Python int for an integer parameter, or None if invalid.

    Boolean values and durations do not express counts or indices. NumPy
    registers ``timedelta64`` as an integer type.

    Args:
        value: Object supplied as a count argument.

    Returns:
        Integer parameter value, or None for an unsupported input.
    """
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, Integral
    ):
        return None
    return int(value)


def _resolve_categorical_features(
    categorical_features: Sequence[int | str] | None,
    feature_count: int,
    feature_names: Sequence[str] | None,
) -> set[int] | None:
    if categorical_features is None:
        return None
    if isinstance(categorical_features, (str, bytes)):
        raise TypeError(
            "categorical_features must be a sequence of indices or names"
        )
    try:
        entries = list(cast("Sequence[object]", categorical_features))
    except TypeError:
        raise TypeError(
            "categorical_features must be a sequence of indices or names, "
            f"not {type(categorical_features).__name__}"
        ) from None

    positions: dict[str, list[int]] | None = None
    if feature_names is not None:
        positions = {}
        for position, name in enumerate(feature_names):
            positions.setdefault(name, []).append(position)
    selected: set[int] = set()
    # The annotation describes valid input. Entries of any other type reach the
    # checks below.
    for feature in entries:
        if isinstance(feature, str):
            if positions is None:
                raise ValueError(
                    "categorical feature names require input with feature "
                    "names"
                )
            try:
                found = positions[feature]
            except KeyError as exc:
                raise ValueError(
                    f"unknown categorical feature name {feature!r}"
                ) from exc
            if len(found) > 1:
                raise ValueError(
                    f"categorical feature name {feature!r} labels columns "
                    f"{found}; select one by index"
                )
            index = found[0]
        else:
            parsed_index = as_integer(feature)
            if parsed_index is None:
                raise TypeError(
                    "categorical_features entries must be integer indices "
                    "or names"
                )
            index = parsed_index
            if index < 0 or index >= feature_count:
                raise ValueError(
                    f"categorical feature index {index} is outside "
                    f"[0, {feature_count})"
                )
        if index in selected:
            raise ValueError(f"categorical feature {feature!r} is repeated")
        selected.add(index)
    return selected


def _infer_categorical(column: Array) -> bool:
    if column.dtype.kind in "iuf":
        return False
    if column.dtype.kind == "b":
        return True
    values = [
        _normalize_scalar(value)
        for value in column
        if value is not NOT_APPLICABLE and not _is_missing(value)
    ]
    return _infer_present_categorical(values)


def _fit_categories(
    column: Array,
    feature_index: int,
) -> tuple[tuple[object, ...], dict[CategoryKey, int]]:
    categories: list[object] = []
    keys: dict[CategoryKey, int] = {}
    for raw_value in column:
        if raw_value is NOT_APPLICABLE or _is_missing(raw_value):
            continue
        _add_category(
            categories, keys, _normalize_scalar(raw_value), feature_index
        )
    categories = _canonical_order(categories)
    lookup = {
        _category_key(value, feature_index): index
        for index, value in enumerate(categories)
    }
    return tuple(categories), lookup


def _add_category(
    categories: list[object],
    keys: dict[CategoryKey, int],
    value: object,
    feature_index: int,
) -> None:
    """Append a category, or keep the preferred form of an equal one.

    Real numbers other than `bool` share a key when their exact values are
    equal, whatever their types. So `1` and `1.0` are one category, and so are
    an integer and the `numpy.longdouble` equal to it. Any other value shares a
    key only with an equal value of its own type. In particular, `1` and
    `Decimal(1)` are separate categories, because `Decimal` is not a
    `numbers.Real`, and `True` and `1` are separate.

    The stored form of a category must not depend on which equal value occurs
    first for these types. An `int` replaces an equal `float`, and other ties
    between real types go to the type with the smaller module and qualified
    name. Negative zero is stored as positive zero, because it equals zero and
    its sign would otherwise depend on which occurs first. Equal `Decimal` and
    `complex` values can differ in form, such as `Decimal("1.0")` and
    `Decimal("1")`, so the form with the shortest `repr` is kept, and the
    smaller one among equal lengths.

    Every other type keeps the form of its first occurrence, so `categories_`
    can depend on row order for it. Equal aware `datetime` values in different
    time zones, and the tuples `(1,)` and `(1.0,)`, are examples. The
    classifier and its predictions do not depend on the stored form.

    Args:
        categories: Category values in encoding order.
        keys: Index of category keys already present.
        value: Value to convert or inspect.
        feature_index: Feature index used when reporting an unsupported
            category.
    """
    if isinstance(value, (float, np.floating)) and value == 0:
        value = type(value)(0)
    key = _category_key(value, feature_index)
    position = keys.get(key)
    if position is None:
        keys[key] = len(categories)
        categories.append(value)
    else:
        stored = categories[position]
        if type(value) is not type(stored):
            preferred = _representative_rank(value) < _representative_rank(
                stored
            )
        else:
            preferred = isinstance(value, (Decimal, complex)) and _form_rank(
                value
            ) < _form_rank(stored)
        if preferred:
            categories[position] = value


def _representative_rank(value: object) -> tuple[bool, str, str]:
    kind = type(value)
    return (
        not isinstance(value, Integral),
        kind.__module__,
        kind.__qualname__,
    )


def _form_rank(value: object) -> tuple[int, str]:
    form = repr(value)
    return len(form), form


def _by_repr(group: list[object]) -> list[object]:
    """Order values by ``repr``, or keep their order if that raises.

    Args:
        group: Distinct values of one type.

    Returns:
        The values in the order of their ``repr``, or ``group`` itself if any
        ``repr`` raises an exception.
    """
    try:
        return sorted(group, key=repr)
    except Exception:
        return group


def _canonical_order(categories: list[object]) -> list[object]:
    """Order distinct categories independently of the training rows.

    C5.0 can build a different classifier when the same discrete values are
    declared in another order, so the declared order must not depend on the
    order of the rows. Values are grouped by type, with types ordered by module
    and qualified name, and sorted within each type. Real numbers other than
    `bool` form one group, ordered by exact value, because they match by value.
    Every other type is its own group, so `Decimal(1)` and `1` sort in
    different groups. The scalars of ``numpy.datetime64`` and
    ``numpy.timedelta64`` are sorted by unit, step, and count, which never
    compares two units. Values of any other type are put in the order of their
    ``repr`` first, so that a type with only a partial order, such as
    ``frozenset``, sorts the same way for every row order. Values whose
    comparison raises an exception keep their order of first occurrence.

    Args:
        categories: Distinct values for one categorical feature.

    Returns:
        Distinct values in the order used for encoding.
    """
    groups: dict[type[object], list[object]] = {}
    for value in categories:
        groups.setdefault(_category_group(value), []).append(value)
    ordered: list[object] = []
    for kind in sorted(
        groups, key=lambda kind: (kind.__module__, kind.__qualname__)
    ):
        group = groups[kind]
        if issubclass(kind, (np.datetime64, np.timedelta64)):
            ordered.extend(sorted(group, key=_time_order))
            continue
        # Sorting is a best-effort normalization, and a type's comparison may
        # raise any exception: TypeError, ArithmeticError as
        # decimal.InvalidOperation does, or ValueError as pandas 2.2 does for
        # Period values of different frequencies. Any failure means that the
        # group cannot be sorted, so it keeps its order of first occurrence.
        # A type whose comparison is only a partial order, such as frozenset,
        # sorts without raising but leaves incomparable values in input order,
        # so start from an order that does not depend on the rows.
        with contextlib.suppress(Exception):
            if kind is float:
                group = sorted(group, key=_real_identity)
            else:
                group = sorted(cast(list[Any], _by_repr(group)))
        ordered.extend(group)
    return ordered


def _continuous_array(
    column: Array,
    feature_index: int,
    first_row: int = 0,
    *,
    input_rows: NDArray[np.intp] | None = None,
) -> NDArray[np.float64]:
    """Convert a numeric column to the native dense input dtype.

    Test the native float64-to-float32 rounding for overflow, then inspect the
    original value to distinguish an infinity from a finite value that
    overflowed in either cast. Underflow is allowed and NaNs represent missing
    values, including signaling NaNs that a cast may quiet. Fit supplies
    ``input_rows`` for filtered input. Prediction supplies ``first_row`` for
    batches. These two row mappings are mutually exclusive.

    Args:
        column: Input column to encode.
        feature_index: Column index used in diagnostics.
        first_row: Original index of the first row in this batch.
        input_rows: Original row indices used to identify invalid values.

    Returns:
        Dense floating-point values in input order.

    Raises:
        ValueError: A continuous value lies outside the native numeric range.
    """  # noqa: DOC503
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = np.asarray(column, dtype=np.float64)
        narrowed = values.astype(np.float32)
    bad = np.flatnonzero(np.isinf(narrowed))
    if bad.size:
        position = int(bad[0])
        raise _continuous_range_error(
            feature_index,
            first_row + position,
            nonfinite=bool(np.isinf(column[position])),
            input_rows=input_rows,
        )
    return values


def _continuous_range_error(
    feature_index: int,
    position: int,
    *,
    nonfinite: bool = False,
    input_rows: NDArray[np.intp] | None = None,
) -> ValueError:
    row = position if input_rows is None else int(input_rows[position])
    description = (
        "a non-finite value"
        if nonfinite
        else "a value outside the single-precision range"
    )
    return ValueError(
        f"feature {feature_index} contains {description} in row {row}"
    )


def _validate_continuous(
    column: Array, feature_index: int, input_rows: NDArray[np.intp] | None
) -> None:
    if column.dtype.kind in "iuf":
        _continuous_array(column, feature_index, input_rows=input_rows)
        return
    for position, value in enumerate(column):
        if value is not NOT_APPLICABLE:
            _continuous_value(value, feature_index, position, input_rows)


def _encode_category(
    feature: FeatureSchema,
    raw_value: object,
    feature_index: int,
    unknown_categories: UnknownCategoryPolicy,
) -> float:
    if _is_missing(raw_value):
        return math.nan

    value = _normalize_scalar(raw_value)
    resolution = _resolve_category(
        feature, value, feature_index, unknown_categories
    )
    if resolution == _REJECT:
        raise ValueError(_unseen_category_message(value, feature_index))
    return math.nan if resolution == _MISSING else float(resolution)


def _continuous_value(
    value: object,
    feature_index: int,
    position: int,
    input_rows: NDArray[np.intp] | None = None,
) -> float:
    if _is_missing(value):
        return math.nan
    value = _normalize_scalar(value)
    if not is_real_number(value):
        raise TypeError(
            f"feature {feature_index} is continuous but contains {value!r}"
        )
    try:
        result = float(cast(Real, value))
    except OverflowError:
        raise _continuous_range_error(
            feature_index, position, input_rows=input_rows
        ) from None
    if not math.isfinite(result):
        # A wide NumPy scalar can round to infinity during float().
        nonfinite = not (isinstance(value, np.floating) and np.isfinite(value))
        raise _continuous_range_error(
            feature_index, position, nonfinite=nonfinite, input_rows=input_rows
        )
    with np.errstate(over="ignore", under="ignore"):
        beyond_single = bool(np.isinf(np.float32(result)))
    if beyond_single:
        raise _continuous_range_error(
            feature_index, position, input_rows=input_rows
        )
    return result


def _category_key(value: object, feature_index: int) -> CategoryKey:
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(
            f"categorical feature {feature_index} contains unhashable "
            f"value {value!r}"
        ) from exc
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return _category_group(value), _time_identity(value)
    if is_real_number(value):
        return float, _real_identity(value)
    return _category_group(value), value


def _real_identity(value: object) -> float | Fraction:
    """Return an object that is equal and hashes equally for equal reals.

    Python's ``int``, ``float``, and ``Fraction`` already compare and hash by
    exact value, and ``_normalize_scalar`` converts every other NumPy scalar to
    one of them. ``numpy.longdouble`` stays. It compares with a ``float``
    exactly, but it compares with an ``int`` after narrowing the ``int`` to a
    long double, which loses digits only beyond the mantissa, and it hashes as
    the ``float`` that it narrows to. A finite long double therefore becomes
    the ``float`` of the same value when one exists, and otherwise the
    ``Fraction`` of its exact ratio. Both hash as the equal ``int`` does. An
    infinity becomes ``float`` infinity.

    Args:
        value: Real number from ``_normalize_scalar``.

    Returns:
        The value itself, or its exact ``float`` or ``Fraction`` form for a
        ``numpy.longdouble``.
    """
    if not isinstance(value, np.floating):
        return cast(float, value)
    if not np.isfinite(value):
        return float(value)
    with np.errstate(over="ignore"):
        narrow = float(value)
    if math.isfinite(narrow) and np.longdouble(narrow) == value:
        return narrow
    return Fraction(*value.as_integer_ratio())


# NumPy's order of the units of dates and durations, from the coarsest to the
# finest.
_TIME_UNIT_ORDER = {
    unit: rank
    for rank, unit in enumerate(
        ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")
    )
}


def _time_identity(
    value: np.datetime64 | np.timedelta64,
) -> tuple[str, int, int]:
    """Return the unit, the step, and the count of a NumPy time scalar.

    The category of a scalar is its unit and step together with its count in
    them. NumPy compares and hashes equal values of different units differently
    across the releases that the package supports, so the estimator never asks
    it to. Equal values of two units are two categories.

    Args:
        value: Value to convert or inspect.

    Returns:
        NumPy unit name, step size, and underlying integer count.
    """
    unit, step = np.datetime_data(value.dtype)
    return unit, step, int(value.view("i8"))


def _time_order(value: Any) -> tuple[int, int, int]:
    unit, step, count = _time_identity(value)
    return _TIME_UNIT_ORDER[unit], step, count


def _category_group(value: object) -> type[object]:
    # Real numbers other than bool match by value, whatever their type, so that
    # 1 and 1.0 are one category as they are for scikit-learn. A float32 value
    # equals only the double with the same value.
    if is_real_number(value):
        return float
    return type(value)


def is_real_number(value: object) -> bool:
    """Return whether ``value`` is a real number that is not a duration.

    ``numpy.timedelta64`` is registered as an integer, but it is a duration, so
    it is categorical like ``datetime.timedelta``.

    Args:
        value: Value to convert or inspect.

    Returns:
        True for an accepted real scalar.
    """
    return isinstance(value, Real) and not isinstance(
        value, (bool, np.bool_, np.timedelta64)
    )


# The units in which NumPy converts a date or duration to ``int`` when it
# converts to ``object``, so that ``item()`` and ``astype(object)`` lose the
# type. The other units become ``datetime.date``, ``datetime.datetime``, and
# ``datetime.timedelta``. A duration in years or months has no
# ``datetime.timedelta``, so it becomes an ``int`` too.
_INTEGER_TIME_UNITS: dict[str, frozenset[str]] = {
    "M": frozenset({"ns", "ps", "fs", "as"}),
    "m": frozenset({"Y", "M", "ns", "ps", "fs", "as"}),
}


def is_integer_time_dtype(dtype: np.dtype[Any]) -> bool:
    """Return whether NumPy converts ``dtype`` to ``int`` objects.

    This holds for ``datetime64`` in nanoseconds and finer, and for
    ``timedelta64`` in nanoseconds and finer, years, and months. The estimator
    keeps such values as ``numpy.datetime64`` and ``numpy.timedelta64``
    scalars, so that the feature stays categorical.

    Args:
        dtype: NumPy dtype to inspect.

    Returns:
        True when object conversion would lose the time scalar type.
    """
    units = _INTEGER_TIME_UNITS.get(dtype.kind)
    return units is not None and np.datetime_data(dtype)[0] in units


def _normalize_scalar(value: object) -> object:
    if isinstance(value, (np.datetime64, np.timedelta64)) and (
        is_integer_time_dtype(value.dtype)
    ):
        # item() would return an int, which makes the value continuous.
        return value
    return value.item() if isinstance(value, np.generic) else value


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, bytes)):
        # np.isnan() would reject these by raising, at a much higher cost.
        return False
    if isinstance(value, Decimal):
        # np.isnan() rejects Decimal. is_nan() is true for quiet and signaling
        # NaNs, and unlike a comparison it does not raise for either.
        return value.is_nan()
    if type(value).__module__.startswith("pandas."):
        # Only pandas creates these values, so it is already imported.
        missing = sys.modules["pandas"].isna(value)
        return isinstance(missing, (bool, np.bool_)) and bool(missing)
    try:
        missing = np.isnan(cast(Any, value))
    except (TypeError, ValueError):
        return False
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _format_number(value: float | np.floating[Any]) -> str:
    return format(float(value), ".17g")


def _class_token(index: int) -> str:
    return f"class_{index}"


def declared_value_count(category_count: int) -> int:
    """Return how many values the native names buffer declares for a feature.

    The native parser rejects a discrete attribute with one value, so the
    buffer declares at least two. The values after the last category are
    placeholders that no case holds.

    Args:
        category_count: Number of categories of the feature.

    Returns:
        The number of declared values.
    """
    return max(2, category_count)


def category_token(index: int) -> str:
    """Return the native name of a category by its index.

    Args:
        index: Zero-based category index.

    Returns:
        Identifier used in the native names and data representations.
    """
    return f"value_{index}"
