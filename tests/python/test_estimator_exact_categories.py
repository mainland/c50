# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests that real categories match by exact value, including long doubles.

``numpy.longdouble`` hashes as the ``float`` that it narrows to. It compares
with a ``float`` exactly, and with an ``int`` after narrowing the ``int``,
which loses digits only beyond the mantissa. Equal values of two types must
still form one category, and unequal neighbors must stay apart.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pytest
from c50._data import _canonical_order, _category_key
from c50.sklearn import C50Classifier
from model_text import without_date

LONG = np.longdouble
INFO = np.finfo(LONG)
WIDE = INFO.nmant >= 53
needs_wide = pytest.mark.skipif(
    not WIDE, reason="long double is no wider than float64"
)
needs_range = pytest.mark.skipif(
    INFO.maxexp < 2001, reason="long double range ends within float64's"
)
BIG = 2**53 + 1
LABELS = [0, 1, 0] * 8


def as_list(values: list[Any]) -> Any:
    return [[value] for value in values]


def as_object_array(values: list[Any]) -> Any:
    array = np.empty((len(values), 1), dtype=object)
    for row, value in enumerate(values):
        array[row, 0] = value
    return array


def as_frame(values: list[Any]) -> Any:
    return pd.DataFrame({"a": pd.Series(values, dtype=object)})


def as_categorical(values: list[Any]) -> Any:
    # pandas 2 reads categories that are all long doubles as a long double
    # index, which it cannot build, so name them as objects.
    codes, categories = pd.factorize(as_object_array(values)[:, 0], sort=True)
    index = pd.Index(categories, dtype=object)
    return pd.DataFrame({"a": pd.Categorical.from_codes(codes, index)})


FORMS: list[Callable[[list[Any]], Any]] = [
    as_list,
    as_object_array,
    as_frame,
    as_categorical,
]
FORM_IDS = ["list", "object-array", "frame", "categorical"]


def column(first: Any, second: Any, sentinel: Any = "x") -> list[Any]:
    return [first, second, sentinel] * 8


def fit(values: list[Any], form: Callable[..., Any], **options: Any) -> Any:
    return C50Classifier(**options).fit(form(values), LABELS)


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize("flip", [False, True], ids=["ab", "ba"])
@pytest.mark.parametrize(
    ("integer", "wide"),
    [
        pytest.param(BIG, LONG(BIG), marks=needs_wide, id="beyond-float64"),
        pytest.param(1, LONG(1), id="one"),
        pytest.param(2**60, LONG(2**60), marks=needs_wide, id="power-of-two"),
    ],
)
def test_equal_integer_and_long_double_form_one_category(
    form: Callable[..., Any], flip: bool, integer: int, wide: Any
) -> None:
    pair = (wide, integer) if flip else (integer, wide)
    mixed = fit(column(*pair), form)
    integers = fit(column(integer, integer), form)
    assert len(mixed.categories_[0]) == 2
    numeric = [c for c in mixed.categories_[0] if not isinstance(c, str)]
    assert numeric == [integer]
    if form is not as_categorical:
        # An int is the preferred form of a value that two types spell.
        assert type(numeric[0]) is int
    # The classifier is the one that the integers alone train.
    assert without_date(mixed.model_.serialized_data) == without_date(
        integers.model_.serialized_data
    )
    rows = form(column(*pair))
    assert mixed.predict(rows).tolist() == integers.predict(rows).tolist()


@needs_wide
@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize("flip", [False, True], ids=["ab", "ba"])
def test_unequal_neighbors_stay_distinct(
    form: Callable[..., Any], flip: bool
) -> None:
    pair = (LONG(BIG - 1), BIG)
    model = fit(column(*(pair[::-1] if flip else pair)), form)
    categories = model.categories_[0].tolist()
    assert len(categories) == 3
    assert categories[:2] == [LONG(BIG - 1), BIG]
    assert type(categories[0]) is LONG
    assert type(categories[1]) is int


needs_64_bit_mantissa = pytest.mark.skipif(
    INFO.nmant >= 64, reason="long double holds 2**64 + 1 exactly"
)


@needs_wide
@pytest.mark.parametrize("flip", [False, True], ids=["ab", "ba"])
def test_order_does_not_depend_on_narrowing(flip: bool) -> None:
    below, above = LONG(2**53), 2**53 + 1
    values = [above, below] if flip else [below, above]
    assert _canonical_order(values) == [below, above]
    assert _canonical_order([*values, 2**53 + 2]) == [
        below,
        above,
        2**53 + 2,
    ]


@needs_wide
@pytest.mark.parametrize("flip", [False, True], ids=["ab", "ba"])
@pytest.mark.parametrize(
    ("below", "above"),
    [
        pytest.param(
            LONG(2**64),
            2**64 + 1,
            marks=needs_64_bit_mantissa,
            id="integer-narrows-to-equal",
        ),
        pytest.param(Fraction(1, 3), LONG(0.5), id="no-order-with-fraction"),
    ],
)
def test_order_of_unorderable_or_equal_looking_reals_is_exact(
    below: Any, above: Any, flip: bool
) -> None:
    values = [above, below] if flip else [below, above]
    ordered = _canonical_order(values)
    assert [type(value) for value in ordered] == [type(below), type(above)]
    assert ordered == [below, above]


def test_representative_is_the_value_that_the_user_passed() -> None:
    model = fit(column(LONG(2), 2), as_list)
    assert type(model.categories_[0][0]) is int
    model = fit(column(LONG(2), LONG(2)), as_list)
    assert type(model.categories_[0][0]) is LONG


@needs_wide
@pytest.mark.parametrize("flip", [False, True], ids=["fit-int", "fit-wide"])
@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize("policy", ["error", "missing"])
def test_prediction_matches_across_types(
    flip: bool, form: Callable[..., Any], policy: str
) -> None:
    fitted_values = [BIG, BIG + 2, BIG + 4]
    labels = [0, 1, 0] * 8
    wide_values = [LONG(value) for value in fitted_values]
    training, query = (wide_values, fitted_values)
    if flip:
        training, query = query, training
    model = C50Classifier(
        categorical_features=[0], unknown_categories=policy
    ).fit(form(training * 8), labels)
    expected = model.predict(form(training))
    assert model.predict(form(query)).tolist() == expected.tolist()
    np.testing.assert_array_equal(
        model.predict_proba(form(query)), model.predict_proba(form(training))
    )


@needs_wide
def test_neighbor_of_a_fitted_value_is_unseen() -> None:
    model = C50Classifier(categorical_features=[0]).fit(
        as_list([BIG, BIG + 2] * 8), [0, 1] * 8
    )
    with pytest.raises(ValueError, match="unseen category"):
        model.predict(as_list([LONG(BIG - 1)]))


@pytest.mark.parametrize("sign", [1, -1])
def test_infinity_matches_by_value(sign: int) -> None:
    infinity = sign * float("inf")
    model = fit(column(infinity, LONG(infinity)), as_list)
    assert len(model.categories_[0]) == 2
    other = fit(column(infinity, -infinity), as_list)
    assert len(other.categories_[0]) == 3


@needs_wide
def test_exact_fraction_matches_only_its_value() -> None:
    third = LONG(1) / LONG(3)
    exact = Fraction(*third.as_integer_ratio())
    assert len(fit(column(third, exact), as_list).categories_[0]) == 2
    # The nearest double is a different number.
    assert len(fit(column(third, 1 / 3), as_list).categories_[0]) == 3
    assert len(fit(column(third, Fraction(1, 3)), as_list).categories_[0]) == 3


@needs_range
def test_value_beyond_float64_range_matches_its_integer() -> None:
    huge = np.ldexp(LONG(1), 2000)
    assert len(fit(column(huge, 2**2000), as_list).categories_[0]) == 2
    assert len(fit(column(huge, 2**2000 + 1), as_list).categories_[0]) == 3
    assert len(fit(column(huge, float("inf")), as_list).categories_[0]) == 3
    assert len(fit(column(huge, -huge), as_list).categories_[0]) == 3


def test_every_other_numpy_scalar_becomes_a_python_number() -> None:
    for value in [
        np.int8(3),
        np.uint64(2**63 + 1),
        np.float16(0.5),
        np.float32(0.5),
        np.float64(0.1),
    ]:
        key = _category_key(value.item(), 0)
        assert type(key[1]) in (int, float)
    # A Python int and a float compare and hash by exact value.
    assert float(2**53) != 2**53 + 1
    assert _category_key(2**53 + 1, 0) != _category_key(float(2**53), 0)
    assert _category_key(2**53, 0) == _category_key(float(2**53), 0)


def test_zero_signs_and_equal_forms_share_a_key() -> None:
    assert _category_key(LONG(0), 0) == _category_key(0, 0)
    assert _category_key(LONG(-0.0), 0) == _category_key(0.0, 0)
    assert hash(_category_key(LONG(1.5), 0)) == hash(
        _category_key(Fraction(3, 2), 0)
    )
