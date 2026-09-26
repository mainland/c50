# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Boolean options of the low-level layer.

A Boolean option accepts True, False, and a NumPy boolean, and raises TypeError
for anything else, as the estimator does. Silent conversion of ``None``, ``0``,
or a one-element array would turn a typo into a different setting.
"""

from __future__ import annotations

from typing import Any

import c50
import numpy as np
import pytest

BOOLEAN_OPTIONS = [
    "subset_splits",
    "winnow",
    "global_pruning",
    "probabilistic_thresholds",
    "ignore_costs",
]

ACCEPTED: list[Any] = [True, False, np.True_, np.False_]
REJECTED: list[Any] = [
    None,
    0,
    1,
    2,
    0.0,
    1.0,
    "yes",
    np.array([True]),
    np.array([1]),
    np.int64(1),
]


@pytest.mark.parametrize("name", BOOLEAN_OPTIONS)
@pytest.mark.parametrize("value", ACCEPTED, ids=repr)
def test_boolean_option_accepts_booleans(name: str, value: Any) -> None:
    options = c50.Options()
    setattr(options, name, value)
    assert getattr(options, name) is bool(value)


@pytest.mark.parametrize("name", BOOLEAN_OPTIONS)
@pytest.mark.parametrize("value", REJECTED, ids=repr)
def test_boolean_option_rejects_other_objects(name: str, value: Any) -> None:
    options = c50.Options()
    before = getattr(options, name)
    with pytest.raises(TypeError):
        setattr(options, name, value)
    assert getattr(options, name) is before
