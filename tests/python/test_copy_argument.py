# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The ``copy`` argument of the dense training calls.

``copy=None`` would turn off the copy that guards against another thread
changing the array during training, so the argument accepts only True, False,
and a NumPy boolean.
"""

from __future__ import annotations

from typing import Any

import c50
import numpy as np
import pytest

NAMES = "no, yes.\n\nvalue: continuous.\n"
VALUES = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
CLASSES = np.array([0, 0, 0, 1, 1, 1])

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


def train_function(**arguments: Any) -> object:
    return c50.train_dense(NAMES, VALUES, CLASSES, **arguments)


def train_method(**arguments: Any) -> object:
    return c50.Model.train_dense(NAMES, VALUES, CLASSES, **arguments)


@pytest.mark.parametrize("train", [train_function, train_method])
@pytest.mark.parametrize("value", ACCEPTED, ids=repr)
def test_copy_accepts_booleans(train: Any, value: Any) -> None:
    assert isinstance(train(copy=value), c50.Model)


@pytest.mark.parametrize("train", [train_function, train_method])
@pytest.mark.parametrize("value", REJECTED, ids=repr)
def test_copy_rejects_other_objects(train: Any, value: Any) -> None:
    with pytest.raises(TypeError):
        train(copy=value)
