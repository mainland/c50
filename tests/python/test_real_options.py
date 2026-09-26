# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Real options of the low-level layer.

A real option rejects a Boolean, as the count options do, because ``True``
would silently become 1.0.
"""

from __future__ import annotations

from typing import Any

import c50
import numpy as np
import pytest

REAL_OPTIONS = ["minimum_cases", "confidence_factor", "sample_fraction"]


@pytest.mark.parametrize("name", REAL_OPTIONS)
@pytest.mark.parametrize("value", [True, False, np.True_, np.False_], ids=repr)
def test_real_option_rejects_booleans(name: str, value: Any) -> None:
    options = c50.Options()
    before = getattr(options, name)
    with pytest.raises(TypeError, match=name):
        setattr(options, name, value)
    assert getattr(options, name) == before


@pytest.mark.parametrize("name", REAL_OPTIONS)
def test_real_option_accepts_numbers(name: str) -> None:
    options = c50.Options()
    for value in (1, 0.5, np.float64(0.25), np.int64(3)):
        setattr(options, name, value)
        assert getattr(options, name) == float(value)
