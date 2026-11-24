# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A dense call copies only an array that the caller owns.

Converting a ``float32`` or Fortran-ordered matrix already makes a private
float64 temporary, which no other thread can modify. The call must read that
temporary directly. A second copy doubles the peak memory of the call. The
probe measures the growth of the peak resident set size around one call in a
fresh process, so that it depends on what the call allocates and not on timing.
It reads the peak from ``/proc/self/status``, because ``ru_maxrss`` of an
``exec``'d process starts at the parent's peak.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from typing import Any

import pytest

pytest.importorskip("numpy")

ROWS = 1_000_000
FEATURES = 8
# One float64 matrix, in bytes.
MATRIX = ROWS * FEATURES * 8

PROBE = textwrap.dedent(
    """
    import gc
    import json
    import sys

    import c50
    import numpy as np

    rows, features, layout, call, copy = (
        int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4],
        sys.argv[5] == "copy")
    names = "no, yes.\\n\\n" + "".join(
        f"f{i}: continuous.\\n" for i in range(features))
    small = np.arange(features * 6, dtype=np.float64).reshape(6, features)
    model = c50.train_dense(names, small, np.array([0, 0, 0, 1, 1, 1]))
    predictor = model.prepare_predictor()

    class Holder:
        # An object that keeps the array that it returns.
        def __init__(self, array):
            self.array = array

        def __array__(self, dtype=None, copy=None):
            return self.array

    if layout == "float32":
        values = np.zeros((rows, features), dtype=np.float32)
    elif layout == "fortran":
        values = np.zeros((rows, features), dtype=np.float64, order="F")
    elif layout == "float64":
        values = np.zeros((rows, features), dtype=np.float64)
    else:
        values = Holder(np.zeros((rows, features), dtype=np.float64))
    classes = np.zeros(rows, dtype=np.int64)

    def peak():
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        raise RuntimeError("no VmHWM")

    gc.collect()
    before = peak()
    if call == "train":
        c50.train_dense(names, values, classes, copy=copy)
    elif call == "model":
        model.predict_details_dense(values)
    elif call == "predictor":
        predictor.predict_details_dense(values)
    else:
        model.attribute_usage_dense(values)
    print(json.dumps({"growth": peak() - before}))
    """
)


def growth(layout: str, call: str, copy: bool) -> int:
    """Measure the growth in peak resident bytes around one dense call.

    Args:
        layout: Kind of input array the probe builds.
        call: Entry point the probe calls.
        copy: Whether to pass ``copy=True`` to a training call.

    Returns:
        The growth of the peak resident set size, in bytes.
    """
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            PROBE,
            str(ROWS),
            str(FEATURES),
            layout,
            call,
            "copy" if copy else "borrow",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    parsed: Any = json.loads(result.stdout)
    return int(parsed["growth"])


pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="reads VmHWM from /proc"
)


@pytest.mark.parametrize("layout", ["float32", "fortran"])
def test_train_dense_does_not_copy_a_converted_temporary(layout: str) -> None:
    extra = growth(layout, "train", True) - growth(layout, "train", False)
    assert extra < MATRIX // 2


@pytest.mark.parametrize("layout", ["float32", "fortran"])
@pytest.mark.parametrize("call", ["model", "predictor", "usage"])
def test_prediction_does_not_copy_a_converted_temporary(
    layout: str, call: str
) -> None:
    # Prediction always copies the caller's float64 array, so converting must
    # cost no more than the float64 input does.
    converted = growth(layout, call, True)
    own = growth("float64", call, True)
    assert converted < own + MATRIX // 2


def test_train_dense_still_copies_the_callers_array() -> None:
    extra = growth("float64", "train", True) - growth(
        "float64", "train", False
    )
    assert extra > MATRIX // 2


def test_train_dense_copies_an_array_that_the_caller_keeps() -> None:
    extra = growth("holder", "train", True) - growth("holder", "train", False)
    assert extra > MATRIX // 2


@pytest.mark.parametrize("call", ["model", "predictor", "usage"])
def test_prediction_copies_an_array_that_the_caller_keeps(call: str) -> None:
    # Prediction results add memory of their own, so compare with the call on a
    # float64 array, which it always copies.
    kept = growth("holder", call, True)
    own = growth("float64", call, True)
    assert kept > own - MATRIX // 4
