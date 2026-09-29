# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check that long native calls release the global interpreter lock.

The extension releases the lock around each native operation so that Python
threads make progress meanwhile. A thread that only yields the interpreter can
run once per lock grant. While a call holds the lock, the yielding thread runs
at most once per call boundary, and while the call releases the lock, it runs
thousands of times. The test counts those runs.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import c50
import numpy as np
import pytest

CALLS = 3
# A call that holds the lock allows about one run at each call boundary. A call
# that releases it allows far more than this, even for a call of a few
# milliseconds.
MINIMUM_RUNS = 100
TIMEOUT_SECONDS = 60.0

ROWS = 20_000
COLUMNS = 4
REPEATS = 10


OPERATION_NAMES = (
    "train_dense",
    "train",
    "predict_details_dense",
    "attribute_usage_dense",
    "predict_details",
    "predictor_predict_details_dense",
    "predictor_predict_details",
)


def noisy_data() -> tuple[str, np.ndarray, np.ndarray]:
    names = "no, yes.\n" + "".join(
        f"x{i}: continuous.\n" for i in range(COLUMNS)
    )
    rng = np.random.default_rng(0)
    values = rng.random((ROWS, COLUMNS))
    flips = rng.random(ROWS) < 0.2
    classes = ((values[:, 0] + values[:, 1] > 1) ^ flips).astype(np.uintp)
    return names, values, classes


def text_rows(values: np.ndarray, classes: np.ndarray) -> str:
    return "".join(
        ",".join(f"{v:.6f}" for v in row) + f",{('no', 'yes')[c]}\n"
        for row, c in zip(values, classes, strict=True)
    )


def options() -> c50.Options:
    result = c50.Options()
    result.minimum_cases = 1
    result.confidence_factor = 1.0
    result.global_pruning = False
    return result


@pytest.fixture(scope="module")
def operations() -> dict[str, Callable[[], object]]:
    names, values, classes = noisy_data()
    text = text_rows(values, classes)
    model = c50.train_dense(names, values, classes, options=options())
    predictor = model.prepare_predictor()
    many = np.tile(values, (REPEATS, 1))
    many_text = text * REPEATS
    return {
        "train_dense": lambda: c50.train_dense(
            names, values, classes, options=options()
        ),
        "train": lambda: c50.train(names, text, options=options()),
        "predict_details_dense": lambda: model.predict_details_dense(many),
        "attribute_usage_dense": lambda: model.attribute_usage_dense(many),
        "predict_details": lambda: model.predict_details(many_text),
        "predictor_predict_details_dense": (
            lambda: predictor.predict_details_dense(many)
        ),
        "predictor_predict_details": lambda: predictor.predict_details(
            many_text
        ),
    }


@pytest.mark.parametrize("name", OPERATION_NAMES)
def test_native_call_lets_other_threads_run(
    operations: dict[str, Callable[[], object]], name: str
) -> None:
    operation = operations[name]
    failures: list[BaseException] = []

    def work() -> None:
        try:
            for _ in range(CALLS):
                operation()
        except BaseException as error:  # reported on the main thread
            failures.append(error)

    # A daemon thread cannot keep the process alive if the call never ends.
    worker = threading.Thread(target=work, daemon=True)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    runs = 0
    worker.start()
    while worker.is_alive() and time.monotonic() < deadline:
        time.sleep(0)
        runs += 1
    worker.join(timeout=1.0)

    assert not worker.is_alive(), f"{name} did not finish"
    assert not failures, failures
    assert runs >= MINIMUM_RUNS, (
        f"{name} let another thread run only {runs} times in {CALLS} calls"
    )
