"""Static type assertions for the installed public Python interfaces."""

from __future__ import annotations

from typing import assert_type

import c50
import numpy as np

options = c50.Options()
assert_type(options.trials, int)
assert_type(options.confidence_factor, float)
# The counts accept any object with __index__, which includes NumPy integers.
options.trials = np.int64(2)
options.random_seed = np.int64(7)
assert_type(options.random_seed, int)

model = c50.train(
    "no, yes.\n\nvalue: continuous.\n",
    "0, no\n1, yes\n",
    options=options,
)
assert_type(model, c50.Model)
assert_type(
    c50.train(
        "no, yes.\n\nvalue: continuous.\n",
        "0, no\n1, yes\n",
        split_workers=np.int64(1),
    ),
    c50.Model,
)
assert_type(model.predict("0, ?\n"), list[str])
assert_type(model.predict_scores("0, ?\n"), list[list[float]])

# The enumerations are enum.IntEnum types: members iterate, subscript, and
# compare equal to their integers.
assert_type(c50.ModelKind["TREE"], c50.ModelKind)
assert_type(c50.ModelKind(1), c50.ModelKind)


def _check_member(kind: c50.ModelKind, number: int) -> None:
    assert_type(kind.name, str)
    assert_type(kind.value, int)
    assert_type(int(kind), int)
    assert_type(kind == number, bool)
    assert_type(kind + 1, int)
