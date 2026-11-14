# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The documented exceptions and copies match what the binding does.

The stub docstrings, the runtime docstrings that the API reference prints, and
the concurrency guide describe the same calls. Each check below runs the call
or reads both texts, so that a text that drifts from the code fails.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from typing import Any

import c50
import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
STUB = ROOT / "python" / "c50" / "_c50.pyi"
GUIDE = ROOT / "docs" / "ownership-concurrency.md"
NAMES = "no, yes.\n\nvalue: continuous.\n"
DATA = "0, no\n1, no\n2, no\n3, yes\n4, yes\n5, yes\n"


def raised_names(doc: str | None) -> list[str]:
    """Return the exception names in the Raises section of a docstring.

    Args:
        doc: A docstring in the Google style.

    Returns:
        The names, in order.
    """
    lines = inspect.cleandoc(doc or "").splitlines()
    if "Raises:" not in lines:
        return []
    section = lines[lines.index("Raises:") + 1 :]
    names = []
    for line in section:
        match = re.match(r"    (\w+): ", line)
        if match:
            names.append(match.group(1))
    return names


def stub_docstring(qualified: str) -> str | None:
    """Return the docstring that the stub gives a function or method.

    Args:
        qualified: ``name`` or ``Class.name``.

    Returns:
        The docstring, or None when the stub gives none.
    """
    scope: ast.AST = ast.parse(STUB.read_text(encoding="utf-8"))
    *classes, name = qualified.split(".")
    for class_name in classes:
        scope = next(
            node
            for node in ast.walk(scope)
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
    function = next(
        node
        for node in ast.walk(scope)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    return ast.get_docstring(function)


def runtime_docstring(qualified: str) -> str | None:
    """Return the docstring that the extension gives a function or method.

    Args:
        qualified: ``name`` or ``Class.name``.

    Returns:
        The docstring.
    """
    target: object = c50
    for part in qualified.split("."):
        target = getattr(target, part)
    return getattr(target, "__doc__", None)


STUB_METHODS = [
    "Model.predict_details_dense",
    "Model.attribute_usage_dense",
    "Predictor.predict_details_dense",
]


@pytest.mark.parametrize("name", STUB_METHODS)
def test_stub_lists_the_exceptions_of_the_runtime_docstring(name: str) -> None:
    assert raised_names(stub_docstring(name)) == raised_names(
        runtime_docstring(name)
    )


TRAINERS = ["train", "train_dense", "Model.train", "Model.train_dense"]


@pytest.mark.parametrize("name", TRAINERS)
def test_training_docstrings_list_the_type_error(name: str) -> None:
    assert "TypeError" in raised_names(runtime_docstring(name))


def test_an_unsuitable_worker_count_raises_type_error() -> None:
    values = np.arange(6, dtype=np.float64).reshape(6, 1)
    classes = np.array([0, 0, 0, 1, 1, 1])
    workers: Any = True
    with pytest.raises(TypeError):
        c50.train(NAMES, DATA, split_workers=workers)
    with pytest.raises(TypeError):
        c50.train_dense(NAMES, values, classes, split_workers=workers)


def test_the_guide_says_that_a_bytearray_is_copied() -> None:
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    assert "A `bytearray` can change while the GIL is released" in text
    assert "copies its contents" in text


@pytest.mark.parametrize("make", [str, bytes, bytearray])
def test_text_arguments_train_the_same_model(make: type) -> None:
    def encode(text: str) -> Any:
        return text if make is str else make(text.encode())

    expected = c50.train(NAMES, DATA).serialized_data
    model = c50.train(encode(NAMES), encode(DATA))
    assert model.serialized_data.splitlines()[1:] == expected.splitlines()[1:]


@pytest.mark.parametrize("name", TRAINERS)
def test_training_docstrings_list_the_thread_failure(name: str) -> None:
    assert "RuntimeError" in raised_names(runtime_docstring(name))
