# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare the signatures of the stub with those of the compiled module.

pybind11 functions carry no `__text_signature__`, so `mypy.stubtest` skips them
and neither it nor mypy notices a stub whose parameter names, kinds, defaults,
or simple types differ from the binding. The first line of each runtime
docstring holds the signature that pybind11 renders, and this test parses it
and compares it with the stub's syntax tree.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import NamedTuple

import c50._c50 as native
import pytest

STUB = Path(native.__file__).with_name("_c50.pyi")

# Annotations that name NumPy types render differently at runtime, as
# `numpy.ndarray` or `Annotated[ArrayLike, ...]`, so they are compared by
# parameter name only.
OPAQUE_ANNOTATIONS = ("NDArray", "numpy", "np.")


class Parameter(NamedTuple):
    name: str
    keyword_only: bool
    annotation: str | None
    default: str | None


class Signature(NamedTuple):
    parameters: list[Parameter]
    returns: str | None


def literal_or_text(source: str) -> object:
    try:
        return ast.literal_eval(source)
    except (ValueError, SyntaxError):
        return source


def parameters_of(
    arguments: ast.arguments, drop_self: bool
) -> list[Parameter]:
    positional = arguments.posonlyargs + arguments.args
    padding = [None] * (len(positional) - len(arguments.defaults))
    result = []
    for argument, default in zip(
        positional, padding + list(arguments.defaults), strict=True
    ):
        result.append(
            Parameter(
                argument.arg, False, annotation_of(argument), text(default)
            )
        )
    for argument, default in zip(
        arguments.kwonlyargs, arguments.kw_defaults, strict=True
    ):
        result.append(
            Parameter(
                argument.arg, True, annotation_of(argument), text(default)
            )
        )
    if drop_self and result and result[0].name == "self":
        del result[0]
    return result


def annotation_of(argument: ast.arg) -> str | None:
    return (
        None
        if argument.annotation is None
        else ast.unparse(argument.annotation)
    )


def text(node: ast.expr | None) -> str | None:
    return None if node is None else ast.unparse(node)


def signature_of(function: ast.FunctionDef, drop_self: bool) -> Signature:
    returns = (
        None if function.returns is None else ast.unparse(function.returns)
    )
    return Signature(parameters_of(function.args, drop_self), returns)


def is_accessor(function: ast.FunctionDef) -> bool:
    for decorator in function.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id == "property":
            return True
        if isinstance(decorator, ast.Attribute) and decorator.attr == "setter":
            return True
    return False


def is_static(function: ast.FunctionDef) -> bool:
    return any(
        isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
        for decorator in function.decorator_list
    )


def stub_signatures() -> dict[str, Signature]:
    result: dict[str, Signature] = {}
    for node in ast.parse(STUB.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef):
            result[node.name] = signature_of(node, False)
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and not is_accessor(
                    member
                ):
                    result[f"{node.name}.{member.name}"] = signature_of(
                        member, not is_static(member)
                    )
    return result


def runtime_signature(qualified_name: str) -> Signature:
    target: object = native
    for part in qualified_name.split("."):
        target = getattr(target, part)
    doc = target.__doc__
    assert doc, f"{qualified_name} has no docstring"
    first_line = doc.lstrip().splitlines()[0]
    # Replace each `<...>` default, such as `<ModelKind.TREE: 0>` or
    # `<c50._c50.Options object at 0x...>`, with a string that keeps its text.
    quoted = re.sub(r"<[^<>]*>", lambda m: repr(m.group(0)), first_line)
    module = ast.parse(f"def {quoted}: pass")
    function = module.body[0]
    assert isinstance(function, ast.FunctionDef)
    return signature_of(function, True)


def normalize_runtime(source: str | None) -> str | None:
    if source is None:
        return None
    return source.replace("typing.", "").replace("c50._c50.", "")


def default_matches(stub: str | None, runtime: str | None) -> bool:
    if stub is None or runtime is None:
        return stub is runtime
    shown = literal_or_text(runtime)
    if stub == "...":
        # A default that is an object, which the stub does not spell out.
        return isinstance(shown, str) and " object at " in shown
    if isinstance(shown, str) and shown.startswith("<"):
        # An enumeration member, rendered as `<Type.MEMBER: value>`.
        member = re.fullmatch(r"<(\w+\.\w+): -?\d+>", shown)
        return member is not None and member.group(1) == stub
    return literal_or_text(stub) == shown


def annotation_matches(stub: str | None, runtime: str | None) -> bool:
    # A runtime `object` is a `py::object` that the stub may narrow.
    if stub is None or runtime == "object":
        return True
    if any(word in stub for word in OPAQUE_ANNOTATIONS):
        return True
    return stub == normalize_runtime(runtime)


def mismatches(name: str, stub: Signature, runtime: Signature) -> list[str]:
    found = []
    stub_names = [(p.name, p.keyword_only) for p in stub.parameters]
    runtime_names = [(p.name, p.keyword_only) for p in runtime.parameters]
    if stub_names != runtime_names:
        found.append(
            f"{name}: parameters {stub_names} != runtime {runtime_names}"
        )
        return found
    for declared, actual in zip(
        stub.parameters, runtime.parameters, strict=True
    ):
        if not default_matches(declared.default, actual.default):
            found.append(
                f"{name}({declared.name}): default {declared.default} "
                f"!= runtime {actual.default}"
            )
        if not annotation_matches(declared.annotation, actual.annotation):
            found.append(
                f"{name}({declared.name}): type {declared.annotation} "
                f"!= runtime {actual.annotation}"
            )
    if not annotation_matches(stub.returns, runtime.returns):
        found.append(
            f"{name}: returns {stub.returns} != runtime {runtime.returns}"
        )
    return found


def stub_functions() -> list[str]:
    return sorted(stub_signatures()) if STUB.exists() else []


@pytest.mark.skipif(
    not STUB.exists(), reason="the stub is not beside the module"
)
@pytest.mark.parametrize("name", stub_functions())
def test_stub_signature_matches_runtime(name: str) -> None:
    stub = stub_signatures()[name]
    runtime = runtime_signature(name)
    assert mismatches(name, stub, runtime) == []


@pytest.mark.skipif(
    not STUB.exists(), reason="the stub is not beside the module"
)
def test_stub_covers_the_module_functions() -> None:
    names = stub_signatures()
    assert {"train", "train_dense", "load"} <= names.keys()
    assert "Model.predict_details_dense" in names
    assert "Predictor.predict_details_dense" in names
