# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The data reader and the model loader bound a dynamic dictionary alike."""

from __future__ import annotations

import c50
import pytest

KINDS = [c50.ModelKind.TREE, c50.ModelKind.RULES]
NAMES = "no, yes.\nx: discrete 2.\n"
DATA = "red, no\nblue, yes\n"
ELTS = 'elts="red","blue"'


@pytest.mark.parametrize("kind", KINDS)
def test_full_dictionary_trains_and_loads(kind: c50.ModelKind) -> None:
    model = c50.train(NAMES, DATA * 16, kind)
    assert ELTS in model.serialized_data
    cases = "red, ?\nblue, ?\ngreen, ?\n"
    loaded = c50.load(NAMES, model.serialized_data, kind)
    assert model.predict(cases) == ["no", "yes", "no"]
    assert loaded.predict(cases) == model.predict(cases)


@pytest.mark.parametrize("kind", KINDS)
def test_training_one_past_capacity_reports_the_limit(
    kind: c50.ModelKind,
) -> None:
    with pytest.raises(ValueError, match=r"too many values.*max 2"):
        c50.train(NAMES, DATA + "green, no\n", kind)


@pytest.mark.parametrize("kind", KINDS)
def test_loading_one_past_capacity_reports_the_limit(
    kind: c50.ModelKind,
) -> None:
    text = c50.train(NAMES, DATA * 16, kind).serialized_data
    with pytest.raises(ValueError, match="too many dynamic attribute values"):
        c50.load(NAMES, text.replace(ELTS, ELTS + ',"green"'), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_empty_dictionary_loads(kind: c50.ModelKind) -> None:
    text = c50.train(NAMES, "?, no\n?, yes\n?, no\n" * 4, kind).serialized_data
    lines = text.splitlines(keepends=True)
    entries = next(
        i for i, line in enumerate(lines) if line.startswith("entries")
    )
    lines.insert(entries, 'att="x" elts=""\n')
    model = c50.load(NAMES, "".join(lines), kind)
    assert model.predict("red, ?\n?, ?\n") == ["no", "no"]
