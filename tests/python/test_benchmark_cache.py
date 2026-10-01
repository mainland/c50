# Copyright 2026 Geoffrey Mainland.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The benchmark dataset cache treats an incomplete cache as a miss."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

import datasets

SPEC = datasets.SyntheticSpec(rows=60, features=3, categorical_features=1)


def stem_of(cache: Path) -> Path:
    return cache / "files" / SPEC.name / SPEC.name


def test_second_call_reuses_the_cache(tmp_path: Path) -> None:
    first = datasets.prepare(SPEC, tmp_path)
    data = first.data_path
    stamp = data.stat().st_mtime_ns
    assert datasets.prepare(SPEC, tmp_path) == first
    assert data.stat().st_mtime_ns == stamp


def test_missing_data_file_is_regenerated(tmp_path: Path) -> None:
    first = datasets.prepare(SPEC, tmp_path)
    first.data_path.unlink()
    assert datasets.prepare(SPEC, tmp_path) == first
    assert first.data_path.is_file()


def test_missing_names_file_is_regenerated(tmp_path: Path) -> None:
    first = datasets.prepare(SPEC, tmp_path)
    first.names_path.unlink()
    assert datasets.prepare(SPEC, tmp_path) == first
    assert first.names_path.is_file()


@pytest.mark.parametrize("text", ["", '{"name": "synth', "[]", "null"])
def test_manifest_that_does_not_parse_is_regenerated(
    tmp_path: Path, text: str
) -> None:
    first = datasets.prepare(SPEC, tmp_path)
    first.stem.with_suffix(".json").write_text(text)
    assert datasets.prepare(SPEC, tmp_path) == first
    json.loads(first.stem.with_suffix(".json").read_text())


@pytest.mark.parametrize(
    "field", ["name", "source", "names_sha256", "data_sha256"]
)
def test_manifest_with_a_missing_field_is_regenerated(
    tmp_path: Path, field: str
) -> None:
    first = datasets.prepare(SPEC, tmp_path)
    manifest = first.stem.with_suffix(".json")
    recorded = json.loads(manifest.read_text())
    del recorded[field]
    manifest.write_text(json.dumps(recorded))
    assert datasets.prepare(SPEC, tmp_path) == first
    assert field in json.loads(manifest.read_text())


@pytest.mark.parametrize("field", ["rows", "attributes", "classes"])
@pytest.mark.parametrize(
    "value", [None, "sixty", 1.5, True, -1, [3], 0, 10**6, "missing"]
)
def test_manifest_counts_do_not_decide_a_hit(
    tmp_path: Path, field: str, value: object
) -> None:
    first = datasets.prepare(SPEC, tmp_path)
    manifest = first.stem.with_suffix(".json")
    recorded = json.loads(manifest.read_text())
    if value == "missing":
        del recorded[field]
    else:
        recorded[field] = value
    manifest.write_text(json.dumps(recorded))
    stamp = first.data_path.stat().st_mtime_ns
    again = datasets.prepare(SPEC, tmp_path)
    # The files are intact, so this is a hit with the files' counts.
    assert again == first
    assert (again.rows, again.attributes, again.classes) == (
        SPEC.rows,
        SPEC.features,
        SPEC.classes,
    )
    assert first.data_path.stat().st_mtime_ns == stamp
    assert json.loads(manifest.read_text()).get(field) == recorded.get(field)


def test_source_comes_from_the_request_not_the_manifest(
    tmp_path: Path,
) -> None:
    first = datasets.prepare(SPEC, tmp_path)
    manifest = first.stem.with_suffix(".json")
    recorded = json.loads(manifest.read_text())
    keys = [
        key
        for key, value in first.source.items()
        if isinstance(value, int) and not isinstance(value, bool)
    ]
    assert keys
    for key in keys:
        # 60 == 60.0 in Python, so the manifest still matches the request.
        recorded["source"][key] = float(recorded["source"][key])
    manifest.write_text(json.dumps(recorded))
    again = datasets.prepare(SPEC, tmp_path)
    assert again.source == first.source
    for key in keys:
        assert type(again.source[key]) is int


def test_manifest_from_a_different_request_is_regenerated(
    tmp_path: Path,
) -> None:
    other = datasets.SyntheticSpec(rows=80, features=3, categorical_features=1)
    first = datasets.prepare(SPEC, tmp_path)
    stranger = datasets.prepare(other, tmp_path)
    assert stranger.rows == 80
    # Leave the manifest of another request, with its own checksums, where this
    # request looks for its own.
    manifest = first.stem.with_suffix(".json")
    foreign = json.loads(stranger.stem.with_suffix(".json").read_text())
    manifest.write_text(json.dumps(foreign))
    again = datasets.prepare(SPEC, tmp_path)
    assert again == first
    assert again.name == SPEC.name


def test_changed_data_file_is_regenerated(tmp_path: Path) -> None:
    first = datasets.prepare(SPEC, tmp_path)
    first.data_path.write_text("garbage\n")
    assert datasets.prepare(SPEC, tmp_path) == first


def test_preparation_leaves_no_temporary_files(tmp_path: Path) -> None:
    datasets.prepare(SPEC, tmp_path)
    names = sorted(p.name for p in stem_of(tmp_path).parent.iterdir())
    assert names == [f"{SPEC.name}{s}" for s in (".data", ".json", ".names")]


def test_failed_write_leaves_no_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(stem: Path) -> tuple[int, int, int]:
        stem.with_suffix(".names").write_text("partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(datasets, "_synthetic", lambda spec: fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        datasets.prepare(SPEC, tmp_path)
    assert list(stem_of(tmp_path).parent.iterdir()) == []


WRITER_SPECS = [
    SPEC,
    datasets.SyntheticSpec(rows=1, features=1, categorical_features=0),
    datasets.SyntheticSpec(
        rows=200, features=5, categorical_features=5, classes=2
    ),
    datasets.SyntheticSpec(
        rows=300, features=4, categorical_features=2, classes=12
    ),
    datasets.SyntheticSpec(
        rows=120, features=3, categorical_features=1, missing_fraction=0.0
    ),
    datasets.SyntheticSpec(
        rows=120, features=3, categorical_features=1, missing_fraction=0.9
    ),
]


@pytest.mark.parametrize("spec", WRITER_SPECS, ids=lambda s: s.name)
def test_counts_from_the_files_match_the_synthetic_writer(
    tmp_path: Path, spec: datasets.SyntheticSpec
) -> None:
    stem = tmp_path / spec.name
    written = datasets._synthetic(spec)(stem)
    assert datasets._counts(stem) == written
    first = datasets.prepare(spec, tmp_path)
    again = datasets.prepare(spec, tmp_path)
    assert (first.rows, first.attributes, first.classes) == written
    assert again == first


def test_counts_from_the_files_match_the_openml_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pd = pytest.importorskip("pandas")
    sklearn_datasets = pytest.importorskip("sklearn.datasets")
    frame = pd.DataFrame(
        {
            "age": [39.0, 50.0, float("nan"), 53.0, 28.0, 37.0, 49.0],
            "work": pd.Categorical(
                ["a", "b", None, "a", "c", "b", "a"],
                categories=["a", "b", "c", "d"],
            ),
            "flag": [True, False, True, True, False, False, True],
            "text": pd.Series(
                ["x", "y", "x", "z", "x", "y", "z"], dtype=object
            ),
            "gain": pd.array([1, 2, 3, 4, 5, 6, 7], dtype="int64"),
        }
    )
    target = pd.Series(
        pd.Categorical(["lo", "hi", "lo", "mid", "hi", "lo", "mid"])
    )

    def fetch(**_: object) -> object:
        return SimpleNamespace(
            data=frame, target=target, details={"version": "2"}
        )

    monkeypatch.setattr(sklearn_datasets, "fetch_openml", fetch)
    stem = tmp_path / "files" / "adult" / "adult"
    stem.parent.mkdir(parents=True)
    written = datasets._openml("adult", tmp_path)(stem)
    assert written == (7, 5, 3)
    assert datasets._counts(stem) == written
    first = datasets.prepare("adult", tmp_path)
    again = datasets.prepare("adult", tmp_path)
    assert (first.rows, first.attributes, first.classes) == written
    assert again == first
