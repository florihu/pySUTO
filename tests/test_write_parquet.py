"""test_write_parquet.py
========================
``write_parquet`` of ``pysuto.registry.base``: the same file as ``to_parquet(path)`` on
every platform, and in the browser (platform ``emscripten``) a file made from bytes in
memory, because there ``to_parquet(path)`` leaves a file of 0 bytes.
"""
from __future__ import annotations

import io

import pandas as pd
import pytest

from pysuto.registry import base

FRAME = pd.DataFrame({"a": [1.0, 2.5], "b": ["x", "y"]})


def test_the_file_equals_the_one_that_to_parquet_writes(tmp_path):
    base.write_parquet(FRAME, tmp_path / "a.parquet", index=False)
    FRAME.to_parquet(tmp_path / "b.parquet", index=False)
    assert (tmp_path / "a.parquet").read_bytes() == (tmp_path / "b.parquet").read_bytes()


def test_the_browser_branch_writes_the_same_bytes_from_a_buffer(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "IN_BROWSER", True)
    seen = []
    original = pd.DataFrame.to_parquet

    def spy(self, target, *args, **kwargs):
        seen.append(type(target))
        return original(self, target, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", spy)
    base.write_parquet(FRAME, tmp_path / "a.parquet", index=False)
    assert seen == [io.BytesIO]
    monkeypatch.undo()
    FRAME.to_parquet(tmp_path / "b.parquet", index=False)
    assert (tmp_path / "a.parquet").read_bytes() == (tmp_path / "b.parquet").read_bytes()


def test_the_other_platforms_pass_the_path_on(tmp_path, monkeypatch):
    seen = []
    original = pd.DataFrame.to_parquet

    def spy(self, target, **kwargs):
        seen.append(target)
        return original(self, target, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", spy)
    base.write_parquet(FRAME, tmp_path / "a.parquet")
    assert seen == [tmp_path / "a.parquet"]


def test_a_missing_folder_raises(tmp_path):
    with pytest.raises(OSError):
        base.write_parquet(FRAME, tmp_path / "no" / "a.parquet")
