"""Unit tests for adapters.per_window_store: a lossless round trip and loud refusals."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llm_quantization_quality_eval.adapters.per_window_store import (
    WindowRow,
    read_per_window,
    write_per_window,
)
from llm_quantization_quality_eval.core.platform.errors import SchemaMismatch


def _row(arm: str, corpus: str, n: int, seed: int) -> WindowRow:
    rng = np.random.default_rng(seed)
    return WindowRow(arm, corpus, rng.random(n), rng.random(n), rng.random(n))


def test_round_trip_keeps_every_arm_corpus_block_and_value(tmp_path: Path) -> None:
    rows = [_row("q4", "wikitext2", 5, 1), _row("q4", "c4", 3, 2), _row("q8", "wikitext2", 5, 3)]
    path = tmp_path / "per_window.parquet"
    write_per_window(path, rows)
    got = read_per_window(path)
    assert set(got) == {("q4", "wikitext2"), ("q4", "c4"), ("q8", "wikitext2")}
    for row in rows:
        back = got[(row.arm, row.corpus)]
        np.testing.assert_array_equal(back.kl, row.kl)
        np.testing.assert_array_equal(back.top1, row.top1)
        np.testing.assert_array_equal(back.nll, row.nll)


def test_window_order_is_preserved(tmp_path: Path) -> None:
    row = WindowRow("a", "c", np.array([3.0, 1.0, 2.0]), np.zeros(3), np.zeros(3))
    write_per_window(tmp_path / "p.parquet", [row])
    assert read_per_window(tmp_path / "p.parquet")[("a", "c")].kl.tolist() == [3.0, 1.0, 2.0]


def test_nan_columns_survive_for_the_reference_repeat(tmp_path: Path) -> None:
    blank = np.full(2, np.nan)
    write_per_window(
        tmp_path / "p.parquet", [WindowRow("reference-aa", "c", np.ones(2), blank, blank)]
    )
    back = read_per_window(tmp_path / "p.parquet")[("reference-aa", "c")]
    assert np.isnan(back.top1).all()
    assert back.kl.tolist() == [1.0, 1.0]


def test_write_leaves_no_partial_file(tmp_path: Path) -> None:
    write_per_window(tmp_path / "p.parquet", [_row("a", "c", 2, 0)])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.parquet"]


def test_a_row_with_unequal_columns_is_refused() -> None:
    with pytest.raises(ValueError, match="differ in length"):
        _ = WindowRow("a", "c", np.zeros(3), np.zeros(2), np.zeros(3))


def test_writing_nothing_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no per-window rows"):
        write_per_window(tmp_path / "p.parquet", [])
    assert not (tmp_path / "p.parquet").exists()


def test_a_missing_file_is_a_schema_mismatch_naming_it(tmp_path: Path) -> None:
    with pytest.raises(SchemaMismatch, match=r"absent.parquet"):
        _ = read_per_window(tmp_path / "absent.parquet")


def test_a_file_with_other_columns_is_refused(tmp_path: Path) -> None:
    pq.write_table(pa.table({"x": [1]}), tmp_path / "p.parquet")
    with pytest.raises(SchemaMismatch, match="columns"):
        _ = read_per_window(tmp_path / "p.parquet")


def test_a_corrupt_file_is_refused(tmp_path: Path) -> None:
    _ = (tmp_path / "p.parquet").write_bytes(b"not parquet")
    with pytest.raises(SchemaMismatch):
        _ = read_per_window(tmp_path / "p.parquet")
