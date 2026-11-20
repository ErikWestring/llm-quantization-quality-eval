"""Unit tests for adapters.platform.atomic_write: whole files, torn tails, and failure cleanup."""

from pathlib import Path

import pytest

from llm_quantization_quality_eval.adapters.platform import atomic_write
from llm_quantization_quality_eval.adapters.platform.atomic_write import (
    drop_torn_tail,
    read_whole_lines,
    write_bytes_atomic,
)


def test_write_creates_the_file_with_the_bytes_and_leaves_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    write_bytes_atomic(target, b"abc")
    assert target.read_bytes() == b"abc"
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_write_replaces_an_existing_file_whole(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    _ = target.write_bytes(b"old old old")
    write_bytes_atomic(target, b"new")
    assert target.read_bytes() == b"new"


def test_failed_rename_keeps_the_old_file_and_removes_the_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "out.json"
    _ = target.write_bytes(b"old")

    def boom(_src: Path, _dst: Path) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(atomic_write.os, "replace", boom)
    with pytest.raises(OSError, match="disk gone"):
        write_bytes_atomic(target, b"new")
    assert target.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_read_whole_lines_skips_a_torn_last_line(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    _ = path.write_text("a\nb\nhalf-writ")
    assert read_whole_lines(path) == ["a", "b"]


def test_read_whole_lines_of_a_complete_file(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    _ = path.write_text("a\nb\n")
    assert read_whole_lines(path) == ["a", "b"]


def test_read_whole_lines_of_only_a_torn_line_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    _ = path.write_text("no newline yet")
    assert read_whole_lines(path) == []


def test_read_whole_lines_of_a_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _ = read_whole_lines(tmp_path / "absent.jsonl")


def test_drop_torn_tail_cuts_the_partial_line(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    _ = path.write_bytes(b"a\nb\nhalf")
    drop_torn_tail(path)
    assert path.read_bytes() == b"a\nb\n"


def test_drop_torn_tail_empties_a_file_that_is_one_torn_line(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    _ = path.write_bytes(b"half")
    drop_torn_tail(path)
    assert path.read_bytes() == b""


def test_drop_torn_tail_leaves_a_complete_file_untouched(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    _ = path.write_bytes(b"a\nb\n")
    drop_torn_tail(path)
    assert path.read_bytes() == b"a\nb\n"


def test_drop_torn_tail_ignores_a_missing_or_empty_file(tmp_path: Path) -> None:
    drop_torn_tail(tmp_path / "absent.jsonl")
    empty = tmp_path / "empty.jsonl"
    _ = empty.write_bytes(b"")
    drop_torn_tail(empty)
    assert empty.read_bytes() == b""
    assert not (tmp_path / "absent.jsonl").exists()
