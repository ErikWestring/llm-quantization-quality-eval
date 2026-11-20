"""Host-storage pre-flight of the teacher cache."""

from pathlib import Path
from typing import NamedTuple

import pytest

from llm_quantization_quality_eval.adapters.teacher.teacher_runner import (
    cache_bytes,
    require_host_storage,
)
from llm_quantization_quality_eval.core.scoring.judge_errors import HostStorageInsufficient


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


def test_cache_bytes_counts_ids_logprobs_and_tail() -> None:
    assert cache_bytes(positions=5, top_k=2) == 5 * (2 * 12 + 4)


def test_preflight_refuses_when_storage_is_too_small(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    def _disk_usage(path: Path) -> _Usage:
        return _Usage(10, 10, 1)

    monkeypatch.setattr("shutil.disk_usage", _disk_usage)
    with pytest.raises(HostStorageInsufficient, match="needs"):
        require_host_storage(tmp_path, 5)


def test_preflight_refuses_unreadable_storage(tmp_path: Path) -> None:
    with pytest.raises(HostStorageInsufficient, match="unreadable"):
        require_host_storage(tmp_path / "missing", 1)
