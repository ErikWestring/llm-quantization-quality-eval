"""FullTraceStore: float32 [T, V] traces round-trip, refuse other tokens, and can be dropped."""

from pathlib import Path

import pytest
import torch

from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.core.scoring.judge_errors import CacheMismatch, NoTeacherCache
from llm_quantization_quality_eval.core.scoring.judge_models import CacheKey, ShardId

_KEY, _SHARD = CacheKey("k"), ShardId("wikitext2")


def test_a_trace_round_trips_exactly(tmp_path: Path) -> None:
    store = FullTraceStore(tmp_path)
    logprobs = torch.randn(3, 5).log_softmax(-1)
    store.save(_KEY, _SHARD, 0, [1, 2, 3, 4], logprobs)
    assert torch.equal(store.load(_KEY, _SHARD, 0, [1, 2, 3, 4]), logprobs)


def test_a_trace_made_from_other_tokens_is_refused(tmp_path: Path) -> None:
    store = FullTraceStore(tmp_path)
    store.save(_KEY, _SHARD, 0, [1, 2, 3, 4], torch.zeros(3, 5))
    with pytest.raises(CacheMismatch):
        _ = store.load(_KEY, _SHARD, 0, [9, 9, 9, 9])


def test_a_trace_with_the_wrong_number_of_rows_is_refused_on_save(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="one row per predicted token"):
        FullTraceStore(tmp_path).save(_KEY, _SHARD, 0, [1, 2, 3, 4], torch.zeros(2, 5))


def test_a_missing_trace_is_named(tmp_path: Path) -> None:
    with pytest.raises(NoTeacherCache):
        _ = FullTraceStore(tmp_path).load(_KEY, _SHARD, 0, [1])


def test_only_float32_matrices_are_stored(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="float32"):
        FullTraceStore(tmp_path).save(_KEY, _SHARD, 0, [1], torch.zeros(2, 3, dtype=torch.float16))


def test_drop_frees_the_key(tmp_path: Path) -> None:
    store = FullTraceStore(tmp_path)
    store.save(_KEY, _SHARD, 0, [1, 2], torch.zeros(1, 4))
    store.drop(_KEY)
    assert not list(tmp_path.rglob("*.safetensors"))
