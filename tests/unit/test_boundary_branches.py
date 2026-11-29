"""Error and edge branches at module boundaries: each test pins one refusal or fallback by its message."""

import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from fakes import ENV, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.adapters.config_loader import _quant_name
from llm_quantization_quality_eval.adapters.platform import atomic_write
from llm_quantization_quality_eval.adapters.platform.resources import _existing
from llm_quantization_quality_eval.adapters.prompt_corpus import _chat_message
from llm_quantization_quality_eval.adapters.teacher.full_trace import _require_trace_shape
from llm_quantization_quality_eval.adapters.teacher.teacher_cache import _positions_of
from llm_quantization_quality_eval.app import gpu_memory
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.eval_stages import _teacher
from llm_quantization_quality_eval.app.exact_check import exact_of_scores
from llm_quantization_quality_eval.app.run_all import _is_finished
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.app.score_quant import WindowScores, corpus_score
from llm_quantization_quality_eval.core.platform.errors import ConfigError, ResourceShortfall
from llm_quantization_quality_eval.core.schema import KlMethod, RunConfig
from llm_quantization_quality_eval.core.scoring.judge_errors import CacheMismatch

# ---- config_loader: naming the quant an error points at ----------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"quants": "not a list"},
        {"quants": [{"name": "a"}]},
        {"quants": ["not a mapping"]},
        {"quants": [{"name": 3}]},
    ],
)
def test_quant_name_is_none_when_the_raw_config_cannot_name_it(raw: dict[str, object]) -> None:
    assert _quant_name(raw, 1 if raw.get("quants") == [{"name": "a"}] else 0) is None


def test_quant_name_reads_the_name_of_a_valid_entry() -> None:
    assert _quant_name({"quants": [{"name": "rtn-int4"}]}, 0) == "rtn-int4"


# ---- atomic_write: partial files and their writers' pids ---------------------------------------


def test_pid_alive_is_false_for_a_pid_that_does_not_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    def _gone(pid: int, sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", _gone)
    assert not atomic_write.pid_alive(4_000_000)


def test_pid_alive_is_true_for_another_users_process(monkeypatch: pytest.MonkeyPatch) -> None:
    def _denied(pid: int, sig: int) -> None:
        raise PermissionError

    monkeypatch.setattr(os, "kill", _denied)
    assert atomic_write.pid_alive(1)


def test_pid_alive_is_false_for_pid_zero_and_below() -> None:
    assert not atomic_write.pid_alive(0)
    assert not atomic_write.pid_alive(-5)


def test_a_partial_that_vanished_is_not_abandoned(tmp_path: Path) -> None:
    gone = tmp_path / "shard.1.abc.partial"
    assert not atomic_write._is_abandoned(gone, "1", time.time())


# ---- teacher_cache: a shard that parses but does not hold together -----------------------------


def test_a_shard_missing_a_tensor_is_a_cache_mismatch(tmp_path: Path) -> None:
    with pytest.raises(CacheMismatch, match="malformed shard"):
        _ = _positions_of(tmp_path / "s.safetensors", {"prompts": "1"}, {})


def test_a_shard_with_a_non_numeric_prompt_count_is_a_cache_mismatch(tmp_path: Path) -> None:
    with pytest.raises(CacheMismatch, match="malformed shard"):
        _ = _positions_of(tmp_path / "s.safetensors", {"prompts": "many"}, {})


def test_a_shard_whose_tail_length_differs_from_its_ids_is_a_cache_mismatch(tmp_path: Path) -> None:
    tensors = {
        "0.ids": torch.zeros(3, 2, dtype=torch.int64),
        "0.logprobs": torch.zeros(3, 2),
        "0.tail": torch.zeros(2),
    }
    with pytest.raises(CacheMismatch, match="prompt 0 has ids"):
        _ = _positions_of(tmp_path / "s.safetensors", {"prompts": "1"}, tensors)


# ---- full_trace, prompt_corpus, resources, eval_stages, exact_check ----------------------------


def test_a_trace_of_the_wrong_dtype_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CacheMismatch, match="expected float32"):
        _require_trace_shape(tmp_path / "t", torch.zeros(4, 8, dtype=torch.float16), 4)


def test_a_chat_turn_that_is_not_a_mapping_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="must be a mapping, got str"):
        _ = _chat_message("hello")


def test_free_disk_check_refuses_a_path_with_no_existing_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Path, "exists", lambda self: False)
    with pytest.raises(ResourceShortfall, match="no folder of"):
        _ = _existing(Path("/nowhere/at/all"))


def test_full_kl_without_traces_is_refused() -> None:
    config = cast(
        RunConfig, cast(object, SimpleNamespace(protocol=SimpleNamespace(kl_method=KlMethod.FULL)))
    )
    with pytest.raises(ValueError, match="none were written"):
        _ = _teacher(config, [], None)


def test_exact_check_is_absent_for_a_top_k_scoring() -> None:
    scores = WindowScores(
        kl=np.zeros(2),
        top1=np.ones(2),
        nll=np.zeros(2),
        token_kl=torch.zeros(4),
        vocab=8,
    )
    assert exact_of_scores(scores) is None


def _scores(vocab: int) -> WindowScores:
    return WindowScores(
        kl=np.zeros(40),
        top1=np.ones(40),
        nll=np.zeros(40),
        token_kl=torch.zeros(80),
        vocab=vocab,
    )


def test_corpus_score_refuses_a_quant_with_another_vocabulary() -> None:
    with pytest.raises(ValueError, match="vocabulary is 12 tokens, the reference's 8"):
        _ = corpus_score(_scores(12), _scores(8), floor_kl=1e-6, seed=0)


# ---- a finished run folder: when run-all may skip it -------------------------------------------


def test_a_run_folder_is_unfinished_without_layer_views_or_with_a_missing_output(
    tmp_path: Path,
) -> None:
    config = make_config(("q-small",))
    results = run_eval(config, RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV))
    _ = (tmp_path / "results.json").write_text(results.model_dump_json(), encoding="utf-8")
    assert not _is_finished(config, tmp_path, layer_views=True)  # no layers csv
    assert not _is_finished(config, tmp_path, layer_views=False)  # report files missing


# ---- gpu_memory: host masters and tensor moves, on the CPU -------------------------------------


def _unpinned(tensors: list[torch.Tensor], pin: bool = True) -> list[torch.Tensor]:
    return _real_pinned_copies(tensors, pin=False)


_real_pinned_copies = gpu_memory._pinned_copies


def test_a_host_master_swaps_the_layer_between_host_and_device_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu_memory, "_pinned_copies", _unpinned)
    layer = torch.nn.Linear(3, 2)
    original = layer.weight.detach().clone()
    master = gpu_memory._HostMaster(layer, torch.device("cpu"))
    master.to_device(layer, ())
    assert torch.equal(layer.weight.data, original)
    master.to_host(layer, (), None)
    assert torch.equal(layer.weight.data, original)


def test_moved_tensors_keep_their_values_and_home_when_the_block_raises() -> None:
    weight = torch.nn.Parameter(torch.arange(3.0))
    with (
        pytest.raises(RuntimeError, match="boom"),
        gpu_memory._moved([weight], torch.device("cpu")),
    ):
        raise RuntimeError("boom")
    assert weight.device.type == "cpu"
    assert torch.equal(weight.data, torch.arange(3.0))
