"""Boundary fixes found in a code review: each test failed before its fix."""

import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch

from llm_quantization_quality_eval.adapters import hf_model
from llm_quantization_quality_eval.adapters.analysis.layer_diff import (
    _Err,
    measure_layer_diff,
    measure_linear_diff,
)
from llm_quantization_quality_eval.adapters.config_loader import load_config, load_suite
from llm_quantization_quality_eval.adapters.per_window_store import (
    WindowRow,
    read_per_window,
    write_per_window,
)
from llm_quantization_quality_eval.adapters.platform.atomic_write import pid_alive
from llm_quantization_quality_eval.adapters.prompt_corpus import render_row
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.app.catalog import describe_configs
from llm_quantization_quality_eval.core.platform.errors import ConfigError, SchemaMismatch
from llm_quantization_quality_eval.core.schema import ModelRef
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import bootstrap_mean_ci
from llm_quantization_quality_eval.core.scoring.judge_errors import CacheMismatch
from llm_quantization_quality_eval.core.scoring.judge_models import CacheKey, ShardId

_BAD_UTF8 = b"\xff\xfe\x00bad"


def test_load_config_names_the_file_for_non_utf8_bytes(tmp_path: Path) -> None:
    path = tmp_path / "run.toml"
    _ = path.write_bytes(_BAD_UTF8)
    with pytest.raises(ConfigError, match=r"run\.toml"):
        _ = load_config(path)


def test_load_suite_names_the_file_for_non_utf8_bytes(tmp_path: Path) -> None:
    path = tmp_path / "suite.toml"
    _ = path.write_bytes(_BAD_UTF8)
    with pytest.raises(ConfigError, match=r"suite\.toml"):
        _ = load_suite(path)


def test_load_results_refuses_non_utf8_as_a_schema_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    _ = path.write_bytes(_BAD_UTF8)
    with pytest.raises(SchemaMismatch, match=r"results\.json"):
        _ = load_results(path)


def test_describe_configs_refuses_non_utf8_toml_as_a_config_error(tmp_path: Path) -> None:
    _ = (tmp_path / "bad.toml").write_bytes(_BAD_UTF8)
    with pytest.raises(ConfigError, match=r"bad\.toml"):
        _ = describe_configs(tmp_path)


def test_a_pid_of_zero_or_below_is_never_alive() -> None:
    assert not pid_alive(0)
    assert not pid_alive(-1)


def test_bootstrap_refuses_non_finite_scores() -> None:
    sums = np.linspace(0.1, 1.0, 40)
    sums[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _ = bootstrap_mean_ci(sums)


def test_render_row_names_a_missing_prompt_column() -> None:
    with pytest.raises(ConfigError, match="'prompt'"):
        _ = render_row({"text": "x"}, "prompt", lambda turns: "")


def _row() -> WindowRow:
    ones = np.ones(2)
    return WindowRow("a", "c", ones, ones, ones)


def test_write_per_window_leaves_no_partial_behind_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(table: object, where: Path) -> None:
        _ = where.write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(
        "llm_quantization_quality_eval.adapters.per_window_store.pq.write_table", boom
    )
    with pytest.raises(OSError, match="disk full"):
        write_per_window(tmp_path / "per_window.parquet", [_row()])
    assert list(tmp_path.iterdir()) == []


def test_write_per_window_still_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "per_window.parquet"
    write_per_window(path, [_row()])
    assert read_per_window(path)[("a", "c")].kl.tolist() == [1.0, 1.0]
    assert [p.name for p in tmp_path.iterdir()] == ["per_window.parquet"]


def test_a_damaged_full_trace_is_a_cache_mismatch(tmp_path: Path) -> None:
    store = FullTraceStore(tmp_path)
    key, shard = CacheKey("k"), ShardId("wikitext2")
    store.save(key, shard, 0, [1, 2, 3, 4], torch.zeros(3, 5))
    trace = next(tmp_path.rglob("*.safetensors"))
    _ = trace.write_bytes(b"not a safetensors file")
    with pytest.raises(CacheMismatch, match="damaged"):
        _ = store.load(key, shard, 0, [1, 2, 3, 4])


def test_prefetch_logs_an_httpx_failure_instead_of_dying(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*_args: object, **_kwargs: object) -> str:
        raise httpx.ConnectError("no network")

    monkeypatch.setattr(hf_model, "snapshot_download", fail)
    seen: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", seen.append)
    ref = ModelRef(repo_id="org/m", revision="a" * 40)
    hf_model.HfModel(hf_model.Dtype.FP32, "cpu").prefetch([ref]).join()
    assert seen == []
    assert "prefetch of org/m" in caplog.text


def test_layer_diffs_refuse_no_probe_prompts() -> None:
    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="no probe prompts"):
        _ = measure_layer_diff(model, model, [])
    with pytest.raises(ValueError, match="no probe prompts"):
        _ = measure_linear_diff(model, model, [])


def test_a_zero_reference_has_no_relative_error() -> None:
    err = _Err()
    err.add(torch.zeros(2, 3), torch.ones(2, 3))
    with pytest.raises(ValueError, match="all zeros"):
        _ = err.rel_l2()
