"""Unit tests for app.wiring: output dirs, dtype agreement, device choice, and port construction."""

import os
from pathlib import Path

import pytest
from fakes import ENV, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.adapters.corpus import HfCorpus
from llm_quantization_quality_eval.adapters.hf_model import HfModel
from llm_quantization_quality_eval.adapters.platform.gpu_check import GpuReport
from llm_quantization_quality_eval.app import wiring
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.app.wiring import (
    build_context,
    build_suite_context,
    check_repo_access,
    describe_gpu,
    pick_device,
    prepare_dirs,
    render_report,
    run_and_write,
)
from llm_quantization_quality_eval.core.platform.errors import ConfigError, GatedModel, GpuUnusable
from llm_quantization_quality_eval.core.schema import Dtype


def _ctx(tmp_path: Path) -> RunContext:
    return RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV)


@pytest.mark.integration
def test_render_report_writes_report_md_and_results_json(tmp_path: Path) -> None:
    results = run_eval(make_config(("q-small",)), _ctx(tmp_path))
    report = render_report(results, tmp_path / "out")
    assert report == tmp_path / "out" / "report.md"
    assert report.read_text(encoding="utf-8").strip() != ""
    assert (tmp_path / "out" / "results.json").is_file()


def test_run_and_write_puts_the_report_under_the_config_name(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    report = run_and_write(config, _ctx(tmp_path), tmp_path / "out")
    assert report == tmp_path / "out" / config.name / "report.md"
    assert report.is_file()


def test_a_failed_run_leaves_failed_md_and_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args: object) -> Path:
        raise RuntimeError("the model produced NaN")

    monkeypatch.setattr(wiring, "run_report", boom)
    config = make_config(("q-small",))
    with pytest.raises(RuntimeError, match="NaN"):
        _ = run_and_write(config, _ctx(tmp_path), tmp_path / "out")
    failed = (tmp_path / "out" / config.name / "FAILED.md").read_text(encoding="utf-8")
    assert "FAILED" in failed
    assert "RuntimeError: the model produced NaN" in failed
    assert "Traceback" in failed


@pytest.mark.integration
def test_a_good_run_clears_an_old_failed_md(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    run_dir = tmp_path / "out" / config.name
    run_dir.mkdir(parents=True)
    _ = (run_dir / "FAILED.md").write_text("old", encoding="utf-8")
    _ = run_and_write(config, _ctx(tmp_path), tmp_path / "out")
    assert not (run_dir / "FAILED.md").exists()


def test_prepare_dirs_creates_cache_and_output(tmp_path: Path) -> None:
    prepare_dirs(tmp_path / "out", tmp_path / "cache")
    assert (tmp_path / "out").is_dir()
    assert (tmp_path / "cache").is_dir()


def test_prepare_dirs_without_output_only_touches_the_cache(tmp_path: Path) -> None:
    prepare_dirs(None, tmp_path / "cache")
    assert (tmp_path / "cache").is_dir()
    assert not (tmp_path / "out").exists()


def test_prepare_dirs_refuses_an_unwritable_cache(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    _ = blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError, match="cache directory"):
        prepare_dirs(None, blocker / "cache")


def test_prepare_dirs_refuses_an_unwritable_output(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    _ = blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError, match="output directory"):
        prepare_dirs(blocker / "out", tmp_path / "cache")


_ADA = GpuReport(name="RTX 4090", capability=(8, 9), driver="595.58.03", cuda="13.0")
_TURING = GpuReport(name="T4", capability=(7, 5), driver="580.65.06", cuda="13.0")


@pytest.mark.parametrize(("gpu", "device"), [(_ADA, "cuda"), (None, "cpu")])
def test_pick_device_follows_the_gpu_check(
    monkeypatch: pytest.MonkeyPatch, gpu: GpuReport | None, device: str
) -> None:
    monkeypatch.setattr(wiring, "check_gpu", lambda: gpu)
    assert pick_device() == device


def test_pick_device_warns_when_bf16_is_emulated(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(wiring, "check_gpu", lambda: _TURING)
    assert pick_device() == "cuda"
    assert "bf16 emulated" in caplog.text


def test_pick_device_lets_an_unusable_gpu_stop_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def _old_driver() -> GpuReport:
        raise GpuUnusable("NVIDIA driver 575.51 found")

    monkeypatch.setattr(wiring, "check_gpu", _old_driver)
    with pytest.raises(GpuUnusable, match="575"):
        _ = pick_device()


@pytest.mark.parametrize(
    ("gpu", "line"), [(_ADA, "gpu: RTX 4090, compute capability 8.9"), (None, "gpu: none")]
)
def test_describe_gpu_names_the_card_or_the_cpu(
    monkeypatch: pytest.MonkeyPatch, gpu: GpuReport | None, line: str
) -> None:
    monkeypatch.setattr(wiring, "check_gpu", lambda: gpu)
    assert describe_gpu().startswith(line)


def test_pick_device_asks_for_expandable_cuda_segments_unless_the_user_chose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    _ = pick_device()
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    _ = pick_device()
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"


def test_build_context_uses_the_protocol_dtype_and_the_given_cache(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    ctx = build_context(config, tmp_path / "cache", layer_views=True)
    assert isinstance(ctx.models, HfModel)
    assert isinstance(ctx.corpora, HfCorpus)
    assert ctx.cache_root == tmp_path / "cache"
    assert ctx.layer_views is True


def test_build_context_layer_views_default_off(tmp_path: Path) -> None:
    assert build_context(make_config(("q-small",)), tmp_path).layer_views is False


def test_suite_context_refuses_mixed_dtypes(tmp_path: Path) -> None:
    fp32 = make_config(("q-small",))
    bf16 = fp32.model_copy(
        update={"protocol": fp32.protocol.model_copy(update={"dtype": Dtype.BF16})}
    )
    with pytest.raises(ConfigError, match="disagree on dtype"):
        _ = build_suite_context([fp32, bf16], tmp_path)


def test_suite_context_accepts_configs_of_one_dtype(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    ctx = build_suite_context([config, config], tmp_path / "cache")
    assert ctx.cache_root == tmp_path / "cache"


def test_check_repo_access_passes_a_gated_refusal_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gated(repo_id: str) -> None:
        raise GatedModel(f"{repo_id} is gated")

    monkeypatch.setattr(wiring, "check_gated", gated)
    with pytest.raises(GatedModel, match="org/locked"):
        check_repo_access("org/locked")


def test_check_repo_access_passes_an_open_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(wiring, "check_gated", seen.append)
    check_repo_access("org/open")
    assert seen == ["org/open"]


def test_run_and_write_prefetches_every_snapshot_for_a_hub_backed_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    class _Done:
        def join(self, timeout: float | None = None) -> None:
            return None

    def _prefetch(self: HfModel, refs: list[str]) -> _Done:
        seen.append(list(refs))
        return _Done()

    def _stop(config: object, context: object, run_dir: object) -> None:
        raise ConfigError("stop after prefetch")

    monkeypatch.setattr(HfModel, "prefetch", _prefetch)
    monkeypatch.setattr(wiring, "run_report", _stop)
    config = make_config(("q-small",))
    context = RunContext(HfModel(Dtype.FP32, "cpu"), FakeCorpus(), tmp_path / "cache", ENV)
    with pytest.raises(ConfigError, match="stop after prefetch"):
        _ = run_and_write(config, context, tmp_path / "out")
    assert seen == [[config.reference, *(q.model for q in config.quants)]]
