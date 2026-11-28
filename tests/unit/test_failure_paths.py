"""Unit tests for the refusals: bad configs, bad results, broken ports, and failing self-checks."""

import json
import logging
from pathlib import Path
from typing import override

import pytest
import torch
from fakes import ENV, SHA, VOCAB, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.adapters import env
from llm_quantization_quality_eval.adapters.config_loader import load_config, load_suite
from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import decoder_layer_list
from llm_quantization_quality_eval.adapters.report import LAYER_OUTPUTS, LAYERS_CSV
from llm_quantization_quality_eval.app import demo, layer_views
from llm_quantization_quality_eval.app import run_all as run_all_module
from llm_quantization_quality_eval.app import smoke as smoke_module
from llm_quantization_quality_eval.app import wiring as wiring_module
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.demo import DEMO_INT4_REPO, run_demo, run_selfcheck
from llm_quantization_quality_eval.app.logging_setup import configure_logging
from llm_quantization_quality_eval.app.run_all import run_all
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.app.smoke import smoke, smoke_comparison
from llm_quantization_quality_eval.core.platform.errors import ConfigError, SmokeFailed, SuiteFailed
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.results import Interval, Results
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    ModelRef,
    QuantSpec,
    RunConfig,
)


def _OPEN(_repo: str) -> None:
    return None


def _ctx(tmp_path: Path, models: FakeModels | None = None) -> RunContext:
    return RunContext(models or FakeModels(), FakeCorpus(), tmp_path / "cache", ENV)


class _BrokenModels(FakeModels):
    """Reference log-probs that are NaN, or that do not normalise, or whose A/A repeat differs."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        self._mode: str = mode

    @override
    def forward_logprobs(
        self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        good = super().forward_logprobs(model, window, batch_size)
        if self._mode == "nan":
            return good * float("nan")
        if self._mode == "unnormalised":
            return good + 0.5
        if self._mode == "batch-noise" and batch_size > 1:
            return torch.log_softmax(good + torch.randn(good.shape) * 0.3, dim=-1)
        return good


# --- config loading -----------------------------------------------------------------------------


def test_load_config_names_the_file_for_a_missing_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"absent.toml"):
        _ = load_config(tmp_path / "absent.toml")


def test_load_config_refuses_broken_toml(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    _ = bad.write_text("name = [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"bad.toml"):
        _ = load_config(bad)


def test_load_suite_refuses_a_missing_or_malformed_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"absent.toml"):
        _ = load_suite(tmp_path / "absent.toml")
    broken = tmp_path / "broken.toml"
    _ = broken.write_text("configs = [", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"broken.toml"):
        _ = load_suite(broken)


@pytest.mark.parametrize("body", ["", "configs = []", "configs = [1, 2]", 'configs = "a.toml"'])
def test_load_suite_refuses_a_config_list_that_is_not_names(tmp_path: Path, body: str) -> None:
    suite = tmp_path / "suite.toml"
    _ = suite.write_text(body, encoding="utf-8")
    with pytest.raises(ConfigError, match="non-empty list of file names"):
        _ = load_suite(suite)


# --- run config validation ----------------------------------------------------------------------


def _config_with(**changes: object) -> RunConfig:
    return RunConfig.model_validate({**dict(make_config(("q-small",))), **changes})


def test_a_run_needs_a_quant() -> None:
    with pytest.raises(ValueError, match="at least one quant"):
        _ = _config_with(quants=())


def test_quant_names_must_be_unique() -> None:
    quant = QuantSpec(name="q", model=ModelRef(repo_id="org/q", revision=SHA))
    with pytest.raises(ValueError, match="must be unique"):
        _ = _config_with(quants=(quant, quant))


def test_a_run_needs_a_corpus() -> None:
    with pytest.raises(ValueError, match="at least one corpus"):
        _ = _config_with(corpora=())


def test_too_few_windows_for_the_bootstrap_is_refused() -> None:
    protocol = make_config(("q-small",)).protocol
    short = type(protocol).model_validate({**dict(protocol), "tokens": protocol.ctx * 2})
    with pytest.raises(ValueError, match="windows per corpus"):
        _ = _config_with(protocol=short)


# --- results validation -------------------------------------------------------------------------


def _results(tmp_path: Path) -> Results:
    return run_eval(make_config(("q-small",)), _ctx(tmp_path))


def _with(results: Results, **changes: object) -> Results:
    return Results.model_validate({**dict(results), **changes})


@pytest.mark.integration
def test_results_refuse_another_schema_version(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="schema_version 0"):
        _ = _with(_results(tmp_path), schema_version=0)


@pytest.mark.integration
def test_results_refuse_quants_that_do_not_follow_the_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="do not follow the config"):
        _ = _with(_results(tmp_path), quants=())


@pytest.mark.integration
def test_results_refuse_floors_missing_a_corpus(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="floors cover"):
        _ = _with(_results(tmp_path), floors={})


@pytest.mark.integration
def test_results_refuse_scores_missing_a_corpus(tmp_path: Path) -> None:
    results = _results(tmp_path)
    emptied = results.quants[0].model_copy(update={"scores": {}})
    with pytest.raises(ValueError, match="scores cover"):
        _ = _with(results, quants=(emptied,))


# --- logging and environment --------------------------------------------------------------------


def test_unknown_log_level_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown log level 'LOUD'"):
        configure_logging("LOUD")


def test_log_file_gets_the_records_and_its_directory_is_created(tmp_path: Path) -> None:
    log = tmp_path / "deep" / "run.log"
    configure_logging("debug", log)
    logging.getLogger("llm_quantization_quality_eval.test").info("hello log")
    for handler in logging.getLogger().handlers:
        handler.flush()
    assert "hello log" in log.read_text(encoding="utf-8")


def test_a_tool_that_is_not_installed_gives_none() -> None:
    assert env._run(["definitely-not-a-tool-xyz"]) is None


def test_a_tool_that_exits_non_zero_gives_none(tmp_path: Path) -> None:
    assert env._run(["git", "rev-parse", "HEAD"], cwd=tmp_path) is None


def test_gpu_probe_is_empty_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env.torch.cuda, "is_available", lambda: False)
    assert env._gpu() == (None, None)


def test_gpu_probe_reads_the_first_driver_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(env.torch.cuda, "get_device_name", lambda _i: "Fake GPU")
    monkeypatch.setattr(env, "_run", lambda _argv, cwd=None: "570.1\n570.1")
    assert env._gpu() == ("Fake GPU", "570.1")


def test_a_directory_that_is_not_a_checkout_has_no_git_state(tmp_path: Path) -> None:
    assert env._git_state(tmp_path) == (None, None)


# --- model structure ----------------------------------------------------------------------------


def test_decoder_layers_are_found_once() -> None:
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    assert len(decoder_layer_list(model)) == 1


def test_a_model_without_layers_is_refused() -> None:
    with pytest.raises(ValueError, match="found 0"):
        _ = decoder_layer_list(torch.nn.Linear(2, 2))


def test_a_model_with_two_layer_lists_is_refused() -> None:
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity()])
    model.encoder = torch.nn.Module()
    model.encoder.layers = torch.nn.ModuleList([torch.nn.Identity()])
    with pytest.raises(ValueError, match="found 2"):
        _ = decoder_layer_list(model)


def test_the_language_model_layers_win_over_vision_layers() -> None:
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    model.vision_tower = torch.nn.Module()
    model.vision_tower.layers = torch.nn.ModuleList([torch.nn.Identity()])
    assert len(decoder_layer_list(model)) == 2


# --- smoke --------------------------------------------------------------------------------------


def test_smoke_refuses_non_finite_reference_logprobs() -> None:
    with pytest.raises(ConfigError, match="non-finite"):
        _ = smoke(make_config(("q-small",)), _BrokenModels("nan"), FakeCorpus(), _OPEN)


def test_smoke_refuses_logprobs_that_do_not_normalise() -> None:
    with pytest.raises(ConfigError, match="do not normalise"):
        _ = smoke(make_config(("q-small",)), _BrokenModels("unnormalised"), FakeCorpus(), _OPEN)


def test_smoke_reports_a_clean_reference() -> None:
    report = smoke(make_config(("q-small",)), FakeModels(), FakeCorpus(), _OPEN)
    assert report.vocab == VOCAB
    assert report.max_normalisation_error < 1e-3


def _zero_kl(results: Results) -> Results:
    corpus = CorpusName.WIKITEXT2
    score = results.quants[0].scores[corpus]
    flat = score.model_copy(update={"mean_kl": Interval(estimate=0.0, low=0.0, high=0.0)})
    quant = results.quants[0].model_copy(update={"scores": {corpus: flat}})
    return _with(results, quants=(quant,))


@pytest.mark.integration
def test_smoke_comparison_refuses_a_zero_kl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(smoke_module, "run_eval", lambda config, _ctx: _zero_kl(_results(tmp_path)))
    with pytest.raises(ConfigError, match="identical to the reference"):
        _ = smoke_comparison(make_config(("q-small",)), _ctx(tmp_path))


# --- demo self-check ----------------------------------------------------------------------------


def _demo_config() -> RunConfig:
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    return _config_with(quants=(quant,))


@pytest.mark.integration
def test_demo_refuses_a_reference_with_no_linear_layers(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no Linear layers"):
        _ = run_demo(_demo_config(), _ctx(tmp_path), tmp_path / "out")


def test_selfcheck_names_a_missing_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(demo, "run_demo", lambda *_a: tmp_path / "nowhere" / "report.md")
    with pytest.raises(SmokeFailed, match=r"report.md was not written"):
        run_selfcheck(_demo_config(), _ctx(tmp_path), tmp_path)


@pytest.mark.integration
def test_selfcheck_refuses_a_reference_that_does_not_repeat(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, _BrokenModels("batch-noise"))
    config = make_config(("q-small",))
    quant = config.quants[0]
    assert quant.name == "q-small"
    with pytest.raises(SmokeFailed, match=r"KL\(ref\|\|ref\) on wikitext2"):
        run_selfcheck(config, ctx, tmp_path / "out")


@pytest.mark.integration
def test_selfcheck_refuses_a_quant_with_zero_kl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real = _results(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    _ = (out / "report.md").write_text("r", encoding="utf-8")
    _ = (out / "results.json").write_text(_zero_kl(real).model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(demo, "run_demo", lambda *_a: out / "report.md")
    with pytest.raises(SmokeFailed, match="is not above 0"):
        run_selfcheck(make_config(("q-small",)), _ctx(tmp_path), out)


# --- suite resume -------------------------------------------------------------------------------


@pytest.mark.integration
def test_a_results_file_of_another_schema_is_refused_not_overwritten(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    out = tmp_path / "out"
    models = FakeModels()
    _ = run_all([config], _ctx(tmp_path, models), out)
    stored = out / config.name / "results.json"
    data = json.loads(stored.read_text(encoding="utf-8"))
    data["schema_version"] = 0
    old = json.dumps(data)
    _ = stored.write_text(old, encoding="utf-8")
    models.loads.clear()
    with pytest.raises(SuiteFailed, match=config.name):
        _ = run_all([config], _ctx(tmp_path, models), out)
    assert not models.loads, "an old-version folder must not be recomputed"
    assert stored.read_text(encoding="utf-8") == old


def test_the_index_is_written_even_when_an_unexpected_error_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(("q-small",))
    out = tmp_path / "out"
    out.mkdir()

    def _boom(*_a: object) -> Path:
        raise KeyError("unexpected")

    monkeypatch.setattr(run_all_module, "run_and_write", _boom)
    with pytest.raises(KeyError):
        _ = run_all([config], _ctx(tmp_path, FakeModels()), out)
    assert (out / "INDEX.md").exists()


@pytest.mark.integration
def test_a_run_missing_an_output_file_is_rerun(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    out = tmp_path / "out"
    models = FakeModels()
    _ = run_all([config], _ctx(tmp_path, models), out)
    (out / config.name / "report.md").unlink()
    models.loads.clear()
    _ = run_all([config], _ctx(tmp_path, models), out)
    assert models.loads, "a folder without report.md is not finished"
    assert (out / config.name / "report.md").stat().st_size > 0


@pytest.mark.integration
def test_a_run_without_layer_views_is_rerun_when_the_suite_asks_for_them(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    out = tmp_path / "out"
    models = FakeModels()
    _ = run_all([config], _ctx(tmp_path, models), out)
    directory = out / config.name
    assert run_all_module._is_finished(config, directory, layer_views=False)
    assert not run_all_module._is_finished(config, directory, layer_views=True)
    _ = (directory / LAYERS_CSV).write_text("layer\n", encoding="utf-8")
    assert run_all_module._is_finished(config, directory, layer_views=True)


def test_a_failed_suite_config_leaves_a_failed_report_and_an_event_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*_args: object) -> Path:
        raise ValueError("model went bad")

    monkeypatch.setattr(wiring_module, "run_report", _fail)
    config = make_config(("q-small",))
    out = tmp_path / "out"
    with pytest.raises(SuiteFailed):
        _ = run_all([config], _ctx(tmp_path), out)
    assert "model went bad" in (out / config.name / "FAILED.md").read_text(encoding="utf-8")
    assert (out / config.name / "run.jsonl").exists()
    assert (out / "INDEX.md").exists()


@pytest.mark.integration
def test_a_run_survives_out_of_memory_by_waiting_and_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = layer_views.run_eval_detailed
    calls: list[int] = []

    def _flaky(config: RunConfig, ctx: RunContext, measure: object = None) -> object:
        calls.append(1)
        if len(calls) < 3:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(config, ctx)

    monkeypatch.setattr(layer_views, "run_eval_detailed", _flaky)
    monkeypatch.setattr(layer_views.time, "sleep", lambda _s: None)
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV)
    report = layer_views.run_report(make_config(("q-small",)), ctx, tmp_path / "out")
    assert report.exists()
    assert len(calls) == 3


@pytest.mark.integration
def test_a_failing_layer_view_degrades_to_the_headline_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_a: object) -> dict[str, object]:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(layer_views, "measure_layer_diff", _boom)
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV, layer_views=True)
    out = tmp_path / "out"
    report = layer_views.run_report(make_config(("q-small",)), ctx, out)
    assert report.exists()
    assert "CUDA out of memory" in (out / "layers.md").read_text(encoding="utf-8")


@pytest.mark.integration
def test_one_failing_quant_keeps_the_other_quants_layer_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    stats = {
        "local_rel_l2": 0.1,
        "propagated_rel_l2": 0.2,
        "local_cos": 0.99,
        "propagated_cos": 0.98,
    }

    def _second_fails(*_a: object) -> dict[str, dict[str, float]]:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("second quant broke")
        return {"model.layers.0.mlp": stats}

    monkeypatch.setattr(layer_views, "measure_layer_diff", _second_fails)
    monkeypatch.setattr(
        layer_views, "measure_linear_diff", lambda *_a: {"model.layers.0.mlp.up_proj": stats}
    )
    monkeypatch.setattr(layer_views, "_swap_kl", lambda *_a: {})
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV, layer_views=True)
    out = tmp_path / "out"
    _ = layer_views.run_report(make_config(("q-small", "q-big")), ctx, out)
    assert len(calls) == 2
    assert (out / LAYERS_CSV).exists()


def test_a_cuda_fatal_layer_view_error_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fatal(*_a: object) -> dict[str, object]:
        raise RuntimeError("CUDA error: device-side assert triggered")

    monkeypatch.setattr(layer_views, "measure_layer_diff", _fatal)
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV, layer_views=True)
    with pytest.raises(RuntimeError, match="CUDA error"):
        _ = layer_views.run_report(make_config(("q-small",)), ctx, tmp_path / "out")


@pytest.mark.integration
def test_a_rerun_without_layer_views_clears_the_old_layer_files(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    for name in LAYER_OUTPUTS:
        _ = (out / name).write_text("from an earlier run", encoding="utf-8")
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV)
    _ = layer_views.run_report(make_config(("q-small",)), ctx, out)
    assert [name for name in LAYER_OUTPUTS if (out / name).exists()] == []
