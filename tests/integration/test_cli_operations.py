"""Integration: command-line behaviour that spans commands: layers default, suite failures, dry run, usage."""

from pathlib import Path
from typing import override

import pytest
import torch
from fakes import ENV, SHA, FakeCorpus, FakeModels, TinyLlamaModels, make_config
from typer.main import get_group
from typer.testing import CliRunner

from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.demo import DEMO_INT4_REPO
from llm_quantization_quality_eval.app.run_all import run_all
from llm_quantization_quality_eval.cli import main as cli
from llm_quantization_quality_eval.core.platform.errors import GatedModel
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import ModelRef, QuantSpec, RunConfig

_RUNNER = CliRunner()


class _ExplodingModels(FakeModels):
    """Raises an error type the suite does not treat as a per-config failure."""

    @override
    def load(self, ref: ModelRef) -> LoadedModel:
        if ref.repo_id.endswith("q-clone"):
            raise KeyError("boom")
        return super().load(ref)


class _PerturbedLlama(TinyLlamaModels):
    """A tiny Llama whose quants carry small weight noise, so they differ from the reference."""

    @override
    def load(self, ref: ModelRef) -> LoadedModel:
        loaded = super().load(ref)
        if ref.repo_id != "org/ref":
            gen = torch.Generator().manual_seed(9)
            for param in loaded.module.parameters():
                _ = param.add_(torch.randn(param.shape, generator=gen) * 0.02)
        return loaded


@pytest.fixture
def toml(tmp_path: Path) -> Path:
    path = tmp_path / "run.toml"
    _ = path.write_text("# replaced by the patched loader\n", encoding="utf-8")
    return path


def _named(quant: str, name: str) -> RunConfig:
    return make_config((quant,)).model_copy(update={"name": name})


def _patch_suite(monkeypatch: pytest.MonkeyPatch, configs: list[RunConfig]) -> None:
    monkeypatch.setattr(cli, "load_suite", lambda _path: configs)
    monkeypatch.setattr(
        cli,
        "build_suite_context",
        lambda _c, cache, layer_views=False: RunContext(
            FakeModels(), FakeCorpus(), cache, ENV, layer_views=layer_views
        ),
    )
    monkeypatch.setattr(cli, "check_repo_access", lambda _repo: None)


def test_run_measures_layers_unless_switched_off(
    monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    config = make_config(("x",)).model_copy(update={"quants": (quant,)})
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr(cli, "check_repo_access", lambda _repo: None)
    monkeypatch.setattr(
        cli,
        "build_context",
        lambda _c, cache, layer_views=False: RunContext(
            _PerturbedLlama(), FakeCorpus(), cache, ENV, layer_views=layer_views
        ),
    )
    out = tmp_path / "out"
    result = _RUNNER.invoke(
        cli.app, ["run", str(toml), "--out", str(out), "--cache", str(tmp_path / "c")]
    )
    assert result.exit_code == 0, result.output
    run_dir = out / config.name
    for name in ("layers.md", "layers.png", "heatmap.png"):
        assert (run_dir / name).stat().st_size > 0, name


def test_suite_refuses_a_gated_config_before_any_run(
    monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    _patch_suite(monkeypatch, [_named("q-small", "one"), _named("q-big", "two")])

    def gated(repo_id: str) -> None:
        if repo_id.endswith("q-big"):
            raise GatedModel(f"{repo_id} is gated")

    monkeypatch.setattr(cli, "check_repo_access", gated)
    out = tmp_path / "out"
    result = _RUNNER.invoke(
        cli.app, ["run-all", str(toml), "--out", str(out), "--cache", str(tmp_path / "c")]
    )
    assert result.exit_code == 1
    assert "org/q-big is gated" in result.output
    assert not (out / "one").exists()
    assert not (out / "two").exists()


class _CountingModels(FakeModels):
    """Records every model load, so a test can assert that none happened."""

    def __init__(self) -> None:
        super().__init__()
        self.loads: list[str] = []

    @override
    def load(self, ref: ModelRef) -> LoadedModel:
        self.loads.append(ref.repo_id)
        return super().load(ref)


def test_a_gated_repo_in_a_later_config_stops_the_suite_before_any_model_loads(
    monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    models = _CountingModels()
    _patch_suite(monkeypatch, [_named("q-small", "one"), _named("q-big", "two")])
    monkeypatch.setattr(
        cli,
        "build_suite_context",
        lambda _c, cache, layer_views=False: RunContext(
            models, FakeCorpus(), cache, ENV, layer_views=layer_views
        ),
    )

    def gated(repo_id: str) -> None:
        if repo_id.endswith("q-big"):
            raise GatedModel(f"{repo_id} is gated")

    monkeypatch.setattr(cli, "check_repo_access", gated)
    result = _RUNNER.invoke(
        cli.app,
        ["run-all", str(toml), "--out", str(tmp_path / "out"), "--cache", str(tmp_path / "c")],
    )
    assert result.exit_code == 1
    assert "org/q-big is gated" in result.output
    assert models.loads == []


def test_suite_names_every_failed_config_and_the_count(
    monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    configs = [_named("q-clone", "bad-a"), _named("q-small", "good"), _named("q-clone", "bad-b")]
    _patch_suite(monkeypatch, configs)
    out = tmp_path / "out"
    result = _RUNNER.invoke(
        cli.app,
        ["run-all", str(toml), "--out", str(out), "--cache", str(tmp_path / "c"), "--no-layers"],
    )
    assert result.exit_code == 1
    assert "2 of 3 configs failed: bad-a, bad-b" in result.output
    assert (out / "good" / "report.md").is_file()


def test_suite_aborts_on_an_unexpected_exception_and_indexes_what_finished(
    tmp_path: Path,
) -> None:
    configs = [_named("q-small", "first"), _named("q-clone", "boom"), _named("q-big", "later")]
    ctx = RunContext(_ExplodingModels(), FakeCorpus(), tmp_path / "cache", ENV)
    out = tmp_path / "out"
    with pytest.raises(KeyError, match="boom"):
        _ = run_all(configs, ctx, out)
    assert (out / "first" / "report.md").is_file()
    assert not (out / "later").exists()
    assert "[first](first/report.md)" in (out / "INDEX.md").read_text(encoding="utf-8")


def test_dry_run_prints_the_pinned_plan_and_loads_nothing(
    monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    config = make_config(("q-small",))
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr(cli, "check_repo_access", lambda _repo: None)

    def forbidden(*_args: object, **_kwargs: object) -> RunContext:
        raise AssertionError("a dry run must not build the model context")

    monkeypatch.setattr(cli, "build_context", forbidden)
    out = tmp_path / "out"
    result = _RUNNER.invoke(
        cli.app,
        ["run", str(toml), "--dry-run", "--out", str(out), "--cache", str(tmp_path / "c")],
    )
    assert result.exit_code == 0, result.output
    assert f"reference: org/ref@{SHA}" in result.output
    assert f"q-small: org/q-small@{SHA}" in result.output
    assert "nothing was loaded or written" in result.output
    assert not out.exists()


def test_an_undefined_option_is_a_usage_error_with_status_2(toml: Path) -> None:
    result = _RUNNER.invoke(cli.app, ["run", str(toml), "--no-such-option"])
    assert result.exit_code == 2
    assert "Usage:" in result.output


def test_no_arguments_prints_the_list_of_commands() -> None:
    result = _RUNNER.invoke(cli.app, [])
    for command in ("list", "smoke", "run", "run-all", "report", "demo"):
        assert command in result.output


def test_every_command_help_carries_an_example_that_names_it() -> None:
    commands = get_group(cli.app).commands
    for name, command in commands.items():
        help_text = _RUNNER.invoke(cli.app, [name, "--help"]).output
        example_lines = [ln.strip() for ln in help_text.splitlines() if "Example:" in ln]
        assert example_lines, f"{name} has no example"
        assert f"qeval {name}" in example_lines[0], name
        assert command.name == name


def test_the_list_example_runs_and_exits_0() -> None:
    assert _RUNNER.invoke(cli.app, ["list", "configs"]).exit_code == 0
