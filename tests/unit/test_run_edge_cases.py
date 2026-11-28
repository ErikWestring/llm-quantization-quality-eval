"""Run, config and CLI edge cases: hostile names, partial runs, demo paths, env capture."""

import importlib.util
import subprocess
from pathlib import Path

import pytest
from fakes import ENV, SHA, FakeCorpus, TinyLlamaModels, make_config
from pydantic import ValidationError
from typer.testing import CliRunner

from llm_quantization_quality_eval.adapters.env import capture_env
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.demo import DEMO_INT4_REPO
from llm_quantization_quality_eval.app.run_all import run_all
from llm_quantization_quality_eval.cli.main import app
from llm_quantization_quality_eval.core.schema import (
    REFERENCE_AA_ARM,
    ModelRef,
    QuantSpec,
    RunConfig,
)

_RUNNER = CliRunner()
_CONFIGS = Path(__file__).parents[2] / "configs"


def _demo_config() -> RunConfig:
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    return make_config(("x",)).model_copy(update={"quants": (quant,)})


@pytest.mark.integration
def test_run_all_serves_the_demo_quant_without_the_hub(tmp_path: Path) -> None:
    ctx = RunContext(TinyLlamaModels(), FakeCorpus(), tmp_path / "c", ENV)
    index = run_all([_demo_config()], ctx, tmp_path / "out")
    assert "fake" in index.read_text(encoding="utf-8")


@pytest.mark.e2e
def test_smoke_gpu_serves_the_demo_quant_without_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = RunContext(TinyLlamaModels(), FakeCorpus(), tmp_path / "c", ENV)
    monkeypatch.setattr("llm_quantization_quality_eval.cli.main.build_context", lambda *_: ctx)
    monkeypatch.setattr("llm_quantization_quality_eval.cli.main.check_repo_access", lambda _: None)
    toml = (
        (_CONFIGS / "demo-cpu.toml").read_text(encoding="utf-8").replace("top_k = 128", "top_k = 8")
    )
    config_path = tmp_path / "demo.toml"
    _ = config_path.write_text(toml, encoding="utf-8")
    result = _RUNNER.invoke(
        app, ["smoke", str(config_path), "--gpu", "--cache", str(tmp_path / "cache")]
    )
    assert result.exit_code == 0, result.output
    assert "compared on" in result.output


def test_list_of_a_missing_directory_is_an_error_not_an_empty_listing(tmp_path: Path) -> None:
    result = _RUNNER.invoke(app, ["list", str(tmp_path / "nope")])
    assert result.exit_code == 1
    assert "not a directory" in result.output


def test_env_probe_that_hangs_is_recorded_as_absent_not_a_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def hang(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd="git", timeout=30)

    monkeypatch.setattr("llm_quantization_quality_eval.adapters.env.subprocess.run", hang)
    env = capture_env(Path("."))
    assert env.git_sha is None
    assert env.git_dirty is None


@pytest.mark.parametrize(
    "script", ["gen_api_surface", "gen_module_view", "render_prd_requirements"]
)
def test_generator_scripts_refuse_a_mistyped_check_flag_instead_of_rewriting(script: str) -> None:
    path = Path(__file__).parents[2] / "scripts" / f"{script}.py"
    spec = importlib.util.spec_from_file_location(script, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--chek"]) == 2


@pytest.mark.parametrize("name", [REFERENCE_AA_ARM, "a|b", "", "  ", "two\nlines"])
def test_quant_names_that_break_tables_or_collide_with_the_aa_arm_are_refused(name: str) -> None:
    with pytest.raises(ValidationError, match="quant name"):
        _ = QuantSpec(name=name, model=ModelRef(repo_id="org/q", revision=SHA))
