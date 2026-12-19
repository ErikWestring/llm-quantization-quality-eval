"""Wall-time budgets of the no-GPU commands, measured on a tiny in-memory Llama through the CLI."""

import time
from pathlib import Path

import pytest
from fakes import ENV, SHA, FakeCorpus, TinyLlamaModels, make_config
from typer.testing import CliRunner

from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.cli import main as cli
from llm_quantization_quality_eval.core.schema import DEMO_INT4_REPO, ModelRef, QuantSpec, RunConfig

_RUNNER = CliRunner()
# The requirements are 60 s and 5 min on 4 idle cores; these limits only catch a hang, since the
# tests run in parallel on shared machines.
_SELF_TEST_BUDGET_S = 600.0
_DEMO_BUDGET_S = 900.0


def _demo_config() -> RunConfig:
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    return make_config(("x",)).model_copy(update={"quants": (quant,)})


@pytest.fixture
def tiny_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_config", lambda _path: _demo_config())
    monkeypatch.setattr(
        cli,
        "build_context",
        lambda _c, cache, layer_views=False: RunContext(
            TinyLlamaModels(), FakeCorpus(), cache, ENV, layer_views=layer_views
        ),
    )


@pytest.mark.e2e
def test_self_test_finishes_within_its_budget(tiny_cli: None, tmp_path: Path) -> None:
    started_s = time.perf_counter()
    result = _RUNNER.invoke(cli.app, ["smoke", "--cache", str(tmp_path / "c")])
    elapsed_s = time.perf_counter() - started_s
    assert result.exit_code == 0, result.output
    assert elapsed_s <= _SELF_TEST_BUDGET_S


@pytest.mark.e2e
def test_demo_finishes_within_its_budget(tiny_cli: None, tmp_path: Path) -> None:
    config_path = tmp_path / "demo.toml"
    _ = config_path.write_text("# replaced by the patched loader\n", encoding="utf-8")
    started_s = time.perf_counter()
    result = _RUNNER.invoke(
        cli.app,
        ["demo", str(config_path), "--out", str(tmp_path / "o"), "--cache", str(tmp_path / "c")],
    )
    elapsed_s = time.perf_counter() - started_s
    assert result.exit_code == 0, result.output
    assert elapsed_s <= _DEMO_BUDGET_S
