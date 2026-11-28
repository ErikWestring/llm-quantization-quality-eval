"""Integration: every qeval command end to end through the CLI, with fake ports behind the wiring."""

from pathlib import Path

import pytest
from fakes import ENV, SHA, FakeCorpus, FakeModels, TinyLlamaModels, make_config
from typer.testing import CliRunner

from llm_quantization_quality_eval.adapters.per_window_store import read_per_window
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.demo import DEMO_INT4_REPO
from llm_quantization_quality_eval.cli import main as cli
from llm_quantization_quality_eval.core.platform.errors import GatedModel, SmokeFailed
from llm_quantization_quality_eval.core.schema import ModelRef, QuantSpec, RunConfig

_RUNNER = CliRunner()


def _demo_config() -> RunConfig:
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    return make_config(("x",)).model_copy(update={"quants": (quant,)})


@pytest.fixture
def toml(tmp_path: Path) -> Path:
    """A file the CLI accepts as a config path; the loader itself is replaced by the patch below."""
    path = tmp_path / "run.toml"
    _ = path.write_text("# replaced by the patched loader\n", encoding="utf-8")
    return path


@pytest.fixture
def fake_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config(("q-small",))

    def context(_config: RunConfig, cache: Path, layer_views: bool = False) -> RunContext:
        return RunContext(FakeModels(), FakeCorpus(), cache, ENV, layer_views=layer_views)

    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr(cli, "build_context", context)
    monkeypatch.setattr(cli, "check_repo_access", lambda _repo: None)


@pytest.mark.integration
def test_run_writes_the_report_under_the_config_name(
    fake_ports: None, toml: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    result = _RUNNER.invoke(
        cli.app,
        ["run", str(toml), "--out", str(out), "--cache", str(tmp_path / "c"), "--no-layers"],
    )
    assert result.exit_code == 0, result.output
    name = make_config(("q-small",)).name
    lines = result.output.strip().splitlines()
    report_at = lines.index(str(out / name / "report.md"))
    assert lines[report_at + 1].startswith("q-small on wikitext2: mean KL ")
    assert load_results(out / name / "results.json").quants[0].quant.name == "q-small"


@pytest.mark.integration
def test_run_leaves_no_layer_files_without_the_layers_option(
    fake_ports: None, toml: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    args = ["run", str(toml), "--out", str(out), "--cache", str(tmp_path / "c"), "--no-layers"]
    assert _RUNNER.invoke(cli.app, args).exit_code == 0
    assert not (out / make_config(("q-small",)).name / "layers.md").exists()


def test_run_reports_a_pipeline_error_as_one_line_and_exit_1(
    monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    def refuse(_path: Path) -> RunConfig:
        raise GatedModel("org/locked needs a licence")

    monkeypatch.setattr(cli, "load_config", refuse)
    result = _RUNNER.invoke(
        cli.app,
        [
            "run",
            str(toml),
            "--out",
            str(tmp_path / "o"),
            "--cache",
            str(tmp_path / "c"),
            "--no-layers",
        ],
    )
    assert result.exit_code == 1
    assert "error: org/locked needs a licence" in result.output
    assert "Traceback" not in result.output


@pytest.mark.integration
def test_run_all_writes_each_run_and_an_index(
    fake_ports: None, monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    base = make_config(("q-small",))
    configs = [base.model_copy(update={"name": "one"}), base.model_copy(update={"name": "two"})]
    monkeypatch.setattr(cli, "load_suite", lambda _path: configs)
    monkeypatch.setattr(
        cli,
        "build_suite_context",
        lambda _configs, cache, layer_views=False: RunContext(
            FakeModels(), FakeCorpus(), cache, ENV, layer_views=layer_views
        ),
    )
    out = tmp_path / "out"
    result = _RUNNER.invoke(
        cli.app,
        ["run-all", str(toml), "--out", str(out), "--cache", str(tmp_path / "c"), "--no-layers"],
    )
    assert result.exit_code == 0, result.output
    assert (out / "one" / "report.md").is_file()
    assert (out / "two" / "report.md").is_file()
    assert "[two](two/report.md)" in Path(result.output.strip().splitlines()[-1]).read_text(
        encoding="utf-8"
    )


def test_smoke_with_a_config_prints_what_it_scored(
    fake_ports: None, toml: Path, tmp_path: Path
) -> None:
    result = _RUNNER.invoke(cli.app, ["smoke", str(toml), "--cache", str(tmp_path / "c")])
    assert result.exit_code == 0, result.output
    assert "ok: " in result.output
    assert "positions, vocab" in result.output


@pytest.mark.integration
def test_smoke_gpu_also_runs_a_comparison(fake_ports: None, toml: Path, tmp_path: Path) -> None:
    result = _RUNNER.invoke(cli.app, ["smoke", str(toml), "--gpu", "--cache", str(tmp_path / "c")])
    assert result.exit_code == 0, result.output
    assert "q-small compared on" in result.output


def test_smoke_refuses_a_gated_repo_with_exit_1(
    fake_ports: None, monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    def gated(repo_id: str) -> None:
        raise GatedModel(f"{repo_id} is gated")

    monkeypatch.setattr(cli, "check_repo_access", gated)
    result = _RUNNER.invoke(cli.app, ["smoke", str(toml), "--cache", str(tmp_path / "c")])
    assert result.exit_code == 1
    assert "is gated" in result.output


def test_run_refuses_a_gated_quant_before_any_model_loads(
    fake_ports: None, monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    seen: list[str] = []

    def gated(repo_id: str) -> None:
        seen.append(repo_id)
        if repo_id.endswith("q-small"):
            raise GatedModel(f"{repo_id} is gated")

    monkeypatch.setattr(cli, "check_repo_access", gated)
    result = _RUNNER.invoke(
        cli.app,
        ["run", str(toml), "--out", str(tmp_path / "out"), "--cache", str(tmp_path / "c")],
    )
    assert result.exit_code == 1
    assert "is gated" in result.output
    assert seen[0] == "org/ref", "the reference is checked first, then quants in config order"
    assert not (tmp_path / "out" / make_config(("q-small",)).name).exists()


@pytest.mark.integration
def test_smoke_without_a_config_runs_the_self_test(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "load_config", lambda _path: _demo_config())
    monkeypatch.setattr(
        cli,
        "build_context",
        lambda _c, cache: RunContext(TinyLlamaModels(), FakeCorpus(), cache, ENV),
    )
    result = _RUNNER.invoke(cli.app, ["smoke", "--cache", str(tmp_path / "c")])
    assert result.exit_code == 0, result.output
    assert "smoke: ok" in result.output


def test_a_failed_selfcheck_prints_one_error_line_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _failing_selfcheck(*_args: object, **_kwargs: object) -> None:
        raise SmokeFailed("KL(ref||ref) is not 0")

    monkeypatch.setattr(cli, "load_config", lambda _path: _demo_config())
    monkeypatch.setattr(
        cli,
        "build_context",
        lambda _c, cache: RunContext(TinyLlamaModels(), FakeCorpus(), cache, ENV),
    )
    monkeypatch.setattr(cli, "run_selfcheck", _failing_selfcheck)
    result = _RUNNER.invoke(cli.app, ["smoke", "--cache", str(tmp_path / "c")])
    assert result.exit_code == 1
    assert "error: KL(ref||ref) is not 0" in result.output
    assert "smoke: ok" not in result.output


@pytest.mark.integration
def test_demo_writes_a_report_with_layer_views(
    monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "load_config", lambda _path: _demo_config())
    monkeypatch.setattr(
        cli,
        "build_context",
        lambda _c, cache, layer_views=False: RunContext(
            TinyLlamaModels(), FakeCorpus(), cache, ENV, layer_views=layer_views
        ),
    )
    out = tmp_path / "demo"
    result = _RUNNER.invoke(
        cli.app, ["demo", str(toml), "--out", str(out), "--cache", str(tmp_path / "c")]
    )
    assert result.exit_code == 0, result.output
    run_dir = out
    assert (run_dir / "report.md").is_file()
    assert (run_dir / "layers.md").is_file()
    layers_md = (run_dir / "layers.md").read_text(encoding="utf-8")
    assert "rtn-int4" in layers_md
    assert "local NMSE (dB)" in layers_md
    assert (run_dir / "layers.csv").is_file()
    for name in ("layers.png", "heatmap.png", "results.json"):
        assert (run_dir / name).is_file(), name
    windows = read_per_window(run_dir / "per_window.parquet")
    assert {arm for arm, _ in windows} == {"rtn-int4", "reference-aa"}
    results = load_results(run_dir / "results.json")
    scored = results.quants[0].scores[results.config.corpora[0].name]
    kl = windows[("rtn-int4", results.config.corpora[0].name.value)].kl
    assert kl.mean() == pytest.approx(scored.mean_kl.estimate)


def test_log_file_option_records_the_run(fake_ports: None, toml: Path, tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    args = [
        "--log-file",
        str(log),
        "run",
        str(toml),
        "--out",
        str(tmp_path / "o"),
        "--cache",
        str(tmp_path / "c"),
        "--no-layers",
    ]
    assert _RUNNER.invoke(cli.app, args).exit_code == 0
    assert "reference scored" in log.read_text(encoding="utf-8")


def test_a_missing_config_file_is_a_usage_error(tmp_path: Path) -> None:
    result = _RUNNER.invoke(cli.app, ["run", str(tmp_path / "absent.toml")])
    assert result.exit_code == 2
