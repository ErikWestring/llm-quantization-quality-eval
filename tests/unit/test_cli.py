"""The qeval CLI: thin wiring over the app functions, plus every shipped config validating."""

from importlib.resources import files
from pathlib import Path

import pytest
from fakes import ENV, FakeCorpus, FakeModels, make_config
from typer.testing import CliRunner

from llm_quantization_quality_eval.adapters.config_loader import load_config, load_suite
from llm_quantization_quality_eval.adapters.per_window_store import (
    WindowRow,
    read_per_window,
    write_per_window,
)
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.layer_views import run_report
from llm_quantization_quality_eval.cli.main import app
from llm_quantization_quality_eval.core.schema import CorpusName

_CONFIGS = Path(__file__).parents[2] / "configs"
_SHIPPED = sorted(p for p in _CONFIGS.glob("*.toml") if p.name != "suite.toml")
_RUNNER = CliRunner()


@pytest.mark.parametrize("path", _SHIPPED, ids=[p.name for p in _SHIPPED])
def test_shipped_config_validates(path: Path) -> None:
    config = load_config(path)
    assert config.name == path.stem
    assert {c.name for c in config.corpora} >= {CorpusName.WIKITEXT2}


def test_suite_lists_only_shipped_configs() -> None:
    suite = load_suite(_CONFIGS / "suite.toml")
    assert [c.name for c in suite] == ["qwen3.5-4b", "gemma-4-e4b"]


def test_packaged_demo_config_matches_the_shipped_one() -> None:
    """`qeval demo`/`smoke` read the packaged copy, so it must not drift from configs/demo-cpu.toml."""
    packaged = files("llm_quantization_quality_eval") / "configs" / "demo-cpu.toml"
    shipped = (_CONFIGS / "demo-cpu.toml").read_text(encoding="utf-8")
    assert packaged.read_text(encoding="utf-8") == shipped


def test_demo_dry_run_needs_no_configs_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[str] = []
    monkeypatch.setattr("llm_quantization_quality_eval.cli.main.check_repo_access", checked.append)
    monkeypatch.chdir(tmp_path)
    result = _RUNNER.invoke(app, ["demo", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "nothing was loaded or written" in result.output
    assert checked == ["Qwen/Qwen3.5-0.8B"], "the in-process demo quant has no Hub repo to check"


def test_list_prints_config_names() -> None:
    result = _RUNNER.invoke(app, ["list", str(_CONFIGS)])
    assert result.exit_code == 0
    assert "demo-cpu.toml" in result.output
    assert "suite.toml: suite of" in result.output
    assert "quants (" in result.output


def test_list_rejects_malformed_toml(tmp_path: Path) -> None:
    _ = (tmp_path / "broken.toml").write_text("not = [valid", encoding="utf-8")
    result = _RUNNER.invoke(app, ["list", str(tmp_path)])
    assert result.exit_code == 1
    assert "not valid TOML" in result.output


def test_list_rejects_a_suite_whose_members_are_not_file_names(tmp_path: Path) -> None:
    _ = (tmp_path / "suite.toml").write_text("configs = [1, 2]\n", encoding="utf-8")
    result = _RUNNER.invoke(app, ["list", str(tmp_path)])
    assert result.exit_code == 1
    assert "must be a list of file names" in result.output


def test_bad_config_is_one_message_and_exit_1(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    _ = bad.write_text('name = "x"\n', encoding="utf-8")
    result = _RUNNER.invoke(app, ["smoke", str(bad)])
    assert result.exit_code == 1
    assert "bad.toml" in result.output


def test_dry_run_prints_the_plan_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[str] = []
    monkeypatch.setattr("llm_quantization_quality_eval.cli.main.check_repo_access", checked.append)
    monkeypatch.setattr(
        "llm_quantization_quality_eval.cli.main.check_resources",
        lambda _config, dry_run=False: ["disk: ok"],
    )
    out, cache = tmp_path / "out", tmp_path / "cache"
    config = load_config(_CONFIGS / "qwen3.5-4b.toml")
    result = _RUNNER.invoke(
        app,
        [
            "run",
            str(_CONFIGS / "qwen3.5-4b.toml"),
            "--dry-run",
            "--out",
            str(out),
            "--cache",
            str(cache),
        ],
    )
    assert result.exit_code == 0
    assert f"reference: {config.reference.repo_id}" in result.output
    assert all(q.name in result.output for q in config.quants)
    assert "nothing was loaded or written" in result.output
    assert "disk: ok" in result.output
    assert set(checked) >= {config.reference.repo_id}
    assert not out.exists()
    assert not cache.exists()


def test_dry_run_still_rejects_a_bad_config(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    _ = bad.write_text('name = "x"\n', encoding="utf-8")
    result = _RUNNER.invoke(app, ["run", str(bad), "--dry-run"])
    assert result.exit_code == 1
    assert "bad.toml" in result.output


@pytest.mark.parametrize("command", ["demo", "run-all"])
def test_demo_and_run_all_dry_run_print_plans_and_write_nothing(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[str] = []
    monkeypatch.setattr("llm_quantization_quality_eval.cli.main.check_repo_access", checked.append)
    monkeypatch.setattr(
        "llm_quantization_quality_eval.cli.main.check_resources",
        lambda _config, dry_run=False: ["disk: ok"],
    )
    monkeypatch.chdir(tmp_path)
    args = [command, "--dry-run", "--out", str(tmp_path / "out"), "--cache", str(tmp_path / "c")]
    args += [str(_CONFIGS / ("suite.toml" if command == "run-all" else "demo-cpu.toml"))]
    result = _RUNNER.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "nothing was loaded or written" in result.output
    assert checked
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "c").exists()


def test_version_flag_prints_the_package_version() -> None:
    result = _RUNNER.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.startswith("qeval 1.")


def _run_dir(tmp_path: Path) -> Path:
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV, layer_views=False)
    _ = run_report(make_config(("q-small",)), ctx, tmp_path / "run")
    return tmp_path / "run"


@pytest.mark.integration
def test_report_regenerates_a_run_directory_in_place(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    before = load_results(run / "results.json")
    (run / "report.md").unlink()
    result = _RUNNER.invoke(app, ["report", str(run)])
    assert result.exit_code == 0, result.output
    assert (run / "report.md").read_text(encoding="utf-8").strip() != ""
    assert load_results(run / "results.json") == before


@pytest.mark.integration
def test_report_refuses_a_run_without_per_window_parquet(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    (run / "per_window.parquet").unlink()
    result = _RUNNER.invoke(app, ["report", str(run)])
    assert result.exit_code == 1
    assert "per_window.parquet" in result.output


@pytest.mark.integration
def test_report_refuses_a_parquet_from_another_run(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    windows = read_per_window(run / "per_window.parquet")
    row = windows[("q-small", "wikitext2")]
    windows[("q-small", "wikitext2")] = WindowRow(
        "q-small", "wikitext2", row.kl + 1.0, row.top1, row.nll
    )
    write_per_window(run / "per_window.parquet", list(windows.values()))
    result = _RUNNER.invoke(app, ["report", str(run)])
    assert result.exit_code == 1
    assert "mean KL" in result.output


@pytest.mark.integration
def test_report_refuses_a_parquet_missing_a_quant(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    kept = [
        r for (arm, _), r in read_per_window(run / "per_window.parquet").items() if arm != "q-small"
    ]
    write_per_window(run / "per_window.parquet", kept)
    result = _RUNNER.invoke(app, ["report", str(run)])
    assert result.exit_code == 1
    assert "no rows for q-small" in result.output
