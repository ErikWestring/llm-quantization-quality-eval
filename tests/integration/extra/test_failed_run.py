"""A failed run: FAILED.md with the traceback, no half report, an event log, and a clean retry."""

import logging
from pathlib import Path

import pytest
from fakes import WINDOWS, FakeModels, make_config

from llm_quantization_quality_eval.core.platform.errors import GatedModel

from ._support import RUN_NAME, FailingModels, RunWorld, events, invoke, patch_ports

_SHA_REF = "org/q-big"


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RunWorld:
    world = RunWorld(make_config(("q-small", "q-big")), FakeModels())
    patch_ports(monkeypatch, world, tmp_path / "run.toml")
    return world


@pytest.fixture
def paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "run.toml", tmp_path / "out", tmp_path / "cache"


def _run_dir(paths: tuple[Path, Path, Path]) -> Path:
    return paths[1] / RUN_NAME


def test_a_model_failure_exits_1_with_the_pipeline_error_on_one_line(
    world: RunWorld, paths: tuple[Path, Path, Path]
) -> None:
    world.models = FailingModels(_SHA_REF, GatedModel("org/q-big needs a licence"))
    result = invoke(*paths)
    assert result.exit_code == 1
    assert "error: org/q-big needs a licence" in result.output


@pytest.mark.integration
def test_a_failed_run_writes_failed_md_with_the_error_and_the_traceback(
    world: RunWorld, paths: tuple[Path, Path, Path]
) -> None:
    world.models = FailingModels(_SHA_REF, GatedModel("org/q-big needs a licence"))
    _ = invoke(*paths)
    text = (_run_dir(paths) / "FAILED.md").read_text(encoding="utf-8")
    assert text.startswith(f"# {RUN_NAME}: FAILED\n")
    assert "Error: `GatedModel: org/q-big needs a licence`" in text
    assert "Traceback (most recent call last)" in text
    assert "GatedModel: org/q-big needs a licence" in text.split("```")[1]


@pytest.mark.integration
def test_a_failed_first_run_leaves_no_report_results_or_parquet(
    world: RunWorld, paths: tuple[Path, Path, Path]
) -> None:
    world.models = FailingModels(_SHA_REF, GatedModel("locked"))
    _ = invoke(*paths)
    present = {p.name for p in _run_dir(paths).iterdir()}
    assert present == {"FAILED.md", "run.jsonl"}


@pytest.mark.integration
def test_an_unexpected_exception_also_writes_failed_md_and_reaches_the_caller(
    world: RunWorld, paths: tuple[Path, Path, Path]
) -> None:
    world.models = FailingModels(_SHA_REF, RuntimeError("kernel exploded"))
    result = invoke(*paths)
    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert "RuntimeError: kernel exploded" in (_run_dir(paths) / "FAILED.md").read_text(
        encoding="utf-8"
    )


@pytest.mark.integration
def test_a_failed_rerun_keeps_the_previous_good_report_untouched(
    world: RunWorld, paths: tuple[Path, Path, Path]
) -> None:
    assert invoke(*paths).exit_code == 0
    report = _run_dir(paths) / "report.md"
    before = report.read_bytes()
    world.models = FailingModels(_SHA_REF, GatedModel("locked"))
    assert invoke(*paths).exit_code == 1
    assert report.read_bytes() == before
    assert (_run_dir(paths) / "FAILED.md").is_file()


@pytest.mark.integration
def test_a_successful_retry_removes_the_stale_failed_md(
    world: RunWorld, paths: tuple[Path, Path, Path]
) -> None:
    world.models = FailingModels(_SHA_REF, GatedModel("locked"))
    assert invoke(*paths).exit_code == 1
    world.models = FakeModels()
    assert invoke(*paths).exit_code == 0
    assert not (_run_dir(paths) / "FAILED.md").exists()
    assert (_run_dir(paths) / "report.md").is_file()


@pytest.mark.integration
def test_the_retry_after_a_failure_reuses_the_reference_cache_instead_of_rebuilding_it(
    world: RunWorld, paths: tuple[Path, Path, Path]
) -> None:
    world.models = FailingModels(_SHA_REF, GatedModel("locked"))
    _ = invoke(*paths)
    resumed = world.models = FakeModels()
    assert invoke(*paths).exit_code == 0
    cold = world.models = FakeModels()
    assert invoke(paths[0], paths[1], paths[2].parent / "cache-cold").exit_code == 0
    # a cold run also builds the teacher cache: one forward per window (WINDOWS = 40)
    assert len(cold.batch_sizes) - len(resumed.batch_sizes) == WINDOWS


@pytest.mark.integration
def test_the_event_log_of_a_failed_run_stops_after_the_stage_that_finished(
    world: RunWorld, paths: tuple[Path, Path, Path], caplog: pytest.LogCaptureFixture
) -> None:
    world.models = FailingModels(_SHA_REF, GatedModel("locked"))
    caplog.set_level(logging.INFO)
    _ = invoke(*paths)
    messages = [e["message"] for e in events(_run_dir(paths))]
    assert messages[0].startswith("reference scored on wikitext2")
    assert not any(m.startswith("q-big scored") for m in messages)
