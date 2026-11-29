"""What a finished CLI run leaves in its folder: the files, the event log, the console lines."""

import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fakes import WINDOWS, FakeModels, make_config

from llm_quantization_quality_eval.adapters.per_window_store import read_per_window
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.core.schema import REFERENCE_AA_ARM

from ._support import RUN_NAME, RunWorld, events, invoke, patch_ports

_STAGE_PATTERNS = (
    r"reference scored on wikitext2 \(40 windows\)",
    r"q-small scored on wikitext2",
    r"q-big scored on wikitext2",
    r"report written to .*report\.md",
)


def _stage_events(run_dir: Path) -> list[dict[str, str]]:
    """The stage events; vram lines appear only when an earlier test left CUDA initialised in this worker."""
    return [e for e in events(run_dir) if not e["logger"].endswith(".gpu_memory")]


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """One CLI run over the fake ports, shared by the read-only tests of this module."""
    root = tmp_path_factory.mktemp("artifacts")
    with pytest.MonkeyPatch.context() as monkeypatch:
        world = RunWorld(make_config(("q-small", "q-big")), FakeModels())
        patch_ports(monkeypatch, world, root / "run.toml")
        result = invoke(root / "run.toml", root / "out", root / "cache")
    assert result.exit_code == 0, result.output
    return root / "out" / RUN_NAME, result.output


@pytest.fixture
def rerun(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A function-scoped toml path with the fake ports patched in, for tests that run again."""
    patch_ports(
        monkeypatch,
        RunWorld(make_config(("q-small", "q-big")), FakeModels()),
        tmp_path / "run.toml",
    )
    return tmp_path / "run.toml"


@pytest.mark.integration
def test_run_folder_holds_exactly_the_documented_files(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "env.json",
        "kl_wikitext2.png",
        "per_window.parquet",
        "report.md",
        "results.json",
        "run.jsonl",
    ]


def test_every_output_file_is_non_empty(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    assert all(p.stat().st_size > 0 for p in run_dir.iterdir())


def test_no_temp_or_partial_files_remain(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    assert [p.name for p in run_dir.iterdir() if p.suffix in {".tmp", ".partial"}] == []


def test_run_jsonl_has_one_event_per_stage_in_order(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    messages = [e["message"] for e in _stage_events(run_dir)]
    assert len(messages) == len(_STAGE_PATTERNS)
    for message, pattern in zip(messages, _STAGE_PATTERNS, strict=True):
        assert re.fullmatch(pattern, message), message


def test_run_jsonl_events_have_the_four_documented_keys(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    assert {tuple(sorted(e)) for e in events(run_dir)} == {("level", "logger", "message", "time")}


def test_run_jsonl_timestamps_are_utc_iso_and_non_decreasing(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    stamps = [datetime.fromisoformat(e["time"]) for e in events(run_dir)]
    assert all(s.utcoffset() == timedelta(0) for s in stamps)
    assert stamps == sorted(stamps)


def test_run_jsonl_stage_events_come_from_the_stage_loggers(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    loggers = [e["logger"].rsplit(".", 1)[-1] for e in _stage_events(run_dir)]
    assert loggers == ["eval_stages", "eval_stages", "eval_stages", "report"]


@pytest.mark.integration
def test_a_rerun_overwrites_run_jsonl_instead_of_appending(rerun: Path, tmp_path: Path) -> None:
    assert invoke(rerun, tmp_path / "out", tmp_path / "cache").exit_code == 0
    assert invoke(rerun, tmp_path / "out", tmp_path / "cache").exit_code == 0
    assert len(_stage_events(tmp_path / "out" / RUN_NAME)) == len(_STAGE_PATTERNS)


def test_console_prints_the_report_path_then_one_headline_per_quant(
    finished: tuple[Path, str],
) -> None:
    run_dir, output = finished
    lines = output.splitlines()
    at = lines.index(str(run_dir / "report.md"))
    head = lines[at + 1 :]
    assert len(head) == 2
    pattern = r"(q-small|q-big) on wikitext2: mean KL \d\.\d{4} \[\d\.\d{4}, \d\.\d{4}\], \d+\.\dx floor \((above|within) noise\), same top-1 \d\.\d{3}"
    assert all(re.fullmatch(pattern, line) for line in head), head
    assert [line.split(" on ")[0] for line in head] == ["q-small", "q-big"]


def test_report_md_lists_both_quants_in_config_order(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert text.index("| q-small |") < text.index("| q-big |")


def test_a_bigger_noise_quant_scores_a_larger_mean_kl(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    small, big = load_results(run_dir / "results.json").quants
    assert small.scores[next(iter(small.scores))].mean_kl.estimate < (
        big.scores[next(iter(big.scores))].mean_kl.estimate
    )


def test_per_window_parquet_has_the_reference_repeat_and_each_quant(
    finished: tuple[Path, str],
) -> None:
    run_dir, _ = finished
    blocks = read_per_window(run_dir / "per_window.parquet")
    assert sorted(blocks) == sorted(
        [(REFERENCE_AA_ARM, "wikitext2"), ("q-small", "wikitext2"), ("q-big", "wikitext2")]
    )
    assert {len(b.kl) for b in blocks.values()} == {WINDOWS}


def test_per_window_mean_kl_equals_the_reported_estimate(finished: tuple[Path, str]) -> None:
    run_dir, _ = finished
    blocks = read_per_window(run_dir / "per_window.parquet")
    for quant in load_results(run_dir / "results.json").quants:
        for corpus, score in quant.scores.items():
            mean = float(blocks[(quant.quant.name, corpus.value)].kl.mean())
            assert mean == pytest.approx(score.mean_kl.estimate, rel=1e-6)


@pytest.mark.integration
def test_results_json_is_identical_between_a_cold_and_a_cache_warm_run(
    rerun: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "out" / RUN_NAME
    assert invoke(rerun, tmp_path / "out", tmp_path / "cache").exit_code == 0
    cold = (run_dir / "results.json").read_bytes()
    assert invoke(rerun, tmp_path / "out", tmp_path / "cache").exit_code == 0
    assert (run_dir / "results.json").read_bytes() == cold


@pytest.mark.integration
def test_results_json_is_identical_for_two_cold_runs(
    finished: tuple[Path, str], rerun: Path, tmp_path: Path
) -> None:
    run_dir, _ = finished
    assert invoke(rerun, tmp_path / "out", tmp_path / "cache").exit_code == 0
    assert (tmp_path / "out" / RUN_NAME / "results.json").read_bytes() == (
        run_dir / "results.json"
    ).read_bytes()


def test_results_floor_is_per_corpus_and_the_caveats_are_recorded(
    finished: tuple[Path, str],
) -> None:
    run_dir, _ = finished
    results = load_results(run_dir / "results.json")
    assert [c.value for c in results.floors] == ["wikitext2"]
    assert results.schema_version == 5
    assert results.reference_params == 1000
