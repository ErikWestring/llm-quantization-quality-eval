"""FileReport, FAILED.md, INDEX.md, atomic writes and the dry-run plan text."""

import json
import os
from pathlib import Path

import pytest
from fakes import make_config

from llm_quantization_quality_eval.adapters.analysis.layer_diff import LOCAL, PROPAGATED, LayerDiff
from llm_quantization_quality_eval.adapters.platform.atomic_write import (
    drop_torn_tail,
    write_bytes_atomic,
)
from llm_quantization_quality_eval.adapters.report import (
    LAYER_OUTPUTS,
    FileReport,
    write_failed_report,
    write_index,
)
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.plan import render_plan
from llm_quantization_quality_eval.core.platform.errors import GatedModel
from llm_quantization_quality_eval.core.schema import KlMethod

from ._factory import ArmSpec, make_results, score


def _write(directory: Path) -> Path:
    return FileReport(directory).write(make_results([ArmSpec("q-a", score())]))


def _fail_replace_for(monkeypatch: pytest.MonkeyPatch, target_name: str) -> None:
    real = os.replace

    def replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst).name == target_name:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)


def test_write_returns_the_path_of_report_md(tmp_path: Path) -> None:
    assert _write(tmp_path / "run") == tmp_path / "run" / "report.md"


def test_write_creates_the_run_directory_and_the_standard_files(tmp_path: Path) -> None:
    _ = _write(tmp_path / "deep" / "run")
    names = sorted(p.name for p in (tmp_path / "deep" / "run").iterdir())
    assert names == ["env.json", "kl_wikitext2.png", "report.md", "results.json"]


def test_write_leaves_no_temp_files_behind(tmp_path: Path) -> None:
    _ = _write(tmp_path)
    assert list(tmp_path.glob("*.tmp")) == []


def test_results_json_round_trips_to_equal_results(tmp_path: Path) -> None:
    results = make_results([ArmSpec("q-a", score())], caveats=("c",))
    _ = FileReport(tmp_path).write(results)
    assert load_results(tmp_path / "results.json") == results


def test_results_json_is_indented_json_with_the_schema_version(tmp_path: Path) -> None:
    _ = _write(tmp_path)
    raw = (tmp_path / "results.json").read_text(encoding="utf-8")
    assert raw.startswith('{\n  "schema_version": 5,')
    assert json.loads(raw)["quants"][0]["quant"]["name"] == "q-a"


def test_env_json_holds_exactly_the_environment_record(tmp_path: Path) -> None:
    _ = _write(tmp_path)
    env = json.loads((tmp_path / "env.json").read_text(encoding="utf-8"))
    assert env["python"] == "3"
    assert env["gpu"] is None


def test_writing_twice_gives_byte_identical_files(tmp_path: Path) -> None:
    _ = _write(tmp_path)
    first = {p.name: p.read_bytes() for p in tmp_path.glob("*.json")}
    first["report.md"] = (tmp_path / "report.md").read_bytes()
    _ = _write(tmp_path)
    second = {p.name: p.read_bytes() for p in tmp_path.glob("*.json")}
    second["report.md"] = (tmp_path / "report.md").read_bytes()
    assert first == second


def test_a_failing_report_write_keeps_the_old_report_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _write(tmp_path)
    old = report.read_bytes()
    _fail_replace_for(monkeypatch, "report.md")
    with pytest.raises(OSError, match="disk full"):
        _ = FileReport(tmp_path).write(make_results([ArmSpec("q-changed", score())]))
    assert report.read_bytes() == old


def test_a_failing_report_write_removes_its_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _write(tmp_path)
    _fail_replace_for(monkeypatch, "report.md")
    with pytest.raises(OSError, match="disk full"):
        _ = FileReport(tmp_path).write(make_results([ArmSpec("q-changed", score())]))
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_failing_results_write_leaves_no_report_in_a_fresh_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_replace_for(monkeypatch, "results.json")
    with pytest.raises(OSError, match="disk full"):
        _ = _write(tmp_path)
    assert not (tmp_path / "report.md").exists()


def test_atomic_write_replaces_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "f.txt"
    _ = target.write_text("old", encoding="utf-8")
    _fail_replace_for(monkeypatch, "f.txt")
    with pytest.raises(OSError, match="disk full"):
        write_bytes_atomic(target, b"new")
    assert target.read_text(encoding="utf-8") == "old"


def test_drop_torn_tail_cuts_a_line_without_newline(tmp_path: Path) -> None:
    log = tmp_path / "run.jsonl"
    _ = log.write_bytes(b'{"a": 1}\n{"b"')
    drop_torn_tail(log)
    assert log.read_bytes() == b'{"a": 1}\n'


def test_drop_torn_tail_empties_a_file_that_is_one_torn_line(tmp_path: Path) -> None:
    log = tmp_path / "run.jsonl"
    _ = log.write_bytes(b'{"a"')
    drop_torn_tail(log)
    assert log.read_bytes() == b""


def test_drop_torn_tail_keeps_a_complete_file(tmp_path: Path) -> None:
    log = tmp_path / "run.jsonl"
    _ = log.write_bytes(b'{"a": 1}\n')
    drop_torn_tail(log)
    assert log.read_bytes() == b'{"a": 1}\n'


def test_drop_torn_tail_ignores_a_missing_file(tmp_path: Path) -> None:
    drop_torn_tail(tmp_path / "absent.jsonl")


def test_note_layers_skipped_names_the_error_class_and_message(tmp_path: Path) -> None:
    FileReport(tmp_path).note_layers_skipped(RuntimeError("CUDA out of memory"))
    text = (tmp_path / "layers.md").read_text(encoding="utf-8")
    assert text == (
        "# Layer views\n\nNot measured: RuntimeError: CUDA out of memory\n\n"
        "The comparison in report.md is complete; only the per-layer views are missing.\n"
    )


def test_write_with_layer_diffs_adds_layers_md_csv_and_both_figures(tmp_path: Path) -> None:
    stats = {LOCAL: 0.1, PROPAGATED: 0.2, "local_mean_cos": 0.9, "propagated_mean_cos": 0.8}
    modules = {"model.layers.0.mlp": stats, "model.layers.1.self_attn": stats}
    linears = {"model.layers.0.mlp.up": stats, "model.layers.1.self_attn.q": stats}
    diff = LayerDiff("p", "s", "b", modules, linears, {0: 0.1, 1: 0.2})
    _ = FileReport(tmp_path).write(make_results([ArmSpec("q-a", score())]), {"q-a": diff})
    for name in ("layers.md", "layers.csv", "layers.png", "heatmap.png"):
        assert (tmp_path / name).stat().st_size > 0, name


def test_write_without_layer_diffs_adds_no_layer_files(tmp_path: Path) -> None:
    _ = _write(tmp_path)
    assert not any(p.name.startswith(("layers", "heatmap")) for p in tmp_path.iterdir())


def test_index_lists_run_directories_with_a_report_sorted_by_name(tmp_path: Path) -> None:
    for name in ("b-run", "a-run"):
        (tmp_path / name).mkdir()
        _ = (tmp_path / name / "report.md").write_text("x", encoding="utf-8")
    (tmp_path / "no-report").mkdir()
    index = write_index(tmp_path)
    assert index == tmp_path / "INDEX.md"
    assert index.read_text(encoding="utf-8") == (
        "# Results\n\n- [a-run](a-run/report.md)\n- [b-run](b-run/report.md)\n"
    )


def _write_with_layers(directory: Path) -> None:
    stats = {LOCAL: 0.1, PROPAGATED: 0.2, "local_mean_cos": 0.9, "propagated_mean_cos": 0.8}
    modules = {"model.layers.0.mlp": stats}
    diff = LayerDiff("p", "s", "b", modules, {"model.layers.0.mlp.up": stats}, {0: 0.1})
    _ = FileReport(directory).write(make_results([ArmSpec("q-a", score())]), {"q-a": diff})


def test_clearing_layer_views_drops_every_old_layer_file(tmp_path: Path) -> None:
    _write_with_layers(tmp_path)
    FileReport(tmp_path).clear_layer_views()
    assert not [name for name in LAYER_OUTPUTS if (tmp_path / name).exists()]


def test_a_rewritten_report_keeps_the_layer_files_it_cannot_rebuild(tmp_path: Path) -> None:
    _write_with_layers(tmp_path)
    _ = _write(tmp_path)
    assert [name for name in LAYER_OUTPUTS if not (tmp_path / name).exists()] == []


def test_index_leaves_out_a_run_whose_latest_attempt_failed(tmp_path: Path) -> None:
    for name in ("good", "failed-rerun"):
        (tmp_path / name).mkdir()
        _ = (tmp_path / name / "report.md").write_text("x", encoding="utf-8")
    _ = write_failed_report(tmp_path / "failed-rerun", "failed-rerun", RuntimeError("boom"))
    assert write_index(tmp_path).read_text(encoding="utf-8") == (
        "# Results\n\n- [good](good/report.md)\n"
    )


def test_index_of_an_empty_root_is_just_the_heading(tmp_path: Path) -> None:
    assert write_index(tmp_path).read_text(encoding="utf-8") == "# Results\n\n"


def _raised(error: Exception) -> Exception:
    try:
        raise error
    except Exception as caught:
        return caught


def test_failed_report_names_the_run_the_error_and_the_traceback(tmp_path: Path) -> None:
    path = write_failed_report(tmp_path / "run", "my-run", _raised(GatedModel("org/x is gated")))
    text = path.read_text(encoding="utf-8")
    assert path == tmp_path / "run" / "FAILED.md"
    assert text.startswith("# my-run: FAILED\n")
    assert "Error: `GatedModel: org/x is gated`" in text
    assert "Traceback (most recent call last)" in text
    assert "in _raised" in text


def test_failed_report_creates_the_missing_run_directory(tmp_path: Path) -> None:
    path = write_failed_report(tmp_path / "a" / "b", "r", _raised(ValueError("v")))
    assert path.is_file()


def test_failed_report_warns_that_neighbouring_files_may_be_partial(tmp_path: Path) -> None:
    text = write_failed_report(tmp_path, "r", _raised(ValueError("v"))).read_text(encoding="utf-8")
    assert "Files next to this one may be partial." in text


def test_a_second_failure_replaces_the_first_failed_report(tmp_path: Path) -> None:
    _ = write_failed_report(tmp_path, "r", _raised(ValueError("first")))
    text = write_failed_report(tmp_path, "r", _raised(KeyError("second"))).read_text(
        encoding="utf-8"
    )
    assert "first" not in text
    assert "KeyError" in text


def test_plan_lists_reference_protocol_quants_and_corpora() -> None:
    plan = render_plan(make_config(("q-a", "q-b")))
    assert plan.splitlines() == [
        "run: fake",
        f"reference: org/ref@{'d' * 40}",
        "protocol: 360 tokens per corpus = 40 windows of 9, top-8, fp32, seed 5",
        "quants (2):",
        f"  q-a: org/q-a@{'d' * 40}",
        f"  q-b: org/q-b@{'d' * 40}",
        "corpora (1):",
        "  wikitext2: c / test",
        "dry run: nothing was loaded or written",
    ]


def test_plan_mentions_the_exact_check_only_when_enabled() -> None:
    base = make_config(("q",))
    exact = base.model_copy(
        update={"protocol": base.protocol.model_copy(update={"exact_windows": 3})}
    )
    assert "exact KL: full-vocabulary check on the first 3 windows" in render_plan(exact)
    assert "exact KL" not in render_plan(base)


def test_plan_states_the_full_kl_method_and_its_disk_cost() -> None:
    base = make_config(("q",))
    full = base.model_copy(
        update={"protocol": base.protocol.model_copy(update={"kl_method": KlMethod.FULL})}
    )
    assert "KL: full-vocabulary on every window" in render_plan(full)
    assert "64 GB per corpus" in render_plan(full)
    assert "full-vocabulary on every window" not in render_plan(base)


def test_plan_window_count_matches_the_windows_a_run_scores_when_stride_is_below_ctx() -> None:
    base = make_config(("q",))
    proto = base.protocol.model_copy(update={"ctx": 8, "stride": 4, "tokens": 400})
    # (400 - 8) // 4 + 1 = 99 windows are scored
    assert "= 99 windows of 8" in render_plan(base.model_copy(update={"protocol": proto}))
