"""`qeval report`: byte-identical re-render, refusal of a damaged or foreign parquet, atomic writes."""

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeModels, make_config
from typer.testing import CliRunner

from llm_quantization_quality_eval.adapters.per_window_store import (
    WindowRow,
    read_per_window,
    write_per_window,
)
from llm_quantization_quality_eval.app.regenerate import regenerate_report
from llm_quantization_quality_eval.cli import main as cli
from llm_quantization_quality_eval.core.platform.errors import SchemaMismatch

from ._support import RUN_NAME, RunWorld, invoke, patch_ports

_RUNNER = CliRunner(env={"COLUMNS": "400", "NO_COLOR": "1"})
_PARQUET = "per_window.parquet"


@pytest.fixture(scope="module")
def pristine(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("regen")
    with pytest.MonkeyPatch.context() as monkeypatch:
        patch_ports(
            monkeypatch, RunWorld(make_config(("q-small", "q-big")), FakeModels()), root / "r.toml"
        )
        assert invoke(root / "r.toml", root / "out", root / "cache").exit_code == 0
    return root / "out" / RUN_NAME


@pytest.fixture
def run_dir(pristine: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(pristine, tmp_path / "run"))


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir()) if p.is_file()}


def _rewrite_parquet(run_dir: Path, edit: "dict[tuple[str, str], WindowRow] | None" = None) -> None:
    blocks = read_per_window(run_dir / _PARQUET)
    for key, row in (edit or {}).items():
        blocks[key] = row
    write_per_window(run_dir / _PARQUET, list(blocks.values()))


@pytest.mark.integration
def test_regenerated_report_md_is_byte_identical(run_dir: Path) -> None:
    before = (run_dir / "report.md").read_bytes()
    _ = regenerate_report(run_dir)
    assert (run_dir / "report.md").read_bytes() == before


def test_regenerated_results_and_env_json_are_byte_identical(run_dir: Path) -> None:
    before = _snapshot(run_dir)
    _ = regenerate_report(run_dir)
    after = _snapshot(run_dir)
    assert after["results.json"] == before["results.json"]
    assert after["env.json"] == before["env.json"]


def test_regenerate_leaves_the_parquet_and_event_log_alone(run_dir: Path) -> None:
    before = _snapshot(run_dir)
    _ = regenerate_report(run_dir)
    after = _snapshot(run_dir)
    assert after[_PARQUET] == before[_PARQUET]
    assert after["run.jsonl"] == before["run.jsonl"]


def test_regenerate_returns_the_report_path(run_dir: Path) -> None:
    assert regenerate_report(run_dir) == run_dir / "report.md"


def test_regenerate_rebuilds_a_deleted_report_and_plot(run_dir: Path) -> None:
    want = (run_dir / "report.md").read_bytes()
    (run_dir / "report.md").unlink()
    (run_dir / "kl_wikitext2.png").unlink()
    _ = regenerate_report(run_dir)
    assert (run_dir / "report.md").read_bytes() == want
    assert (run_dir / "kl_wikitext2.png").stat().st_size > 0


def test_cli_report_prints_the_path_and_the_headline_and_exits_zero(run_dir: Path) -> None:
    result = _RUNNER.invoke(cli.app, ["report", str(run_dir)])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    at = lines.index(str(run_dir / "report.md"))
    assert [line.split(" on ")[0] for line in lines[at + 1 :]] == ["q-small", "q-big"]


def test_an_edited_caveat_in_results_json_shows_in_the_regenerated_report(run_dir: Path) -> None:
    raw = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    raw["caveats"] = ["added by hand"]
    _ = (run_dir / "results.json").write_text(json.dumps(raw), encoding="utf-8")
    _ = regenerate_report(run_dir)
    assert "- added by hand" in (run_dir / "report.md").read_text(encoding="utf-8")


def test_a_missing_parquet_is_refused_and_named(run_dir: Path) -> None:
    (run_dir / _PARQUET).unlink()
    with pytest.raises(SchemaMismatch, match=_PARQUET):
        _ = regenerate_report(run_dir)


def test_a_garbage_parquet_is_refused_and_named(run_dir: Path) -> None:
    _ = (run_dir / _PARQUET).write_bytes(b"this is not parquet")
    with pytest.raises(SchemaMismatch, match=_PARQUET):
        _ = regenerate_report(run_dir)


def test_a_truncated_parquet_is_refused(run_dir: Path) -> None:
    data = (run_dir / _PARQUET).read_bytes()
    _ = (run_dir / _PARQUET).write_bytes(data[: len(data) // 2])
    with pytest.raises(SchemaMismatch, match=_PARQUET):
        _ = regenerate_report(run_dir)


def test_a_parquet_with_other_columns_is_refused_with_both_column_lists(run_dir: Path) -> None:

    pq.write_table(pa.table({"a": [1], "b": [2]}), run_dir / _PARQUET)
    with pytest.raises(SchemaMismatch, match=r"columns \['a', 'b'\], expected \['arm', 'corpus'"):
        _ = regenerate_report(run_dir)


def test_a_parquet_missing_a_quant_is_refused_naming_the_arm_and_corpus(run_dir: Path) -> None:
    blocks = read_per_window(run_dir / _PARQUET)
    del blocks[("q-big", "wikitext2")]
    write_per_window(run_dir / _PARQUET, list(blocks.values()))
    with pytest.raises(SchemaMismatch, match="has no rows for q-big/wikitext2"):
        _ = regenerate_report(run_dir)


def test_a_parquet_from_another_run_is_refused_with_both_mean_kls(run_dir: Path) -> None:
    row = read_per_window(run_dir / _PARQUET)[("q-small", "wikitext2")]
    other = WindowRow("q-small", "wikitext2", row.kl * 2.0, row.top1, row.nll)
    _rewrite_parquet(run_dir, {("q-small", "wikitext2"): other})
    with pytest.raises(
        SchemaMismatch, match=r"q-small/wikitext2 mean KL .* but results\.json says"
    ):
        _ = regenerate_report(run_dir)


def test_a_one_ppm_drift_in_the_mean_kl_is_tolerated(run_dir: Path) -> None:
    row = read_per_window(run_dir / _PARQUET)[("q-small", "wikitext2")]
    drifted = WindowRow("q-small", "wikitext2", row.kl * (1 + 1e-8), row.top1, row.nll)
    _rewrite_parquet(run_dir, {("q-small", "wikitext2"): drifted})
    _ = regenerate_report(run_dir)


def test_a_ten_percent_drift_in_the_mean_kl_is_refused(run_dir: Path) -> None:
    row = read_per_window(run_dir / _PARQUET)[("q-small", "wikitext2")]
    drifted = WindowRow("q-small", "wikitext2", row.kl * 1.1, row.top1, row.nll)
    _rewrite_parquet(run_dir, {("q-small", "wikitext2"): drifted})
    with pytest.raises(SchemaMismatch, match="mean KL"):
        _ = regenerate_report(run_dir)


@pytest.mark.parametrize("damage", ["parquet-missing", "parquet-garbage", "results-garbage"])
def test_a_refused_regeneration_changes_no_file(run_dir: Path, damage: str) -> None:
    if damage == "parquet-missing":
        (run_dir / _PARQUET).unlink()
    elif damage == "parquet-garbage":
        _ = (run_dir / _PARQUET).write_bytes(b"junk")
    else:
        _ = (run_dir / "results.json").write_text("{not json", encoding="utf-8")
    before = _snapshot(run_dir)
    with pytest.raises(SchemaMismatch):
        _ = regenerate_report(run_dir)
    assert _snapshot(run_dir) == before


def test_a_missing_results_json_is_refused_and_named(run_dir: Path) -> None:
    (run_dir / "results.json").unlink()
    with pytest.raises(SchemaMismatch, match=r"results\.json"):
        _ = regenerate_report(run_dir)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda raw: raw.pop("quants"),
        lambda raw: raw.update(schema_version="four"),
        lambda raw: raw.update(unexpected=1),
        lambda raw: raw["floors"]["wikitext2"].update(low=9.0),
    ],
    ids=["missing-quants", "bad-version-type", "extra-key", "unordered-interval"],
)
@pytest.mark.integration
def test_a_results_json_that_breaks_the_schema_is_refused(
    run_dir: Path, corrupt: Callable[[dict[str, object]], object]
) -> None:
    raw = cast(
        dict[str, object], json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    )
    _ = corrupt(raw)
    _ = (run_dir / "results.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SchemaMismatch, match=r"results\.json"):
        _ = regenerate_report(run_dir)


def test_cli_report_with_a_damaged_parquet_exits_1_naming_it_without_a_traceback(
    run_dir: Path,
) -> None:
    _ = (run_dir / _PARQUET).write_bytes(b"junk")
    result = _RUNNER.invoke(cli.app, ["report", str(run_dir)])
    assert result.exit_code == 1
    assert result.output.startswith(f"error: {run_dir / _PARQUET}")
    assert "Traceback" not in result.output


def test_a_failed_report_write_keeps_the_old_report_whole(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = (run_dir / "report.md").read_bytes()
    raw = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    raw["caveats"] = ["would change the report"]
    _ = (run_dir / "results.json").write_text(json.dumps(raw), encoding="utf-8")
    real = os.replace

    def replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst).name == "report.md":
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="disk full"):
        _ = regenerate_report(run_dir)
    assert (run_dir / "report.md").read_bytes() == before
    assert list(run_dir.glob("*.tmp")) == []


def test_numpy_per_window_values_survive_the_parquet_round_trip_exactly(tmp_path: Path) -> None:
    kl = np.array([0.1, 0.2, 1e-12])
    write_per_window(tmp_path / _PARQUET, [WindowRow("a", "c", kl, kl / 2, kl * 3)])
    row = read_per_window(tmp_path / _PARQUET)[("a", "c")]
    assert row.kl.tolist() == kl.tolist()
    assert row.nll.tolist() == (kl * 3).tolist()
