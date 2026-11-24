"""Report writer: Results validates, the files land, the heatmap grid is parsed correctly."""

import csv
import dataclasses
import io
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from llm_quantization_quality_eval.adapters.analysis.layer_diff import (
    LOCAL,
    PROPAGATED,
    LayerDiff,
)
from llm_quantization_quality_eval.adapters.layer_tables import layers_csv, render_layers
from llm_quantization_quality_eval.adapters.report import (
    FileReport,
    _times_floor,
    render_markdown,
    write_index,
)
from llm_quantization_quality_eval.adapters.report_plots import (
    layer_weight_grid,
    nmse_db,
    quant_heatmap,
)
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.summary import headline, headline_of_run
from llm_quantization_quality_eval.core.platform.errors import EmptyLayerDiff, SchemaMismatch
from llm_quantization_quality_eval.core.results import (
    RESULTS_SCHEMA_VERSION,
    CorpusScore,
    ExactCheck,
    Interval,
    QuantResult,
    Results,
    results_json_schema,
)
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    Dtype,
    EnvInfo,
    EvalProtocol,
    ModelRef,
    QuantSpec,
    RunConfig,
)

_SHA = "a" * 40


def _iv(x: float) -> Interval:
    return Interval(estimate=x, low=x * 0.9, high=x * 1.1)


def _score(kl: float) -> CorpusScore:
    return CorpusScore(
        mean_kl=_iv(kl),
        median_kl=kl / 2,
        p99_kl=kl * 5,
        p999_kl=kl * 9,
        max_kl=kl * 20,
        same_top_p=_iv(0.9),
        delta_ppl=_iv(0.1),
        times_floor=kl / 0.001,
    )


def _results() -> Results:
    ref = ModelRef(repo_id="org/ref", revision=_SHA)
    quants = tuple(
        QuantSpec(name=n, model=ModelRef(repo_id=f"org/{n}", revision=_SHA)) for n in ("q4", "q8")
    )
    corpus = CorpusRef(
        repo_id="org/corpus", name=CorpusName.WIKITEXT2, config="c", split="test", revision=_SHA
    )
    config = RunConfig(
        name="demo",
        reference=ref,
        quants=quants,
        corpora=(corpus,),
        protocol=EvalProtocol(ctx=8, stride=4, tokens=160, top_k=4, dtype=Dtype.FP32, seed=1),
    )
    env = EnvInfo(
        git_sha=None,
        git_dirty=None,
        python="3.12",
        torch="2",
        transformers="5",
        cuda=None,
        gpu=None,
        driver=None,
    )
    scored = tuple(
        QuantResult(
            quant=q,
            size_bytes=2**30,
            scores={CorpusName.WIKITEXT2: _score(kl)},
            calibration_overlap=(),
        )
        for q, kl in zip(quants, (0.05, 0.01), strict=True)
    )
    return Results(
        schema_version=RESULTS_SCHEMA_VERSION,
        reference_params=2**31,
        config=config,
        env=env,
        floors={CorpusName.WIKITEXT2: _iv(0.001)},
        quants=scored,
        caveats=("tiny demo",),
    )


def _layer_diff() -> LayerDiff:
    stats = {
        f"model.layers.{i}.{kind}": {LOCAL: 0.1 * (i + 1), PROPAGATED: 0.2 * (i + 1)}
        for i in range(3)
        for kind in ("self_attn", "mlp")
    }
    linears = {
        f"model.layers.{i}.mlp.up_proj": {LOCAL: 0.1 * (i + 1), PROPAGATED: 0.2 * (i + 1)}
        for i in range(3)
    }
    return LayerDiff(
        probe_sha="p", source_sha="s", build_sha="b", per_module=stats, per_linear=linears
    )


def test_layers_report_lists_the_swap_kl_per_layer() -> None:
    diff = dataclasses.replace(_layer_diff(), swap_kl={0: 0.001, 1: 0.01})
    text = render_layers({"q4": diff})
    assert "| 0 | " in text
    assert "1.000e-03" in text
    assert "Layer-swap KL: not measured" not in text


def test_layers_report_says_when_swap_kl_was_not_measured() -> None:
    text = render_layers({"q4": _layer_diff()})
    assert "Layer-swap KL: not measured" in text
    assert "1.000e-03" not in text


def test_the_layer_table_gives_every_decoder_layer_its_nmse_in_db() -> None:
    text = render_layers({"q4": _layer_diff()})
    rows = [r for r in text.splitlines() if r[:3] in ("| 0", "| 1", "| 2") and "layers" not in r]
    assert len(rows) == 3
    # layer 0: both modules have local rel L2 0.1, so NMSE 0.01 = -20 dB
    assert rows[0].startswith("| 0 | -20.0 | -14.0 |")


def test_the_csv_has_a_row_per_layer_module_and_linear() -> None:
    diff = dataclasses.replace(
        _layer_diff(), per_linear={"model.layers.0.mlp.up_proj": {LOCAL: 0.3}}, swap_kl={0: 0.5}
    )
    rows = list(csv.DictReader(io.StringIO(layers_csv({"q4": diff}))))
    scopes = [r["scope"] for r in rows]
    assert scopes.count("layer") == 3
    assert scopes.count("module") == 6
    assert scopes.count("linear") == 1
    layer0 = next(r for r in rows if r["scope"] == "layer" and r["layer"] == "0")
    assert layer0["swap_kl"] == "0.5"
    assert float(layer0["local_nmse_db"]) == pytest.approx(-20.0)
    linear = next(r for r in rows if r["scope"] == "linear")
    assert float(linear["local_nmse_db"]) == pytest.approx(-10.46, abs=0.01)
    assert linear["propagated_rel_l2"] == ""


def test_a_zero_error_stays_finite_in_the_tables() -> None:
    diff = LayerDiff("p", "s", "b", {"model.layers.0.mlp": {LOCAL: 0.0, PROPAGATED: 0.0}}, {})
    assert "-200.0" in render_layers({"q": diff})
    assert "-200.00" in layers_csv({"q": diff})


def test_write_produces_every_file_and_round_trips(tmp_path: Path) -> None:
    results = _results()
    report = FileReport(tmp_path / "run").write(results, {"q4": _layer_diff(), "q8": _layer_diff()})
    text = report.read_text(encoding="utf-8")
    assert text.index("| q4 |") < text.index("| q8 |")
    assert "tuned for different goals" in text
    written = (
        "results.json",
        "kl_wikitext2.png",
        "layers.md",
        "layers.csv",
        "layers.png",
        "heatmap.png",
    )
    for name in written:
        assert (tmp_path / "run" / name).stat().st_size > 0, name
    assert load_results(tmp_path / "run" / "results.json") == results


def test_nmse_db_floors_a_zero_error_instead_of_minus_infinity() -> None:
    db = nmse_db(np.array([0.1, 0.0]))
    assert db[0] == pytest.approx(-20.0)  # rel L2 0.1 is NMSE 0.01 = -20 dB
    assert db[1] == pytest.approx(-200.0)


def test_heatmap_splits_gdn_and_full_attention_layers_into_two_rows(tmp_path: Path) -> None:
    kinds = ["linear_attn.in_proj_qkv", "mlp.up_proj", "self_attn.q_proj"]
    nan = np.nan
    grid = np.array(
        [[0.1, 0.2, nan], [0.1, 0.2, nan], [0.1, 0.2, nan], [nan, 0.3, 0.4]],
    )
    grids = {"a": (kinds, grid), "b": (kinds, grid * 2)}
    path = tmp_path / "heat.png"
    quant_heatmap(grids, path)
    assert path.stat().st_size > 0


def test_heatmap_of_a_model_without_gdn_layers_draws_one_row(tmp_path: Path) -> None:
    grids = {"a": (["mlp.up_proj"], np.array([[0.0], [0.1]]))}
    quant_heatmap(grids, tmp_path / "heat.png")
    assert (tmp_path / "heat.png").stat().st_size > 0


def test_floor_multiple_above_the_cap_is_shown_as_a_bound() -> None:
    assert _times_floor(1_908_986.9) == ">10,000x"
    assert _times_floor(3.04) == "3.0x"


def test_rows_say_whether_they_are_within_the_noise_floor(tmp_path: Path) -> None:
    text = FileReport(tmp_path / "run").write(_results()).read_text(encoding="utf-8")
    assert "vs floor" in text
    assert text.count("above noise") == 2  # KL 0.05 and 0.01 against a 0.001 floor
    assert "within noise" not in text


def test_the_headline_column_is_mean_kl_before_any_other_score() -> None:
    text = render_markdown(_results(), {CorpusName.WIKITEXT2: "kl.png"})
    header = next(line for line in text.splitlines() if line.startswith("| quant |"))
    columns = [c.strip() for c in header.strip("|").split("|")]
    assert columns[3].startswith("mean KL")
    assert "![mean KL](kl.png)" in text


def test_a_row_inside_the_floor_is_labelled_within_noise() -> None:
    results = _results()
    quiet = results.quants[0].model_copy(update={"scores": {CorpusName.WIKITEXT2: _score(0.0005)}})
    low = results.model_copy(update={"quants": (quiet, results.quants[1])})
    text = render_markdown(low, {CorpusName.WIKITEXT2: "kl.png"})
    assert text.count("within noise") == 1


def test_headline_has_one_line_per_quant_and_corpus_in_config_order() -> None:
    lines = headline(_results()).splitlines()
    assert [line.split(" on ")[0] for line in lines] == ["q4", "q8"]
    assert all("wikitext2: mean KL" in line and "x floor (above noise)" in line for line in lines)


def test_headline_marks_a_quant_inside_the_floor_as_within_noise() -> None:
    results = _results()
    quiet = results.quants[0].model_copy(update={"scores": {CorpusName.WIKITEXT2: _score(0.0005)}})
    low = results.model_copy(update={"quants": (quiet, results.quants[1])})
    first, second = headline(low).splitlines()
    assert "(within noise)" in first
    assert "(above noise)" in second


def test_headline_of_run_reads_the_results_written_next_to_the_report(tmp_path: Path) -> None:
    results = _results()
    report = FileReport(tmp_path / "run").write(results)
    assert headline_of_run(report.parent) == headline(results)


def test_headline_of_a_directory_without_results_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SchemaMismatch):
        _ = headline_of_run(tmp_path)


def test_index_lists_runs(tmp_path: Path) -> None:
    _ = FileReport(tmp_path / "a").write(_results())
    index = write_index(tmp_path)
    assert "[a](a/report.md)" in index.read_text(encoding="utf-8")


def test_results_must_follow_config_quant_order() -> None:
    results = _results()
    data = results.model_dump()
    data["quants"] = data["quants"][::-1]
    with pytest.raises(ValueError, match="do not follow"):
        _ = Results.model_validate(data)


def test_interval_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="not ordered"):
        _ = Interval(estimate=2.0, low=0.0, high=1.0)


def test_corrupt_results_file_raises_schema_mismatch(tmp_path: Path) -> None:
    bad = tmp_path / "results.json"
    _ = bad.write_text("{}", encoding="utf-8")
    with pytest.raises(SchemaMismatch, match=r"results.json"):
        _ = load_results(bad)


def test_grid_rows_are_layers_columns_are_weight_types() -> None:
    kinds, grid = layer_weight_grid(_layer_diff().per_module, LOCAL)
    assert kinds == ["mlp", "self_attn"]
    assert grid.shape == (3, 2)
    assert grid[2, 0] == pytest.approx(0.3)


def test_grid_without_layer_names_raises() -> None:
    with pytest.raises(EmptyLayerDiff):
        _ = layer_weight_grid({"lm_head": {LOCAL: 1.0}}, LOCAL)


def test_json_schema_lists_the_top_level_fields() -> None:
    assert {"quants", "floors"} <= set(cast(dict[str, object], results_json_schema()["properties"]))


def test_exact_section_prints_both_kls_and_their_gap() -> None:
    results = _results()
    first = results.quants[0]
    score = first.scores[CorpusName.WIKITEXT2]
    exact = ExactCheck(windows=4, full_kl=0.0624, topk_kl=0.0557)
    scored = score.model_copy(update={"exact": exact})
    first_with = first.model_copy(update={"scores": {CorpusName.WIKITEXT2: scored}})
    text = render_markdown(
        results.model_copy(update={"quants": (first_with, results.quants[1])}),
        {CorpusName.WIKITEXT2: "kl.png"},
    )
    assert "## Exact KL check" in text
    assert "| q4 | wikitext2 | 4 | 0.055700 | 0.062400 | 6.70e-03 |" in text


def test_report_without_exact_windows_has_no_exact_section() -> None:
    assert "## Exact KL check" not in render_markdown(_results(), {CorpusName.WIKITEXT2: "kl.png"})
