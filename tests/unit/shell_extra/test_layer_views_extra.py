"""Layer views: NMSE dB sign convention, one swap-KL row per layer, GDN and full-attention separated."""

import csv
import io
import re
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from llm_quantization_quality_eval.adapters.analysis.layer_diff import (
    LOCAL,
    LOCAL_COS,
    PROPAGATED,
    PROPAGATED_COS,
    LayerDiff,
    check_fresh,
    top_modules,
)
from llm_quantization_quality_eval.adapters.layer_tables import layers_csv, render_layers
from llm_quantization_quality_eval.adapters.report_plots import (
    layer_weight_grid,
    nmse_db,
    quant_heatmap,
)
from llm_quantization_quality_eval.core.platform.errors import EmptyLayerDiff, StaleMeasurement


def _stats(local: float, propagated: float | None = None) -> dict[str, float]:
    prop = local if propagated is None else propagated
    return {LOCAL: local, PROPAGATED: prop, LOCAL_COS: 0.99, PROPAGATED_COS: 0.98}


def _diff(
    per_module: dict[str, dict[str, float]],
    swap_kl: dict[int, float] | None = None,
    per_linear: dict[str, dict[str, float]] | None = None,
) -> LayerDiff:
    return LayerDiff("p", "s", "b", per_module, per_linear or {}, swap_kl or {})


def _layer_rows(markdown: str) -> list[list[str]]:
    rows = re.findall(r"^\| (\d+) \| (.*) \|$", markdown, re.M)
    return [[layer, *[c.strip() for c in rest.split("|")]] for layer, rest in rows]


@pytest.mark.parametrize(
    ("rel_l2", "expected_db"),
    [(1.0, 0.0), (0.1, -20.0), (0.01, -40.0), (10.0, 20.0), (0.0, -200.0)],
)
def test_nmse_db_is_ten_log10_of_the_squared_relative_error(
    rel_l2: float, expected_db: float
) -> None:
    assert nmse_db(np.array([rel_l2]))[0] == pytest.approx(expected_db)


def test_a_smaller_error_gives_a_more_negative_db_value() -> None:
    db = nmse_db(np.array([0.5, 0.05, 0.005]))
    assert db[0] > db[1] > db[2]


def test_a_layer_row_shows_minus_twenty_db_for_a_ten_percent_error() -> None:
    md = render_layers({"q": _diff({"model.layers.0.mlp": _stats(0.1, 0.1)})})
    assert _layer_rows(md)[0] == ["0", "-20.0", "-20.0", "-"]


def test_a_layer_row_averages_the_squared_error_of_its_modules_before_the_log() -> None:
    per_module = {"model.layers.0.mlp": _stats(0.1), "model.layers.0.self_attn": _stats(0.01)}
    md = render_layers({"q": _diff(per_module)})
    # mean(1e-2, 1e-4) = 5.05e-3 -> -22.97 dB, not the mean of -20 and -40
    assert _layer_rows(md)[0][1] == "-23.0"


def test_a_zero_error_layer_prints_minus_two_hundred_db() -> None:
    md = render_layers({"q": _diff({"model.layers.0.mlp": _stats(0.0)})})
    assert _layer_rows(md)[0][1] == "-200.0"


def test_local_and_propagated_columns_are_separate() -> None:
    md = render_layers({"q": _diff({"model.layers.0.mlp": _stats(0.1, 1.0)})})
    assert _layer_rows(md)[0][1:3] == ["-20.0", "0.0"]


def test_every_layer_appears_exactly_once_in_the_layer_table() -> None:
    per_module = {
        f"model.layers.{i}.{kind}": _stats(0.1) for i in (2, 0, 1) for kind in ("mlp", "self_attn")
    }
    md = render_layers({"q": _diff(per_module)})
    assert [r[0] for r in _layer_rows(md)] == ["0", "1", "2"]


def test_layers_are_sorted_numerically_not_as_text() -> None:
    per_module = {f"model.layers.{i}.mlp": _stats(0.1) for i in (10, 2, 1)}
    assert [r[0] for r in _layer_rows(render_layers({"q": _diff(per_module)}))] == ["1", "2", "10"]


def test_swap_kl_is_printed_per_layer_in_scientific_notation() -> None:
    per_module = {f"model.layers.{i}.mlp": _stats(0.1) for i in range(3)}
    md = render_layers({"q": _diff(per_module, swap_kl={0: 0.00123, 1: 0.5, 2: 1e-7})})
    assert [r[3] for r in _layer_rows(md)] == ["1.230e-03", "5.000e-01", "1.000e-07"]


def test_a_layer_without_a_swap_value_shows_a_dash() -> None:
    per_module = {f"model.layers.{i}.mlp": _stats(0.1) for i in range(2)}
    md = render_layers({"q": _diff(per_module, swap_kl={1: 0.2})})
    assert [r[3] for r in _layer_rows(md)] == ["-", "2.000e-01"]


def test_no_swap_values_at_all_adds_the_not_measured_note() -> None:
    md = render_layers({"q": _diff({"model.layers.0.mlp": _stats(0.1)})})
    assert "Layer-swap KL: not measured" in md


def test_a_measured_swap_table_has_no_not_measured_note() -> None:
    md = render_layers({"q": _diff({"model.layers.0.mlp": _stats(0.1)}, swap_kl={0: 0.1})})
    assert "not measured" not in md


def test_modules_outside_a_decoder_layer_are_not_layer_rows() -> None:
    per_module = {"model.layers.0.mlp": _stats(0.1), "lm_head": _stats(0.9)}
    assert [r[0] for r in _layer_rows(render_layers({"q": _diff(per_module)}))] == ["0"]


def test_each_quant_gets_its_own_section_in_input_order() -> None:
    d = _diff({"model.layers.0.mlp": _stats(0.1)})
    md = render_layers({"zeta": d, "alpha": d})
    assert md.index("## zeta") < md.index("## alpha")


def test_layer_table_header_names_the_unit() -> None:
    md = render_layers({"q": _diff({"model.layers.0.mlp": _stats(0.1)})})
    assert (
        "| layer | mean per-module local NMSE (dB) | mean per-module propagated NMSE (dB) | swap KL |"
        in md
    )


def test_worst_modules_are_sorted_by_local_error_descending_and_capped_at_ten() -> None:
    per_module = {f"model.layers.{i}.mlp": _stats(0.01 * (i + 1)) for i in range(12)}
    md = render_layers({"q": _diff(per_module)})
    section = md.split("### Worst 10 modules")[1]
    names = re.findall(r"^\| (model\.layers\.\d+\.mlp) \|", section, re.M)
    assert names == [f"model.layers.{i}.mlp" for i in range(11, 1, -1)]


def test_worst_modules_row_prints_four_decimal_error_and_its_db() -> None:
    md = render_layers({"q": _diff({"model.layers.0.mlp": _stats(0.1, 0.5)})})
    assert "| model.layers.0.mlp | 0.1000 | -20.0 | 0.5000 | -6.0 |" in md


def test_linear_table_is_omitted_without_per_linear_data() -> None:
    assert "Worst 10 Linears" not in render_layers(
        {"q": _diff({"model.layers.0.mlp": _stats(0.1)})}
    )


def test_linear_table_has_no_propagated_columns() -> None:
    d = _diff(
        {"model.layers.0.mlp": _stats(0.1)}, per_linear={"model.layers.0.mlp.up": {LOCAL: 0.2}}
    )
    section = render_layers({"q": d}).split("### Worst 10 Linears")[1]
    assert "| model.layers.0.mlp.up | 0.2000 | -14.0 |" in section
    assert "propagated" not in section


def test_csv_has_a_fixed_header_and_one_layer_row_per_layer() -> None:
    per_module = {f"model.layers.{i}.mlp": _stats(0.1) for i in range(3)}
    rows = list(csv.reader(io.StringIO(layers_csv({"q": _diff(per_module, swap_kl={1: 0.25})}))))
    assert rows[0][:6] == ["quant", "scope", "name", "layer", "local_rel_l2", "local_nmse_db"]
    layer_rows = [r for r in rows if r[1] == "layer"]
    assert [r[3] for r in layer_rows] == ["0", "1", "2"]
    assert [r[10] for r in layer_rows] == ["", "0.25", ""]


def test_csv_layer_rows_carry_the_same_db_as_the_markdown_table() -> None:
    d = _diff({"model.layers.0.mlp": _stats(0.1, 1.0)})
    row = next(r for r in csv.reader(io.StringIO(layers_csv({"q": d}))) if r[1] == "layer")
    assert (row[5], row[7]) == ("-20.00", "0.00")


def test_csv_module_rows_name_gdn_and_full_attention_blocks_apart() -> None:
    per_module = {
        "model.layers.0.linear_attn": _stats(0.1),
        "model.layers.1.self_attn": _stats(0.2),
    }
    rows = [
        r for r in csv.reader(io.StringIO(layers_csv({"q": _diff(per_module)}))) if r[1] == "module"
    ]
    assert [(r[2], r[3]) for r in rows] == [
        ("model.layers.0.linear_attn", "0"),
        ("model.layers.1.self_attn", "1"),
    ]


def test_layer_weight_grid_has_one_row_per_layer_and_a_nan_for_absent_weights() -> None:
    per_module = {
        "model.layers.0.linear_attn.in_proj": {LOCAL: 0.1},
        "model.layers.1.self_attn.q_proj": {LOCAL: 0.2},
    }
    kinds, grid = layer_weight_grid(per_module, LOCAL)
    assert kinds == ["linear_attn.in_proj", "self_attn.q_proj"]
    assert grid.shape == (2, 2)
    assert grid[0, 0] == 0.1
    assert np.isnan(grid[0, 1])
    assert np.isnan(grid[1, 0])
    assert grid[1, 1] == 0.2


def test_layer_weight_grid_refuses_names_without_a_layer_index() -> None:
    with pytest.raises(EmptyLayerDiff, match=r"no `layers.N.<module>` names among 1 modules"):
        _ = layer_weight_grid({"lm_head": {LOCAL: 0.1}}, LOCAL)


def _captured_heatmap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Figure:
    per_linear = {}
    for layer in range(4):
        kind = "self_attn.q_proj" if layer == 3 else "linear_attn.in_proj"
        per_linear[f"model.layers.{layer}.{kind}"] = {LOCAL: 0.1 * (layer + 1)}
        per_linear[f"model.layers.{layer}.mlp.up_proj"] = {LOCAL: 0.05 * (layer + 1)}
    grids = {"q": layer_weight_grid(per_linear, LOCAL)}
    seen: list[Figure] = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *_a, **_k: seen.append(self))
    quant_heatmap(grids, tmp_path / "h.png")
    return seen[0]


def test_heatmap_has_a_gdn_row_and_a_full_attention_row_of_panels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fig = _captured_heatmap(monkeypatch, tmp_path)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == ["q: GDN layers (linear attention)", "q: Full-attention layers"]


def test_heatmap_puts_only_the_gdn_layers_on_the_gdn_panel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gdn, full = (ax for ax in _captured_heatmap(monkeypatch, tmp_path).axes if ax.get_title())
    assert [t.get_text() for t in gdn.get_xticklabels()] == ["0", "1", "2"]
    assert [t.get_text() for t in full.get_xticklabels()] == ["3"]


def test_heatmap_row_labels_use_the_shared_attn_name_per_panel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gdn, full = (ax for ax in _captured_heatmap(monkeypatch, tmp_path).axes if ax.get_title())
    assert [t.get_text() for t in gdn.get_yticklabels()] == ["attn.in_proj", "mlp.up_proj"]
    assert [t.get_text() for t in full.get_yticklabels()] == ["mlp.up_proj", "attn.q_proj"]


def test_a_model_without_gdn_layers_gets_one_panel_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    per_linear = {f"model.layers.{i}.self_attn.q_proj": {LOCAL: 0.1 * (i + 1)} for i in range(3)}
    per_linear |= {f"model.layers.{i}.mlp.up_proj": {LOCAL: 0.2 * (i + 1)} for i in range(3)}
    seen: list[Figure] = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *_a, **_k: seen.append(self))
    quant_heatmap({"q": layer_weight_grid(per_linear, LOCAL)}, tmp_path / "h.png")
    assert [ax.get_title() for ax in seen[0].axes if ax.get_title()] == ["q: Full-attention layers"]


def test_top_modules_returns_the_n_largest_in_descending_order() -> None:
    stats = {"a": {LOCAL: 0.1}, "b": {LOCAL: 0.3}, "c": {LOCAL: 0.2}}
    assert top_modules(stats, LOCAL, 2) == [("b", 0.3), ("c", 0.2)]


@pytest.mark.parametrize(
    ("probe", "source", "build"), [("x", "s", "b"), ("p", "x", "b"), ("p", "s", "x")]
)
def test_a_layer_diff_taken_on_another_probe_source_or_build_is_stale(
    probe: str, source: str, build: str
) -> None:
    with pytest.raises(StaleMeasurement, match="layer diff taken on"):
        check_fresh(_diff({}), probe, source, build)


def test_a_layer_diff_taken_on_the_same_probe_source_and_build_is_fresh() -> None:
    check_fresh(_diff({}), "p", "s", "b")
