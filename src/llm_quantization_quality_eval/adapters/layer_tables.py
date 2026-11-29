"""Per-layer tables: layers.md and layers.csv, built from the same LayerDiff."""

import csv
import io
import math
import re
from dataclasses import dataclass

from llm_quantization_quality_eval.adapters.analysis.layer_diff import (
    LOCAL,
    LOCAL_COS,
    PROPAGATED,
    PROPAGATED_COS,
    LayerDiff,
    top_modules,
)

__all__ = ["layers_csv", "render_layers"]

_TOP_ROWS = 10
_LAYER = re.compile(r"layers\.(\d+)\.")
_MIN_NMSE = 1e-20  # -200 dB: a zero error stays finite
_NOT_MEASURED = "-"
_CSV_HEAD = (
    "quant",
    "scope",
    "name",
    "layer",
    "local_rel_l2",
    "local_nmse_db",
    "propagated_rel_l2",
    "propagated_nmse_db",
    "local_cos",
    "propagated_cos",
    "swap_kl",
)


@dataclass(frozen=True)
class _LayerRow:
    layer: int
    local_nmse_db: float
    propagated_nmse_db: float
    swap_kl: float | None


def _db(nmse: float) -> float:
    return 10.0 * math.log10(max(nmse, _MIN_NMSE))


def _mean_nmse_db(stats: list[dict[str, float]], key: str) -> float:
    """NMSE of a decoder layer: the mean over its modules of the squared relative L2 error."""
    return _db(sum(s[key] ** 2 for s in stats) / len(stats))


def _layer_rows(diff: LayerDiff) -> list[_LayerRow]:
    by_layer: dict[int, list[dict[str, float]]] = {}
    for name, stats in diff.per_module.items():
        match = _LAYER.search(name)
        if match is not None:
            by_layer.setdefault(int(match.group(1)), []).append(stats)
    return [
        _LayerRow(
            layer,
            _mean_nmse_db(stats, LOCAL),
            _mean_nmse_db(stats, PROPAGATED),
            diff.swap_kl.get(layer),
        )
        for layer, stats in sorted(by_layer.items())
    ]


def _layer_table(diff: LayerDiff) -> list[str]:
    head = [
        "| layer | mean per-module local NMSE (dB) | mean per-module propagated NMSE (dB) | swap KL |",
        "| --- | --- | --- | --- |",
    ]
    rows = [
        f"| {r.layer} | {r.local_nmse_db:.1f} | {r.propagated_nmse_db:.1f} | "
        + (_NOT_MEASURED if r.swap_kl is None else f"{r.swap_kl:.3e}")
        + " |"
        for r in _layer_rows(diff)
    ]
    note = (
        []
        if diff.swap_kl
        else [
            "",
            "Layer-swap KL: not measured (the build's layers do not share the reference's tensors).",
        ]
    )
    return [*head, *rows, *note, ""]


def _worst_table(
    heading: str, stats: dict[str, dict[str, float]], with_propagated: bool
) -> list[str]:
    cols = "| module | local rel L2 | local NMSE (dB) |"
    cols += " propagated rel L2 | propagated NMSE (dB) |" if with_propagated else ""
    lines = [heading, "", cols, "|" + " --- |" * (5 if with_propagated else 3)]
    for name, local in top_modules(stats, LOCAL, _TOP_ROWS):
        row = f"| {name} | {local:.4f} | {_db(local**2):.1f} |"
        if with_propagated:
            propagated = stats[name][PROPAGATED]
            row += f" {propagated:.4f} | {_db(propagated**2):.1f} |"
        lines.append(row)
    return [*lines, ""]


def render_layers(diffs: dict[str, LayerDiff]) -> str:
    """layers.md: per quant, every decoder layer, then the worst modules and the worst Linears."""
    lines = [
        "# Per-layer error against the reference",
        "",
        "NMSE = ||h_quant - h_ref||^2 / ||h_ref||^2 in dB, lower is better. *Local* feeds the build"
        + " the reference's own input at every module, so it isolates that module's own error;"
        + " *propagated* runs the build freely, so errors from earlier layers pile up. A layer's"
        + " NMSE is the mean of its modules' per-module NMSE, not a block-output NMSE. *Swap KL* is the KL when only that layer comes from the"
        + " build.",
        "",
    ]
    for name, diff in diffs.items():
        lines += [f"## {name}", "", *_layer_table(diff)]
        lines += _worst_table(f"### Worst {_TOP_ROWS} modules", diff.per_module, True)
        if diff.per_linear:
            lines += _worst_table(f"### Worst {_TOP_ROWS} Linears", diff.per_linear, False)
    return "\n".join(lines)


def _cell(value: float | None, fmt: str) -> str:
    return "" if value is None else format(value, fmt)


def _module_row(quant: str, scope: str, name: str, stats: dict[str, float]) -> list[str]:
    match = _LAYER.search(name)
    local = stats[LOCAL]
    propagated = stats.get(PROPAGATED)
    return [
        quant,
        scope,
        name,
        "" if match is None else match.group(1),
        f"{local:.6g}",
        f"{_db(local**2):.2f}",
        _cell(propagated, ".6g"),
        "" if propagated is None else f"{_db(propagated**2):.2f}",
        _cell(stats.get(LOCAL_COS), ".6g"),
        _cell(stats.get(PROPAGATED_COS), ".6g"),
        "",
    ]


def layers_csv(diffs: dict[str, LayerDiff]) -> str:
    """layers.csv: one tidy table, a row per decoder layer, module and Linear of every quant."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(_CSV_HEAD)
    for quant, diff in diffs.items():
        for r in _layer_rows(diff):
            writer.writerow(
                [
                    quant,
                    "layer",
                    f"layers.{r.layer}",
                    r.layer,
                    "",
                    f"{r.local_nmse_db:.2f}",
                    "",
                    f"{r.propagated_nmse_db:.2f}",
                    "",
                    "",
                    _cell(r.swap_kl, ".6g"),
                ]
            )
        for name, stats in diff.per_module.items():
            writer.writerow(_module_row(quant, "module", name, stats))
        for name, stats in diff.per_linear.items():
            writer.writerow(_module_row(quant, "linear", name, stats))
    return out.getvalue()
