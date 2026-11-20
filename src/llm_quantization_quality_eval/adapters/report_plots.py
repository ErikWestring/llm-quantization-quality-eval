"""Figures: mean KL per quant with 95% CIs and the noise floor, a per-layer line chart and layer x weight-type heatmaps."""

# matplotlib's pyplot API is Any-typed at this boundary; nothing else in the repo relaxes these.
# pyright: reportAny=false, reportUnusedCallResult=false

import re
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from llm_quantization_quality_eval.core.platform.errors import EmptyLayerDiff
from llm_quantization_quality_eval.core.results import Results
from llm_quantization_quality_eval.core.schema import CorpusName

__all__ = [
    "kl_bar_chart",
    "layer_line_chart",
    "layer_weight_grid",
    "nmse_db",
    "quant_heatmaps",
]

_MODULE = re.compile(r"layers\.(\d+)\.(.+)")
_FILE_SAFE = re.compile(r"[^A-Za-z0-9._-]")
_MIN_NMSE = 1e-20  # -200 dB


def kl_bar_chart(results: Results, corpus: CorpusName, path: Path) -> None:
    """One bar per quant (input order), error bars = 95% CI, dashed line = noise floor."""
    names = [r.quant.name for r in results.quants]
    means = np.array([r.scores[corpus].mean_kl.estimate for r in results.quants])
    lows = np.array([r.scores[corpus].mean_kl.low for r in results.quants])
    highs = np.array([r.scores[corpus].mean_kl.high for r in results.quants])
    fig = Figure(figsize=(max(4.0, 1.2 * len(names)), 4))
    ax = fig.subplots()
    colors = [f"C{i}" for i in range(len(names))]  # one colour per quant, as in the hero figure
    ax.bar(names, means, yerr=np.vstack([means - lows, highs - means]), capsize=4, color=colors)
    ax.axhline(results.floors[corpus].estimate, color="k", linestyle="--", label="noise floor")
    ax.set_ylabel(f"mean KL(ref || quant), {corpus.value} [nats/token]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def layer_weight_grid(
    per_module: dict[str, dict[str, float]], stat: str
) -> tuple[list[str], np.ndarray]:
    """Rows = decoder layers, columns = weight types (the module path after `layers.N.`)."""
    cells: dict[tuple[int, str], float] = {}
    for name, stats in per_module.items():
        match = _MODULE.search(name)
        if match is not None:
            cells[(int(match.group(1)), match.group(2))] = stats[stat]
    if not cells:
        raise EmptyLayerDiff(f"no `layers.N.<module>` names among {len(per_module)} modules")
    layers = sorted({layer for layer, _ in cells})
    kinds = sorted({kind for _, kind in cells})
    grid = np.full((len(layers), len(kinds)), np.nan)
    for (layer, kind), value in cells.items():
        grid[layers.index(layer), kinds.index(kind)] = value
    return kinds, grid


def layer_line_chart(grids: dict[str, tuple[list[str], np.ndarray]], stat: str, path: Path) -> None:
    """One line per quant: the mean over weight types of `stat`, by decoder layer (gaps skipped)."""
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    for name, (_, grid) in grids.items():
        ax.plot(
            range(grid.shape[0]), np.nanmean(grid, axis=1), marker="o", markersize=3, label=name
        )
    ax.set_xlabel("decoder layer")
    ax.set_ylabel(stat)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def nmse_db(rel_l2: np.ndarray) -> np.ndarray:
    """Relative L2 error to NMSE in dB: 10 log10(rel_l2^2); a zero error is floored at -200 dB."""
    return 10.0 * np.log10(np.maximum(np.square(rel_l2), _MIN_NMSE))


def quant_heatmaps(
    grids: dict[str, tuple[list[str], np.ndarray]], directory: Path
) -> dict[str, Path]:
    """`heatmap_<quant>.png` per quant: layer x weight type, NMSE in dB, one scale for all quants."""
    db_grids = {name: (kinds, nmse_db(grid)) for name, (kinds, grid) in grids.items()}
    low = min(float(np.nanmin(grid)) for _, grid in db_grids.values())
    high = max(float(np.nanmax(grid)) for _, grid in db_grids.values())
    paths: dict[str, Path] = {}
    for name, (kinds, grid) in db_grids.items():
        fig = Figure(figsize=(5, 5))
        ax = fig.subplots()
        image = ax.imshow(grid, aspect="auto", vmin=low, vmax=high, cmap="viridis_r")
        ax.set_xticks(range(len(kinds)), kinds, rotation=90, fontsize=6)
        ax.set_ylabel("decoder layer")
        ax.set_title(f"{name}: isolated per-module NMSE")
        fig.colorbar(image, ax=ax, label="NMSE [dB]")
        paths[name] = directory / f"heatmap_{_FILE_SAFE.sub('_', name)}.png"
        fig.savefig(paths[name], dpi=150, bbox_inches="tight")
    return paths
