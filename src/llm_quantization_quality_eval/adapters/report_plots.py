"""Figures: mean KL per quant with 95% CIs and the noise floor, a per-layer line chart and layer x weight-type heatmaps."""

# matplotlib's pyplot API is Any-typed at this boundary; nothing else in the repo relaxes these.
# pyright: reportAny=false, reportUnusedCallResult=false

import copy
import re
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from llm_quantization_quality_eval.core.platform.errors import EmptyLayerDiff
from llm_quantization_quality_eval.core.results import Results
from llm_quantization_quality_eval.core.schema import CorpusName

__all__ = [
    "kl_bar_chart",
    "layer_line_chart",
    "layer_weight_grid",
    "nmse_db",
    "quant_heatmap",
]

_MODULE = re.compile(r"layers\.(\d+)\.(.+)")
_MIN_NMSE = 1e-20
_FLOOR_DB = -200.0  # the dB value of _MIN_NMSE: a zero error
_SCALE_PERCENTILES = (2.0, 98.0)  # the colour scale spans where the numbers usually are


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


_GROUPS = (
    ("GDN layers (linear attention)", "self_attn."),
    ("Full-attention layers", "linear_attn."),
)


def _gdn_layers(grids: dict[str, tuple[list[str], np.ndarray]]) -> list[int]:
    """Decoder layers that hold a `linear_attn.*` weight in any quant's measurement."""
    found: set[int] = set()
    for kinds, grid in grids.values():
        cols = [i for i, k in enumerate(kinds) if k.startswith("linear_attn.")]
        found.update(int(r) for r in np.flatnonzero(np.isfinite(grid[:, cols]).any(axis=1)))
    return sorted(found)


def _section(
    kinds: list[str], grid: np.ndarray, layers: list[int], drop_prefix: str
) -> tuple[list[str], np.ndarray]:
    """Weight types x the given layers, in dB; zero error is NaN so it is drawn grey."""
    cols = [i for i, k in enumerate(kinds) if not k.startswith(drop_prefix)]
    part = grid[np.ix_(layers, cols)]
    db = nmse_db(part)
    db[~np.isfinite(part) | (db <= _FLOOR_DB + 1.0)] = np.nan
    labels = [
        kinds[i].replace("linear_attn.", "attn.").replace("self_attn.", "attn.") for i in cols
    ]
    return labels, db.T


def quant_heatmap(grids: dict[str, tuple[list[str], np.ndarray]], path: Path) -> None:
    """One image, the quants side by side. A hybrid model gets two rows of panels: the GDN layers
    on top and the full-attention layers below, each with only its own layers on the x axis.

    Rows are weight types, columns are decoder layers, colour is NMSE in dB on one shared scale
    that spans where the values usually lie. Grey means the weight is not quantized (zero error).
    """
    n_layers = next(iter(grids.values()))[1].shape[0]
    gdn = _gdn_layers(grids)
    other = [i for i in range(n_layers) if i not in gdn]
    groups = [(t, d, ls) for (t, d), ls in zip(_GROUPS, (gdn, other), strict=True) if ls]
    sections = {
        (title, name): _section(kinds, grid, layers, drop)
        for title, drop, layers in groups
        for name, (kinds, grid) in grids.items()
    }
    values = np.concatenate([db.ravel() for _, db in sections.values()])
    low, high = (float(v) for v in np.nanpercentile(values, _SCALE_PERCENTILES))
    cmap = copy.copy(colormaps["inferno"])
    cmap.set_bad("lightgrey")
    n_quants = len(grids)
    fig = Figure(figsize=(4.4 * n_quants + 1.6, 3.6 * len(groups) + 0.8), layout="constrained")
    axes = fig.subplots(len(groups), n_quants, sharey="row", squeeze=False)
    for r, (title, _, layers) in enumerate(groups):
        for c, name in enumerate(grids):
            ax = axes[r][c]
            labels, db = sections[(title, name)]
            _ = ax.imshow(
                db, aspect="auto", vmin=low, vmax=high, cmap=cmap, interpolation="nearest"
            )
            ax.set_title(f"{name}: {title}", fontsize=9)
            ax.set_xticks(range(len(layers)), layers, fontsize=6, rotation=90)
            ax.set_xlabel("decoder layer number", fontsize=8)
            if c == 0:
                ax.set_yticks(range(len(labels)), labels, fontsize=7)
            else:
                ax.tick_params(labelleft=False)
    scale = ScalarMappable(norm=Normalize(vmin=low, vmax=high), cmap=cmap)
    fig.colorbar(scale, ax=axes, label="NMSE [dB]: higher = more error; grey = not quantized")
    fig.suptitle("Error of each weight type, one layer quantized at a time")
    fig.savefig(path, dpi=150)
