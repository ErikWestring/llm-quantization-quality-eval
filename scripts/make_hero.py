"""Draw the README hero figure from one or more runs' results.json, one row per run.

Usage: python scripts/make_hero.py docs/assets/hero.png results/qwen3.5-4b results/gemma-4-e4b
"""

import csv
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker


def _load(run_dir: Path) -> dict:
    path = run_dir / "results.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    return json.loads(path.read_text())


def _swap_kl(run_dir: Path) -> dict[str, dict[int, float]]:
    """Quant name -> {layer index: layer-swap KL}, read from the `layers.csv` the same run wrote."""
    path = run_dir / "layers.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    by_quant: dict[str, dict[int, float]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["scope"] == "layer" and row["swap_kl"]:
                by_quant.setdefault(row["quant"], {})[int(row["layer"])] = float(row["swap_kl"])
    return by_quant


_PALETTES = {
    "tab": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"],
    "ocean": ["#0b3c5d", "#328cc1", "#d9b310", "#1d2731"],
    "warm": ["#264653", "#e76f51", "#2a9d8f", "#e9c46a"],
    "bold": ["#006ba6", "#d1495b", "#edae49", "#00798c"],
    "mono": ["#222222", "#666666", "#999999", "#c0c0c0"],
    "okabe": ["#0072b2", "#e69f00", "#009e73", "#cc79a7"],
}
# (name, palette, marker, line width, style context, grid alpha)
_STYLES = [
    ("v1", "okabe", "o", 2.0, "seaborn-v0_8-whitegrid", 0.9),
    ("v2", "tab", "s", 2.0, "seaborn-v0_8-whitegrid", 0.9),
    ("v3", "warm", "D", 2.2, "seaborn-v0_8-whitegrid", 0.8),
    ("v4", "bold", "o", 2.4, "ggplot", 0.9),
    ("v5", "ocean", "^", 2.0, "seaborn-v0_8-whitegrid", 0.9),
    ("v6", "okabe", "o", 2.0, "seaborn-v0_8-darkgrid", 0.9),
    ("v7", "mono", "s", 1.8, "classic", 0.5),
    ("v8", "warm", "o", 2.4, "seaborn-v0_8-darkgrid", 0.9),
    ("v9", "bold", "D", 2.0, "fivethirtyeight", 0.9),
]


def _grid_log(ax, alpha: float) -> None:
    """A gridline at every decade and at 2x..9x between decades, labelled in plain numbers."""
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs=(2.0, 3.0, 5.0), numticks=20))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="y", which="minor", labelsize=8)
    ax.grid(True, which="major", axis="y", alpha=alpha, linewidth=1)
    ax.grid(True, which="minor", axis="y", alpha=alpha * 0.45, linewidth=0.6)


def _layers(
    swap: dict[str, dict[int, float]], ax, colors: list[str], width: float, alpha: float
) -> None:
    """Swap KL against decoder layer, one line per quant: higher means that layer hurts more.

    The x position is the layer index, so a layer without a measurement leaves a gap. A log axis
    cannot show 0, so a layer with KL exactly 0 is a triangle on the x axis."""
    note = ""
    for color, (name, by_layer) in zip(itertools.cycle(colors), swap.items(), strict=False):
        layers = sorted(by_layer)
        values = [by_layer[i] or float("nan") for i in layers]
        # the dot keeps a layer visible when both neighbours are gaps
        ax.plot(layers, values, color=color, linewidth=width, marker=".", label=name)
        zeros = [i for i in layers if by_layer[i] == 0]
        if zeros:
            on_axis = ax.get_xaxis_transform()
            ax.plot(zeros, [0.04] * len(zeros), "v", color=color, transform=on_axis)
            note = " (triangle: KL 0)"
    _grid_log(ax, alpha)
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("KL (log scale)")
    ax.set_title(f"Which layers hurt: KL when only that one layer is quantized{note}")
    ax.margins(x=0.01)


def _panel(results: dict, axes, colors: list[str], look: tuple[str, float, float]) -> None:
    marker, width, alpha = look
    ax_kl, ax_top1 = axes
    corpora = [c["name"] for c in results["config"]["corpora"]]
    for color, entry in zip(itertools.cycle(colors), results["quants"], strict=False):
        for ax, key in ((ax_kl, "mean_kl"), (ax_top1, "same_top_p")):
            scores = [entry["scores"][c][key] for c in corpora]
            est = [s["estimate"] for s in scores]
            err = [
                [s["estimate"] - s["low"] for s in scores],
                [s["high"] - s["estimate"] for s in scores],
            ]
            ax.errorbar(
                range(len(corpora)),
                est,
                yerr=err,
                color=color,
                marker=marker,
                linewidth=width,
                capsize=4,
                markersize=7,
                zorder=3,
                label=entry["quant"]["name"] if ax is ax_kl else None,
            )
    floors = [results["floors"][c]["estimate"] for c in corpora]
    ax_kl.plot(
        range(len(corpora)),
        floors,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="noise floor",
    )
    _grid_log(ax_kl, alpha)
    ax_kl.margins(y=0.2)
    ax_top1.margins(y=0.2)
    ax_top1.grid(True, alpha=alpha * 0.6)
    ax_kl.set_title("How far the output moved: mean KL vs BF16 (95% CI)")
    ax_top1.set_title("How often the top token is unchanged (95% CI)")
    ax_kl.set_ylabel(results["config"]["reference"]["repo_id"], fontweight="bold")
    for ax in axes:
        ax.set_xticks(range(len(corpora)), corpora)
        ax.set_xlim(-0.35, len(corpora) - 0.65)
    ax_kl.legend(frameon=False, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.1))


def _draw(
    runs: list[tuple[dict, dict[str, dict[int, float]]]], out_path: Path, style: tuple
) -> None:
    """Per run: KL and top-1 panels (lines join the corpora), then per-layer swap KL. Each quant
    is scored against its own reference, never ranked."""
    _, palette, marker, width, context, alpha = style
    colors = _PALETTES[palette]
    with plt.style.context(context):
        fig = plt.figure(figsize=(11, 7.4 * len(runs)), dpi=160)
        grid = fig.add_gridspec(2 * len(runs), 2, height_ratios=[3, 2.2] * len(runs))
        for row, (results, swap) in enumerate(runs):
            axes = (fig.add_subplot(grid[2 * row, 0]), fig.add_subplot(grid[2 * row, 1]))
            _panel(results, axes, colors, (marker, width, alpha))
            _layers(swap, fig.add_subplot(grid[2 * row + 1, :]), colors, width, alpha)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, pil_kwargs={"optimize": True})
        plt.close(fig)


def main() -> None:
    """`make_hero.py OUT.png RUN...` draws the chosen style; `--variants DIR RUN...` draws all nine."""
    variants = len(sys.argv) > 1 and sys.argv[1] == "--variants"
    if len(sys.argv) < (4 if variants else 3):
        raise SystemExit(__doc__)
    runs = [
        (_load(Path(a)), _swap_kl(Path(a))) for a in sys.argv[3:] if sys.argv[1] == "--variants"
    ] or [(_load(Path(a)), _swap_kl(Path(a))) for a in sys.argv[2:]]
    if sys.argv[1] == "--variants":
        for style in _STYLES:
            _draw(runs, Path(sys.argv[2]) / f"hero_{style[0]}.png", style)
        return
    _draw(runs, Path(sys.argv[1]), next(s for s in _STYLES if s[0] == "v3"))


if __name__ == "__main__":
    main()
