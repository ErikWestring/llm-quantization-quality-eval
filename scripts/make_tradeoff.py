"""Draw the README size-vs-KL figure from runs' results.json, one panel per run.

Each quant is one point: checkpoint size on x, mean KL against its own BF16 reference on y,
with the 95% CI and the reference noise floor. Sizes count the text model only, as the tables do.

Usage: python scripts/make_tradeoff.py docs/assets/tradeoff.png results/qwen3.5-4b results/gemma-4-e4b
"""

import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_hero import _PALETTES, _grid_log, _load

_GIB = 2**30
_BF16_BYTES_PER_PARAM = 2
_CORPUS = "wikitext2"
_LABEL_ROOM_GIB = 1.5  # a right-hand label needs about this much free x range on these axes
_WIDTH_IN, _HEIGHT_IN, _DPI = 7.5, 3.4, 160  # 1200 px wide, like the other README figures


def _label_left(size_gib: float, neighbours_gib: list[float]) -> bool:
    """Put a label left of its point when the next point (or the BF16 line) is too close on the right."""
    return any(0 < other - size_gib < _LABEL_ROOM_GIB for other in neighbours_gib)


def _panel(results: dict, ax, colors: list[str]) -> None:
    """One run: a point per quant, the BF16 size as a vertical line, the noise floor as a dash."""
    bf16_gib = results["reference_params"] * _BF16_BYTES_PER_PARAM / _GIB
    sized = [
        (c, e)
        for c, e in zip(itertools.cycle(colors), results["quants"], strict=False)
        if e["size_bytes"]
    ]
    sizes_gib = [e["size_bytes"] / _GIB for _, e in sized] + [bf16_gib]
    highs = [e["scores"][_CORPUS]["mean_kl"]["high"] for _, e in sized]
    for color, entry in sized:
        size_gib = entry["size_bytes"] / _GIB
        score = entry["scores"][_CORPUS]["mean_kl"]
        left = _label_left(size_gib, sizes_gib)
        ax.errorbar(
            [size_gib],
            [score["estimate"]],
            yerr=[[score["estimate"] - score["low"]], [score["high"] - score["estimate"]]],
            color=color,
            marker="D",
            markersize=7,
            capsize=4,
            zorder=3,
        )
        ax.annotate(
            f"{entry['quant']['name']}\n{size_gib:.2f} GiB",
            (size_gib, score["estimate"]),
            textcoords="offset points",
            xytext=(-10, 0) if left else (10, 0),
            ha="right" if left else "left",
            va="center",
            fontsize=7.5,
            color=color,
        )
    floor = results["floors"][_CORPUS]["estimate"]
    ax.axhline(floor, color="black", linestyle="--", linewidth=1.1, label="noise floor")
    ax.axvline(bf16_gib, color="grey", linestyle=":", linewidth=1.4, label="BF16 size")
    _grid_log(ax, 0.8)
    ax.set_xlim(0, bf16_gib * 1.08)
    ax.set_ylim(floor / 2, max(highs) * 2.5)
    ax.set_xlabel("checkpoint size, text model (GiB)", fontsize=8)
    ax.set_ylabel(f"mean KL vs BF16, {_CORPUS}", fontsize=8)
    ax.set_title(results["config"]["reference"]["repo_id"], fontsize=9, fontweight="bold")
    ax.tick_params(labelsize=7)


def main() -> None:
    """`make_tradeoff.py OUT.png RUN...`: one panel per run, side by side."""
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    runs = [_load(Path(a)) for a in sys.argv[2:]]
    with plt.style.context("seaborn-v0_8-whitegrid"):
        fig, axes = plt.subplots(
            1, len(runs), figsize=(_WIDTH_IN, _HEIGHT_IN), dpi=_DPI, squeeze=False
        )
        for ax, results in zip(axes[0], runs, strict=True):
            _panel(results, ax, _PALETTES["warm"])
        fig.suptitle("Smaller is not free: size against output drift (95% CI)", fontsize=10)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=7.5)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        out_path = Path(sys.argv[1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
