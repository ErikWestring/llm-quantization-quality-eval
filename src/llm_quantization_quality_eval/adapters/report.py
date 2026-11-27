"""Report writer: results.json, report.md, per-quant layer views and a results/INDEX.md."""

import logging
import traceback
from pathlib import Path
from typing import Final

from llm_quantization_quality_eval.adapters.analysis.layer_diff import LOCAL, LayerDiff
from llm_quantization_quality_eval.adapters.layer_tables import layers_csv, render_layers
from llm_quantization_quality_eval.adapters.platform.atomic_write import write_bytes_atomic
from llm_quantization_quality_eval.adapters.report_plots import (
    kl_bar_chart,
    layer_line_chart,
    layer_weight_grid,
    quant_heatmap,
)
from llm_quantization_quality_eval.core.results import (
    CorpusScore,
    Interval,
    QuantResult,
    Results,
)
from llm_quantization_quality_eval.core.schema import CorpusName
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import CONFIDENCE, RESAMPLES

__all__ = [
    "LAYERS_CSV",
    "LAYER_OUTPUTS",
    "FileReport",
    "noise_label",
    "write_failed_report",
    "write_index",
]

_LOG = logging.getLogger(__name__)
LAYERS_CSV: Final = "layers.csv"
# every file the per-layer views write; layers.md alone also records why they were skipped
LAYER_OUTPUTS: Final = ("layers.md", LAYERS_CSV, "layers.png", "heatmap.png")
_DISCLAIMER = (
    "Quants are tuned for different goals (size, speed, calibration data); a lower KL does not "
    "make one better for your use. Values within the noise floor are not distinguishable."
)

_LAYERS_SKIPPED = "The comparison in report.md is complete; only the per-layer views are missing."


def atomic_write_text(path: Path, text: str) -> None:
    write_bytes_atomic(path, text.encode("utf-8"))


def _ci(value: Interval, fmt: str = ".4f") -> str:
    return f"{value.estimate:{fmt}} [{value.low:{fmt}}, {value.high:{fmt}}]"


_FLOOR_MULTIPLE_CAP = 10_000.0  # beyond this the floor is at the measurement resolution


def _times_floor(multiple: float) -> str:
    """A floor multiple; above the cap the floor is below resolution, so only a bound is true."""
    if multiple > _FLOOR_MULTIPLE_CAP:
        return f">{_FLOOR_MULTIPLE_CAP:,.0f}x"
    return f"{multiple:.1f}x"


def noise_label(score: CorpusScore, floor: Interval) -> str:
    return "within noise" if score.mean_kl.low <= floor.high else "above noise"


def bits_per_weight(size_bytes: int, reference_params: int) -> float:
    """Effective bits per weight: file bytes over the model's weight count, scales and 16-bit tensors included."""
    return 8 * size_bytes / reference_params


def _headline_row(
    result: QuantResult, corpus: CorpusName, floor: Interval, reference_params: int
) -> str:
    score = result.scores[corpus]
    size = bpw = "n/a"
    if result.size_bytes is not None:
        size = f"{result.size_bytes / 2**30:.2f}"
        bpw = f"{bits_per_weight(result.size_bytes, reference_params):.2f}"
    return (
        f"| {result.quant.name} | {size} | "
        + f"{bpw} | {_ci(score.mean_kl)} | "
        + f"{_times_floor(score.times_floor)} | {noise_label(score, floor)} | "
        + f"{_ci(score.same_top_p, '.3f')} |"
    )


def _detail_row(result: QuantResult, corpus: CorpusName) -> str:
    score = result.scores[corpus]
    calibrated = ", ".join(c.value for c in result.calibration_overlap) or "-"
    return (
        f"| {result.quant.name} | {score.median_kl:.4f} | {score.p99_kl:.4f} | "
        + f"{score.p999_kl:.4f} | {score.max_kl:.4f} | {_ci(score.delta_ppl, '.3f')} | {calibrated} |"
    )


def _table(results: Results, corpus: CorpusName) -> list[str]:
    """A short headline table, then the tail of the KL distribution and perplexity under it."""
    head = (
        "| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor"
        + " | same top-1 [95% CI] |"
    )
    detail = (
        "| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI]"
        + " | calibrated on eval data |"
    )
    return [
        f"## {corpus.value}",
        "",
        head,
        "|" + " --- |" * 7,
        *(
            _headline_row(r, corpus, results.floors[corpus], results.reference_params)
            for r in results.quants
        ),
        "",
        "Tail of the KL distribution and perplexity:",
        "",
        detail,
        "|" + " --- |" * 7,
        *(_detail_row(r, corpus) for r in results.quants),
    ]


def _exact_section(results: Results) -> list[str]:
    """Top-k vs exact KL on the windows that had a full-vocabulary reference trace; empty when none did."""
    rows = [
        f"| {r.quant.name} | {corpus.value} | {s.exact.windows} | {s.exact.topk_kl:.6f}"
        + f" | {s.exact.full_kl:.6f} | {s.exact.full_kl - s.exact.topk_kl:.2e} |"
        for r in results.quants
        for corpus, s in r.scores.items()
        if s.exact is not None
    ]
    if not rows:
        return []
    return [
        "## Exact KL check",
        "",
        "The run scores KL over the reference's top-k tokens plus one tail bucket, a lower bound on the"
        + " KL over the whole vocabulary. On the first windows of each corpus the reference's full"
        + " log-probs were kept and both were computed, so the last column is what top-k leaves out.",
        "",
        "| quant | corpus | windows | top-k KL | exact KL | exact - top-k |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
    ]


def render_markdown(results: Results, plots: dict[CorpusName, str]) -> str:
    cfg = results.config
    lines = [f"# {cfg.name}", "", _DISCLAIMER, ""]
    lines += [f"Reference: `{cfg.reference.repo_id}@{cfg.reference.revision}`", ""]
    proto = cfg.protocol
    protocol_line = (
        f"Protocol: context length {proto.ctx}, stride {proto.stride}, {proto.tokens} tokens,"
        + f" precision {proto.dtype.value}"
    )
    interval_line = (
        f"Intervals: {CONFIDENCE:.0%} BCa bootstrap, {RESAMPLES:,} resamples over windows,"
        + f" seed {proto.seed}"
    )
    lines += [protocol_line, interval_line, ""]
    lines += ["Noise floor (mean KL, reference vs itself), per corpus:", ""]
    lines += [f"- {c.value}: {_ci(iv, '.6f')}" for c, iv in results.floors.items()] + [""]
    for corpus in (c.name for c in cfg.corpora):
        lines += [*_table(results, corpus), "", f"![mean KL]({plots[corpus]})", ""]
    lines += _exact_section(results)
    if results.caveats:
        lines += ["## Caveats", ""] + [f"- {c}" for c in results.caveats] + [""]
    env = results.env
    lines += [
        "## Environment",
        "",
        (
            f"python {env.python}, torch {env.torch}, "
            f"transformers {env.transformers}, gpu {env.gpu or 'none'}, git {env.git_sha or 'n/a'}"
        ),
        "",
    ]
    return "\n".join(lines)


class FileReport:
    """Writes one run's outputs into a directory; every file lands atomically."""

    def __init__(self, directory: Path) -> None:
        self._dir: Path = directory

    def write(self, results: Results, layer_diffs: dict[str, LayerDiff] | None = None) -> Path:
        """Write results.json + report.md (+ layers.md, the line chart and heatmaps) and return report.md's path.

        Layer files already in the directory are left alone: a rebuilt report still describes them.
        A new run calls `clear_layer_views` first."""
        self._dir.mkdir(parents=True, exist_ok=True)
        plots: dict[CorpusName, str] = {}
        for ref in results.config.corpora:
            plots[ref.name] = f"kl_{ref.name.value}.png"
            kl_bar_chart(results, ref.name, self._dir / plots[ref.name])
        atomic_write_text(self._dir / "results.json", results.model_dump_json(indent=2))
        atomic_write_text(self._dir / "env.json", results.env.model_dump_json(indent=2))
        if layer_diffs:
            self._write_layers(layer_diffs)
        report = self._dir / "report.md"
        atomic_write_text(report, render_markdown(results, plots))
        _LOG.info("report written to %s", report)
        return report

    def clear_layer_views(self) -> None:
        """Drop an earlier run's layer files, which would otherwise sit next to a new run's numbers
        as if they were its own."""
        for name in LAYER_OUTPUTS:
            (self._dir / name).unlink(missing_ok=True)

    def note_layers_skipped(self, error: BaseException) -> None:
        """layers.md says why the per-layer views are missing, so a degraded run is never silent."""
        atomic_write_text(
            self._dir / "layers.md",
            f"# Layer views\n\nNot measured: {type(error).__name__}: {error}\n\n{_LAYERS_SKIPPED}\n",
        )

    def _write_layers(self, diffs: dict[str, LayerDiff]) -> None:
        atomic_write_text(self._dir / "layers.md", render_layers(diffs))
        atomic_write_text(self._dir / LAYERS_CSV, layers_csv(diffs))
        grids = {n: layer_weight_grid(d.per_module, LOCAL) for n, d in diffs.items()}
        layer_line_chart(grids, LOCAL, self._dir / "layers.png")
        linear_grids = {n: layer_weight_grid(d.per_linear, LOCAL) for n, d in diffs.items()}
        quant_heatmap(linear_grids, self._dir / "heatmap.png")


def write_index(results_root: Path) -> Path:
    """results/INDEX.md: one line per run directory whose latest attempt finished.

    A failed rerun leaves FAILED.md next to the previous report.md; that old report describes
    another attempt, so the run is left out until a rerun succeeds."""
    runs = sorted(
        p.parent.name
        for p in results_root.glob("*/report.md")
        if not (p.parent / "FAILED.md").exists()
    )
    body = ["# Results", ""] + [f"- [{name}]({name}/report.md)" for name in runs] + [""]
    index = results_root / "INDEX.md"
    atomic_write_text(index, "\n".join(body))
    return index


def write_failed_report(directory: Path, run_name: str, error: BaseException) -> Path:
    """FAILED.md in the run directory: what failed and the traceback, so a dead run leaves a trail."""
    directory.mkdir(parents=True, exist_ok=True)
    trace = "".join(traceback.format_exception(error))
    body = (
        f"# {run_name}: FAILED\n\n"
        "The run stopped before it finished. Files next to this one may be partial.\n\n"
        f"Error: `{type(error).__name__}: {error}`\n\n"
        f"```\n{trace}```\n"
    )
    path = directory / "FAILED.md"
    atomic_write_text(path, body)
    _LOG.error("run %s failed; see %s", run_name, path)
    return path
