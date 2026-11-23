"""regenerate: rebuild a run's report from its stored results.json and per_window.parquet, no GPU."""

import logging
from pathlib import Path

from llm_quantization_quality_eval.adapters.per_window_store import (
    WindowRow,
    read_per_window,
)
from llm_quantization_quality_eval.adapters.report import FileReport
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.layer_views import PER_WINDOW_FILE
from llm_quantization_quality_eval.core.platform.errors import SchemaMismatch
from llm_quantization_quality_eval.core.results import Results

__all__ = ["regenerate_report"]

_LOG = logging.getLogger(__name__)
_REL_TOL = 1e-6


def _check_windows_match(results: Results, windows: dict[tuple[str, str], WindowRow]) -> None:
    """Refuse a parquet that is not the one behind `results`: missing arms or a different mean KL."""
    for quant in results.quants:
        for corpus, score in quant.scores.items():
            row = windows.get((quant.quant.name, corpus.value))
            if row is None:
                raise SchemaMismatch(
                    f"{PER_WINDOW_FILE} has no rows for {quant.quant.name}/{corpus.value}"
                )
            mean = float(row.kl.mean())
            if abs(mean - score.mean_kl.estimate) > _REL_TOL * max(abs(mean), 1e-12):
                raise SchemaMismatch(
                    f"{PER_WINDOW_FILE}: {quant.quant.name}/{corpus.value} mean KL {mean:g}"
                    + f" but results.json says {score.mean_kl.estimate:g}"
                )


def regenerate_report(run_dir: Path) -> Path:
    """Rewrite `run_dir`'s report.md, results.json and plots from the files already there."""
    results = load_results(run_dir / "results.json")
    windows = read_per_window(run_dir / PER_WINDOW_FILE)
    _check_windows_match(results, windows)
    report = FileReport(run_dir).write(results)
    _LOG.info("report regenerated from %s", run_dir)
    return report
