"""The headline of a finished run: one line per quant and corpus, printed after the report path."""

from pathlib import Path

from llm_quantization_quality_eval.adapters.report import noise_label
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.core.results import Results

__all__ = ["headline", "headline_of_run"]

RESULTS_FILE = "results.json"


def headline(results: Results) -> str:
    """One line per quant and corpus: mean KL with its interval, the floor multiple, top-1 agreement."""
    lines: list[str] = []
    for quant in results.quants:
        for corpus, score in quant.scores.items():
            kl = score.mean_kl
            label = noise_label(score, results.floors[corpus])
            interval = f"{kl.estimate:.4f} [{kl.low:.4f}, {kl.high:.4f}]"
            floor = f"{score.times_floor:.1f}x floor ({label})"
            top1 = f"same top-1 {score.same_top_p.estimate:.3f}"
            lines.append(
                f"{quant.quant.name} on {corpus.value}: mean KL {interval}, {floor}, {top1}"
            )
    return "\n".join(lines)


def headline_of_run(run_dir: Path) -> str:
    """The headline of the results.json in a run directory."""
    return headline(load_results(run_dir / RESULTS_FILE))
