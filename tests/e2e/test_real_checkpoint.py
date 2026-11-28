"""Slow: a small real checkpoint scored on fixed prompts and on a generic corpus, against known-good bounds.

Runs the shipped Qwen3.5-0.8B recipe's reference and its int4 AutoRound quant on a tiny protocol.
It needs the Hub (or a warm cache) and a free GPU, so it runs only under `-m slow`, never in the gate:
`uv run pytest tests/e2e/test_real_checkpoint.py -m slow -n 0`. The bounds are wide on purpose: they
catch a broken pipeline (NaN, zero, huge KL, chance-level top-1), not a small drift in a score."""

import hashlib
import math
from pathlib import Path

import pytest

from llm_quantization_quality_eval.adapters.config_loader import load_config
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.wiring import build_context, run_and_write
from llm_quantization_quality_eval.core.results import CorpusScore
from llm_quantization_quality_eval.core.schema import CorpusName, CorpusRef, EvalProtocol

_RECIPE = Path(__file__).resolve().parents[2] / "configs" / "qwen3.5-0.8b.toml"
_CTX = 32
_MIN_WINDOWS = 30  # the bootstrap interval needs at least this many
_MAX_MEAN_KL = 0.5  # a 4-bit build of a 0.8B model measured about 0.07 on these inputs
_MIN_SAME_TOP = 0.5  # chance level is far lower; the same build measured about 0.8
_TOPICS = ("tides", "bread", "railways", "glaciers", "chess", "volcanoes", "lenses", "bees")

pytestmark = [pytest.mark.slow, pytest.mark.gpu]


def _fixed_prompts() -> list[str]:
    """Eight fixed topics times ten fixed question shapes: the same text on every run."""
    shapes = (
        "Explain how {t} work to a curious child in three short sentences.",
        "List four facts about {t} and say which one surprised you most.",
        "Write a short dialogue between two experts arguing about {t}.",
        "What is the most common mistake people make when they study {t}?",
        "Describe the history of {t} in one paragraph without using dates.",
        "Give a step by step plan for learning about {t} in a week.",
        "Why do {t} matter, and who would be worse off without them?",
        "Summarise the main idea behind {t} as a tweet and then as a proverb.",
        "Compare {t} with the thing most people confuse them with.",
        "Ask five good questions about {t} that have no obvious answer.",
    )
    return [shape.format(t=t) for t in _TOPICS for shape in shapes]


def _private_file(directory: Path) -> CorpusRef:
    path = directory / "fixed-prompts.txt"
    _ = path.write_text("\n".join(_fixed_prompts()) + "\n", encoding="utf-8")
    sha = hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest()
    return CorpusRef(
        name=CorpusName.PRIVATE_PROMPTS, repo_id=str(path), revision=sha, split="train"
    )


def _score(corpus: CorpusRef, tmp_path: Path) -> CorpusScore:
    shipped = load_config(_RECIPE)
    protocol = EvalProtocol(
        ctx=_CTX,
        stride=_CTX,
        tokens=_CTX * _MIN_WINDOWS,
        top_k=shipped.protocol.top_k,
        dtype=shipped.protocol.dtype,
        seed=shipped.protocol.seed,
    )
    config = shipped.model_copy(
        update={"quants": shipped.quants[:1], "corpora": (corpus,), "protocol": protocol}
    )
    context = build_context(config, tmp_path / "cache")
    report = run_and_write(config, context, tmp_path / "out")
    return load_results(report.parent / "results.json").quants[0].scores[corpus.name]


def _check_bounds(score: CorpusScore) -> None:
    for value in (score.mean_kl.estimate, score.same_top_p.estimate, score.delta_ppl.estimate):
        assert math.isfinite(value)
    assert 0 < score.mean_kl.estimate < _MAX_MEAN_KL
    assert score.mean_kl.low <= score.mean_kl.estimate <= score.mean_kl.high
    assert _MIN_SAME_TOP < score.same_top_p.estimate <= 1.0
    assert score.max_kl >= score.p999_kl >= score.p99_kl >= score.median_kl >= 0


def test_fixed_prompts_score_within_known_good_bounds(tmp_path: Path) -> None:
    _check_bounds(_score(_private_file(tmp_path), tmp_path))


def test_a_generic_corpus_scores_within_known_good_bounds(tmp_path: Path) -> None:
    wikitext = next(c for c in load_config(_RECIPE).corpora if c.name is CorpusName.WIKITEXT2)
    _check_bounds(_score(wikitext, tmp_path))
