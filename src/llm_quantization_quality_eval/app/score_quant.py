"""Score one model on one corpus against the cached reference, and summarise it with intervals."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from llm_quantization_quality_eval.core.ports import LoadedModel, ModelPort
from llm_quantization_quality_eval.core.results import CorpusScore, Interval
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import MeanCi, bootstrap_mean_ci
from llm_quantization_quality_eval.core.scoring.divergence import CachedPosition, token_nll, topk_kl
from llm_quantization_quality_eval.core.stats import (
    delta_ppl,
    paired_diff_ci,
    quantiles,
    reject_identical_arms,
    times_floor,
)

__all__ = ["WindowScores", "corpus_score", "interval", "score_windows"]

_P99, _P999 = 0.99, 0.999


@dataclass(frozen=True)
class WindowScores:
    """Per-window means (one entry per window) plus every token's KL for the tail quantiles."""

    kl: NDArray[np.float64]
    top1: NDArray[np.float64]
    nll: NDArray[np.float64]
    token_kl: torch.Tensor
    vocab: int  # width of the model's log-probabilities; an arm must match the reference's


def interval(ci: MeanCi) -> Interval:
    return Interval(estimate=ci.mean, low=ci.low, high=ci.high)


def score_windows(
    models: ModelPort,
    model: LoadedModel,
    windows: torch.Tensor,
    teacher: Sequence[CachedPosition],
    batch_size: int = 1,
) -> WindowScores:
    """Forward every window through `model` and score it against the cached teacher positions."""
    if len(teacher) != windows.shape[0]:
        raise ValueError(f"{len(teacher)} cached prompts for {windows.shape[0]} windows")
    kl_tokens: list[torch.Tensor] = []
    top1: list[float] = []
    nll: list[float] = []
    vocab = 0
    for window, cached in zip(windows, teacher, strict=True):
        logprobs = models.forward_logprobs(model, window, batch_size)
        vocab = logprobs.shape[-1]
        kl, agree = topk_kl(cached, logprobs)
        kl_tokens.append(kl.double())
        top1.append(float(agree.double().mean()))
        nll.append(float(token_nll(logprobs, window[1:]).mean()))
    scores = WindowScores(
        kl=np.array([float(k.mean()) for k in kl_tokens]),
        top1=np.array(top1),
        nll=np.array(nll),
        token_kl=torch.cat(kl_tokens),
        vocab=vocab,
    )
    for name, values in (("kl", scores.kl), ("top1", scores.top1), ("nll", scores.nll)):
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            raise ValueError(
                f"non-finite per-window {name} in windows {bad[:8].tolist()}"
                + f" ({bad.size} of {values.size}): the model produced NaN or inf outputs"
            )
    return scores


def corpus_score(
    arm: WindowScores, reference: WindowScores, floor_kl: float, seed: int
) -> CorpusScore:
    """The arm's KL, top-1 agreement and perplexity change, each with a 95% bootstrap interval."""
    if arm.vocab != reference.vocab:
        # a padded or resized vocabulary renormalises the student over other tokens: not comparable
        raise ValueError(
            f"the quant's vocabulary is {arm.vocab} tokens, the reference's {reference.vocab}"
        )
    reject_identical_arms(arm.kl, reference.kl)
    mean_kl = bootstrap_mean_ci(arm.kl, seed=seed)
    ref_nll = float(reference.nll.mean())
    d_nll = paired_diff_ci(arm.nll, reference.nll, seed)
    median, p99, p999, top = quantiles(arm.token_kl, (0.5, _P99, _P999, 1.0))
    return CorpusScore(
        mean_kl=interval(mean_kl),
        median_kl=median,
        p99_kl=p99,
        p999_kl=p999,
        max_kl=top,
        same_top_p=interval(bootstrap_mean_ci(arm.top1, seed=seed)),
        delta_ppl=Interval(
            estimate=delta_ppl(ref_nll + d_nll.mean, ref_nll),
            low=delta_ppl(ref_nll + d_nll.low, ref_nll),
            high=delta_ppl(ref_nll + d_nll.high, ref_nll),
        ),
        times_floor=times_floor(mean_kl.mean, floor_kl),
    )
