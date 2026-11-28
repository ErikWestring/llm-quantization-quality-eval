"""Full-vocabulary reference traces: the `KlMethod.FULL` teacher and the top-k exact check.

Under `KlMethod.FULL` every window's whole reference log-prob matrix goes to disk (one corpus at a
time) and `FullTeacher` scores each quant against it with the exact KL, computing the top-k estimate
on the side. Under `KlMethod.TOPK` the run's KL is `topk_kl`, a lower bound, and `exact_check` scores
the first `count` windows both ways, so the report can say how much the approximation leaves out."""

from dataclasses import dataclass

import numpy as np
import torch

from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.app.score_quant import WindowKl, WindowScores
from llm_quantization_quality_eval.core.ports import LoadedModel, ModelPort
from llm_quantization_quality_eval.core.results import ExactCheck
from llm_quantization_quality_eval.core.scoring.divergence import (
    full_kl,
    topk_kl,
    topk_of,
)
from llm_quantization_quality_eval.core.scoring.judge_models import CacheKey, ShardId

__all__ = ["FullTeacher", "TraceSet", "dump_reference_traces", "exact_check", "exact_of_scores"]


@dataclass(frozen=True)
class TraceSet:
    """Where one corpus's full-vocabulary traces live and how many windows they cover."""

    store: FullTraceStore
    key: CacheKey
    shard: ShardId
    count: int
    top_k: int


def dump_reference_traces(
    models: ModelPort, reference: LoadedModel, windows: torch.Tensor, traces: TraceSet
) -> None:
    """Forward the first `traces.count` windows through the reference and keep every log-prob."""
    for index in range(min(traces.count, windows.shape[0])):
        window = windows[index]
        logprobs = models.forward_logprobs(reference, window)
        if index == 0:  # the first trace shows the vocabulary size, so the disk check comes here
            traces.store.require_space(traces.count, *logprobs.shape)
        traces.store.save(traces.key, traces.shard, index, window.tolist(), logprobs)


def _require_same_vocabulary(trace: torch.Tensor, student_logprobs: torch.Tensor) -> None:
    """A padded or resized vocabulary renormalises the student over other tokens."""
    if student_logprobs.shape[-1] != trace.shape[-1]:
        raise ValueError(
            f"the quant's vocabulary is {student_logprobs.shape[-1]} tokens,"
            + f" the reference's {trace.shape[-1]}"
        )


def exact_check(
    models: ModelPort, model: LoadedModel, windows: torch.Tensor, traces: TraceSet
) -> ExactCheck:
    """Mean exact and top-k KL of `model` over the traced windows (one forward per window)."""
    count = min(traces.count, windows.shape[0])
    if count < 1:
        raise ValueError(f"exact check needs at least one window, got {count}")
    exact: list[float] = []
    approx: list[float] = []
    for index in range(count):
        window = windows[index]
        trace = traces.store.load(traces.key, traces.shard, index, window.tolist())
        student = models.forward_logprobs(model, window)
        _require_same_vocabulary(trace, student)
        exact.append(float(full_kl(trace, student).mean()))
        approx.append(float(topk_kl(topk_of(trace, traces.top_k), student)[0].double().mean()))
    return ExactCheck(
        windows=count,
        full_kl=sum(exact) / count,
        topk_kl=sum(approx) / count,
    )


@dataclass(frozen=True)
class FullTeacher:
    """The `KlMethod.FULL` teacher: exact KL against every window's stored reference trace."""

    traces: TraceSet

    @property
    def windows(self) -> int:
        return self.traces.count

    def score(self, index: int, window: torch.Tensor, student_logprobs: torch.Tensor) -> WindowKl:
        traces = self.traces
        trace = traces.store.load(traces.key, traces.shard, index, window.tolist())
        _require_same_vocabulary(trace, student_logprobs)
        estimate, agree = topk_kl(topk_of(trace, traces.top_k), student_logprobs)
        return WindowKl(
            kl=full_kl(trace, student_logprobs),
            agree=agree,
            topk_kl=float(estimate.double().mean()),
        )


def exact_of_scores(scores: WindowScores) -> ExactCheck | None:
    """The exact check of a full-vocabulary scoring: every window, full KL beside its top-k estimate."""
    if scores.topk_kl is None:
        return None
    return ExactCheck(
        windows=int(scores.kl.size),
        full_kl=float(np.mean(scores.kl)),
        topk_kl=float(np.mean(scores.topk_kl)),
    )
