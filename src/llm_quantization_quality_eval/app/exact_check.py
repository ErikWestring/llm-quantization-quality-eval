"""Exact-KL check: score the first windows of a corpus against full-vocabulary reference traces.

The run's KL is `topk_kl`, a lower bound. For the first `count` windows the reference's whole
log-prob matrix goes to disk once, and each quant is scored against it both ways, so the report
can say how much the top-k approximation leaves out."""

from dataclasses import dataclass

import torch

from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.core.ports import LoadedModel, ModelPort
from llm_quantization_quality_eval.core.results import ExactCheck
from llm_quantization_quality_eval.core.scoring.divergence import full_kl, topk_kl, topk_of
from llm_quantization_quality_eval.core.scoring.judge_models import CacheKey, ShardId

__all__ = ["TraceSet", "dump_reference_traces", "exact_check"]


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
        exact.append(float(full_kl(trace, student).mean()))
        approx.append(float(topk_kl(topk_of(trace, traces.top_k), student)[0].double().mean()))
    return ExactCheck(
        windows=count,
        full_kl=sum(exact) / count,
        topk_kl=sum(approx) / count,
    )
