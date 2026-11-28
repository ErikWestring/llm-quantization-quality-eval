"""The two stages of one comparison pass: score the reference against itself, then each quant.

A pass covers a set of corpora. Under `KlMethod.TOPK` one pass covers them all, against the cached
top-k reference. Under `KlMethod.FULL` each corpus is its own pass: its float32 reference traces
live on disk only while every quant is scored on that corpus, then are dropped."""

import logging
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from llm_quantization_quality_eval.adapters.analysis.layer_diff import LayerDiff
from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.adapters.teacher.teacher_cache import (
    TeacherCacheBuilder,
    load_shard,
)
from llm_quantization_quality_eval.adapters.teacher.teacher_runner import (
    cache_bytes,
    require_host_storage,
)
from llm_quantization_quality_eval.app.exact_check import (
    FullTeacher,
    TraceSet,
    dump_reference_traces,
    exact_check,
    exact_of_scores,
)
from llm_quantization_quality_eval.app.gpu_memory import parked_on_host, vram_stage
from llm_quantization_quality_eval.app.score_quant import (
    TopkTeacher,
    WindowScores,
    WindowTeacher,
    score_windows,
)
from llm_quantization_quality_eval.core.ports import LoadedModel, ModelPort
from llm_quantization_quality_eval.core.results import ExactCheck
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    KlMethod,
    QuantSpec,
    RunConfig,
)
from llm_quantization_quality_eval.core.scoring.divergence import CachedPosition
from llm_quantization_quality_eval.core.scoring.judge_models import (
    CorpusVersion,
    ModelId,
    ShardId,
    TeacherIdentity,
    TokenIds,
)

__all__ = [
    "AA_BATCH_SIZE",
    "Baseline",
    "LayerMeasure",
    "Reference",
    "Scores",
    "Windows",
    "identity_of",
    "no_forward",
    "quant_stage",
    "reference_stage",
    "stack_of",
]

# (resident reference, quant spec, the loaded quant) -> its layer views, None when they cannot be
# measured. Called while both models are already on the card, so no model loads twice per run.
LayerMeasure = Callable[[LoadedModel, QuantSpec, LoadedModel], LayerDiff | None]

_LOG = logging.getLogger(__name__)
_DISTRIBUTION = "llm-quantization-quality-eval"
# The A/A pair: the same reference forwarded at batch size 1 (the cache) and at this size.
AA_BATCH_SIZE = 2

Windows = dict[CorpusName, torch.Tensor]
Scores = dict[CorpusName, WindowScores]
_Traces = dict[CorpusName, TraceSet]


@dataclass(frozen=True)
class Reference:
    """What the quant stage reads back from the reference stage."""

    cache_root: Path
    traces: _Traces


@dataclass(frozen=True)
class Baseline:
    """What every quant is scored against: the windows, the cached reference and its noise floors.

    `resident` is the reference weights, kept only when `measure` wants them for layer views."""

    windows: Windows
    cached: Reference
    reference_scores: Scores
    floor_means_nats: dict[CorpusName, float]
    resident: LoadedModel | None
    measure: LayerMeasure | None


def _shards(windows: Windows) -> dict[ShardId, list[TokenIds]]:
    return {
        ShardId(name.value): [tuple(row.tolist()) for row in rows] for name, rows in windows.items()
    }


def stack_of(model: LoadedModel) -> str:
    """The software and device the model runs on: a cache built on another stack is other numbers.

    torch and transformers upgrades change kernels, and a CPU build differs from a GPU one; reusing
    such a cache would report that drift as the A/A noise floor. So does a qeval release that
    changes how log-probs are computed (the head's chunking, say)."""
    param = next(model.module.parameters(), None)
    device = param.device if param is not None else torch.device("cpu")
    where = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    return (
        f"qeval={version(_DISTRIBUTION)},torch={torch.__version__},"
        + f"transformers={version('transformers')},device={where}"
    )


def _corpus_source(corpus: CorpusRef) -> str:
    """The corpus's name in a cache identity: a private file by its bare file name, never the local
    path (its sha1 in `revision` already pins the content)."""
    if corpus.name is CorpusName.PRIVATE_PROMPTS:
        return Path(corpus.repo_id).name
    return corpus.repo_id


def identity_of(config: RunConfig, corpus: CorpusRef, stack: str) -> TeacherIdentity:
    ref = config.reference
    return TeacherIdentity(
        model=ModelId(f"{ref.repo_id}@{ref.revision}"),
        corpus_version=CorpusVersion(
            f"{_corpus_source(corpus)}@{corpus.revision}/{corpus.config}/{corpus.split}/{corpus.column}"
        ),
        # an immutable pin (revision is a full commit sha); the cache also stores a sha256 of the
        # token ids it was built from, which load_shard checks, so the tokenizer's output is
        # content-verified even though this field is an identity string
        tokenizer_hash=f"{ref.repo_id}@{ref.revision}",
        model_hash=f"{ref.revision}:{config.protocol.dtype.value}:{stack}",
    )


def _traced_windows(config: RunConfig, cached_windows: int) -> int:
    """Windows whose full reference trace is kept under TOPK: `exact_windows` of the cached ones."""
    return min(config.protocol.exact_windows, cached_windows)


def reference_stage(
    config: RunConfig, models: ModelPort, windows: Windows, cache_root: Path
) -> tuple[Scores, dict[CorpusName, NDArray[np.float64]], _Traces, LoadedModel]:
    """Cache the reference's top-k log-probs per corpus, then score the reference against its
    teacher twice (the A/A pair).

    The cache is built at batch size 1; scoring again at `AA_BATCH_SIZE` is the A/A pair, so the
    returned floor scores differ from the cache only by kernel nondeterminism. Under FULL the
    teacher is the float32 trace dumped at batch size 1, so the floor is a full-vocabulary KL."""
    reference = models.load(config.reference)
    shards = _shards(windows)

    def teacher(ids: torch.Tensor) -> list[torch.Tensor]:
        return [models.forward_logprobs(reference, ids[0])]

    top_k = config.protocol.top_k
    full = config.protocol.kl_method is KlMethod.FULL
    cache_root.mkdir(parents=True, exist_ok=True)
    if not full:  # FULL never writes the top-k cache: its teacher is the trace
        positions = sum(len(p) - 1 for prompts in shards.values() for p in prompts)
        require_host_storage(cache_root, cache_bytes(positions, top_k))
    builder = TeacherCacheBuilder(cache_root, teacher, shards, top_k)
    stack = stack_of(reference)
    scores: Scores = {}
    floor_kl: dict[CorpusName, NDArray[np.float64]] = {}
    traces: _Traces = {}
    try:
        for ref in config.corpora:
            shard = ShardId(ref.name.value)
            identity = identity_of(config, ref, stack)
            cached: list[CachedPosition] = []
            if full:  # the window count comes from the windows, not from a top-k shard
                key = builder.key_for(identity, shard)
                count = windows[ref.name].shape[0]
            else:
                key = builder.build(identity, shard)
                cached = load_shard(builder.lookup(key), shard, shards[shard])
                count = _traced_windows(config, len(cached))
            if count:
                traces[ref.name] = TraceSet(FullTraceStore(cache_root), key, shard, count, top_k)
                dump_reference_traces(models, reference, windows[ref.name], traces[ref.name])
            window_teacher = _teacher(config, cached, traces.get(ref.name))
            scores[ref.name] = score_windows(models, reference, windows[ref.name], window_teacher)
            aa = score_windows(models, reference, windows[ref.name], window_teacher, AA_BATCH_SIZE)
            floor_kl[ref.name] = aa.kl
            _LOG.info(
                "reference scored on %s (%d windows)", ref.name.value, windows[ref.name].shape[0]
            )
    except BaseException:
        # the run dies here, so nobody will read these ~1 GB-per-window traces
        for traced in traces.values():
            traced.store.drop(traced.key)
        raise
    return scores, floor_kl, traces, reference


def _teacher(
    config: RunConfig, cached: list[CachedPosition], trace: TraceSet | None
) -> WindowTeacher:
    if config.protocol.kl_method is KlMethod.FULL:
        if trace is None:
            raise ValueError("full-vocabulary KL needs the reference traces, none were written")
        return FullTeacher(trace)
    return TopkTeacher(cached)


def quant_stage(
    quant: QuantSpec, config: RunConfig, models: ModelPort, base: Baseline
) -> tuple[int | None, Scores, dict[CorpusName, ExactCheck], LayerDiff | None]:
    """Score one quant on every corpus; its weights are released when this returns."""
    windows, run = base.windows, base.cached
    shards = _shards(windows)
    builder = TeacherCacheBuilder(run.cache_root, no_forward, shards, config.protocol.top_k)
    full = config.protocol.kl_method is KlMethod.FULL
    scores: Scores = {}
    exact: dict[CorpusName, ExactCheck] = {}
    parked = nullcontext() if base.resident is None else parked_on_host(base.resident.module)
    with parked, vram_stage(f"quant {quant.name}"):
        loaded = models.load(quant.model)
        for ref in config.corpora:
            shard = ShardId(ref.name.value)
            cached: list[CachedPosition] = []
            if not full:  # FULL scores against the traces; it has no top-k shard to verify
                cache = builder.lookup(
                    builder.build(identity_of(config, ref, stack_of(loaded)), shard)
                )
                cached = load_shard(cache, shard, shards[shard])
            teacher = _teacher(config, cached, run.traces.get(ref.name))
            scores[ref.name] = score_windows(models, loaded, windows[ref.name], teacher)
            if full:
                full_check = exact_of_scores(scores[ref.name])
                if full_check is not None:
                    exact[ref.name] = full_check
            elif ref.name in run.traces:
                exact[ref.name] = exact_check(
                    models, loaded, windows[ref.name], run.traces[ref.name]
                )
            _LOG.info("%s scored on %s", quant.name, ref.name.value)
    diff = None
    if base.measure is not None and base.resident is not None:
        diff = base.measure(base.resident, quant, loaded)
    return loaded.size_bytes, scores, exact, diff


def no_forward(_ids: torch.Tensor) -> list[torch.Tensor]:
    raise RuntimeError("the reference cache must exist before a quant is scored")
