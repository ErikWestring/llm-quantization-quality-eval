"""run_eval: one comparison run, reference vs each quant, on every corpus, into a validated Results."""

import logging
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from llm_quantization_quality_eval.adapters.analysis.layer_diff import LayerDiff
from llm_quantization_quality_eval.adapters.per_window_store import WindowRow
from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.adapters.teacher.teacher_cache import (
    TeacherCacheBuilder,
    load_shard,
)
from llm_quantization_quality_eval.adapters.teacher.teacher_runner import (
    cache_bytes,
    require_host_storage,
)
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.exact_check import (
    TraceSet,
    dump_reference_traces,
    exact_check,
)
from llm_quantization_quality_eval.app.gpu_memory import (
    parked_on_host,
    release_gpu_memory,
    stream_decoder_layers,
    vram_stage,
)
from llm_quantization_quality_eval.app.score_quant import (
    WindowScores,
    corpus_score,
    interval,
    score_windows,
)
from llm_quantization_quality_eval.core.ports import LoadedModel, ModelPort
from llm_quantization_quality_eval.core.results import (
    RESULTS_SCHEMA_VERSION,
    CorpusScore,
    ExactCheck,
    QuantResult,
    Results,
)
from llm_quantization_quality_eval.core.schema import (
    REFERENCE_AA_ARM,
    CorpusName,
    CorpusRef,
    QuantSpec,
    RunConfig,
    require_bootstrap_windows,
)
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import bootstrap_mean_ci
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
    "FLOOR_RESOLUTION_NATS",
    "EvalRun",
    "LayerMeasure",
    "run_eval",
    "run_eval_detailed",
]

# (resident reference, quant spec, the loaded quant) -> its layer views, None when they cannot be
# measured. Called while both models are already on the card, so no model loads twice per run.
LayerMeasure = Callable[[LoadedModel, QuantSpec, LoadedModel], LayerDiff | None]

_LOG = logging.getLogger(__name__)
_DISTRIBUTION = "llm-quantization-quality-eval"
# The cache stores float32 log-probs, so a KL below this cannot be told from zero. A re-run of a
# deterministic reference scores exactly 0; the floor never goes under this resolution.
FLOOR_RESOLUTION_NATS = 1e-7
# The A/A pair: the same reference forwarded at batch size 1 (the cache) and at this size.
AA_BATCH_SIZE = 2

_Windows = dict[CorpusName, torch.Tensor]
_Scores = dict[CorpusName, WindowScores]
_Traces = dict[CorpusName, TraceSet]


@dataclass(frozen=True)
class _Reference:
    """What the quant stage reads back from the reference stage."""

    cache_root: Path
    traces: _Traces


def _shards(windows: _Windows) -> dict[ShardId, list[TokenIds]]:
    return {
        ShardId(name.value): [tuple(row.tolist()) for row in rows] for name, rows in windows.items()
    }


def _stack(model: LoadedModel) -> str:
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


def _identity(config: RunConfig, corpus: CorpusRef, stack: str) -> TeacherIdentity:
    ref = config.reference
    return TeacherIdentity(
        model=ModelId(f"{ref.repo_id}@{ref.revision}"),
        corpus_version=CorpusVersion(
            f"{corpus.repo_id}@{corpus.revision}/{corpus.config}/{corpus.split}"
        ),
        # an immutable pin (revision is a full commit sha); the cache also stores a sha256 of the
        # token ids it was built from, which load_shard checks, so the tokenizer's output is
        # content-verified even though this field is an identity string
        tokenizer_hash=f"{ref.repo_id}@{ref.revision}",
        model_hash=f"{ref.revision}:{config.protocol.dtype.value}:{stack}",
    )


def _reference_stage(
    config: RunConfig, models: ModelPort, windows: _Windows, cache_root: Path
) -> tuple[_Scores, dict[CorpusName, np.ndarray], _Traces, LoadedModel]:
    """Cache the reference's top-k log-probs per corpus, then score the reference against it twice.

    The cache is built at batch size 1; scoring again at `AA_BATCH_SIZE` is the A/A pair, so the
    returned floor scores differ from the cache only by kernel nondeterminism."""
    reference = models.load(config.reference)
    shards = _shards(windows)

    def teacher(ids: torch.Tensor) -> list[torch.Tensor]:
        return [models.forward_logprobs(reference, ids[0])]

    top_k = config.protocol.top_k
    cache_root.mkdir(parents=True, exist_ok=True)
    positions = sum(len(p) - 1 for prompts in shards.values() for p in prompts)
    require_host_storage(cache_root, cache_bytes(positions, top_k))
    builder = TeacherCacheBuilder(cache_root, teacher, shards, top_k)
    stack = _stack(reference)
    scores: _Scores = {}
    floor_kl: dict[CorpusName, np.ndarray] = {}
    traces: _Traces = {}
    try:
        for ref in config.corpora:
            shard = ShardId(ref.name.value)
            key = builder.build(_identity(config, ref, stack), shard)
            cache = builder.lookup(key)
            cached: list[CachedPosition] = load_shard(cache, shard, shards[shard])
            scores[ref.name] = score_windows(models, reference, windows[ref.name], cached)
            aa = score_windows(models, reference, windows[ref.name], cached, AA_BATCH_SIZE)
            floor_kl[ref.name] = aa.kl
            _LOG.info("reference scored on %s (%d windows)", ref.name.value, len(cached))
            if config.protocol.exact_windows:
                traces[ref.name] = TraceSet(
                    FullTraceStore(cache_root),
                    key,
                    shard,
                    min(config.protocol.exact_windows, len(cached)),
                    top_k,
                )
                dump_reference_traces(models, reference, windows[ref.name], traces[ref.name])
    except BaseException:
        # the run dies here, so nobody will read these ~1 GB-per-window traces
        for traced in traces.values():
            traced.store.drop(traced.key)
        raise
    return scores, floor_kl, traces, reference


@dataclass(frozen=True)
class _Baseline:
    """What every quant is scored against: the windows, the cached reference and its noise floors.

    `resident` is the reference weights, kept only when `measure` wants them for layer views."""

    windows: _Windows
    cached: _Reference
    reference_scores: _Scores
    floor_means_nats: dict[CorpusName, float]
    resident: LoadedModel | None
    measure: LayerMeasure | None


def _quant_stage(
    quant: QuantSpec, config: RunConfig, models: ModelPort, base: _Baseline
) -> tuple[int | None, _Scores, dict[CorpusName, ExactCheck], LayerDiff | None]:
    """Score one quant on every corpus; its weights are released when this returns."""
    windows, run = base.windows, base.cached
    shards = _shards(windows)
    builder = TeacherCacheBuilder(run.cache_root, _no_forward, shards, config.protocol.top_k)
    scores: _Scores = {}
    exact: dict[CorpusName, ExactCheck] = {}
    parked = nullcontext() if base.resident is None else parked_on_host(base.resident.module)
    with parked, vram_stage(f"quant {quant.name}"):
        loaded = models.load(quant.model)
        for ref in config.corpora:
            shard = ShardId(ref.name.value)
            cache = builder.lookup(builder.build(_identity(config, ref, _stack(loaded)), shard))
            cached = load_shard(cache, shard, shards[shard])
            scores[ref.name] = score_windows(models, loaded, windows[ref.name], cached)
            if ref.name in run.traces:
                traced = run.traces[ref.name]
                exact[ref.name] = exact_check(models, loaded, windows[ref.name], traced)
            _LOG.info("%s scored on %s", quant.name, ref.name.value)
    diff = None
    if base.measure is not None and base.resident is not None:
        diff = base.measure(base.resident, quant, loaded)
    return loaded.size_bytes, scores, exact, diff


def _no_forward(_ids: torch.Tensor) -> list[torch.Tensor]:
    raise RuntimeError("the reference cache must exist before a quant is scored")


def _calibration_overlap(
    quant: QuantSpec, corpora: tuple[CorpusRef, ...]
) -> tuple[CorpusName, ...]:
    return tuple(c.name for c in corpora if c.name.value == quant.calibration_set)


def _caveats(config: RunConfig, windows: _Windows) -> tuple[str, ...]:
    notes = [
        f"Noise floor: the reference scored at batch size 1 and {AA_BATCH_SIZE} (same weights and"
        + f" tokens, different kernels). Resolution {FLOOR_RESOLUTION_NATS:g} nats: a"
        + " deterministic re-run scores 0.",
    ]
    if config.protocol.stride < config.protocol.ctx:
        notes.append(
            f"Windows overlap by {config.protocol.ctx - config.protocol.stride} tokens; intervals"
            + " treat windows as independent, so they are slightly narrow."
        )
    short = [name.value for name, w in windows.items() if w.shape[0] < config.protocol.n_windows]
    if short:
        notes.append(
            "Fewer tokens than the protocol asked for were available on: " + ", ".join(short) + "."
        )
    return tuple(notes)


def _load_windows(config: RunConfig, ctx: RunContext) -> _Windows:
    """Every corpus's windows, refused before any model loads when one is too short to bootstrap."""
    windows: _Windows = {
        ref.name: ctx.corpora.windows(ref, config.reference, config.protocol)
        for ref in config.corpora
    }
    for name, rows in windows.items():
        require_bootstrap_windows(name, rows.shape[0])
    return windows


@dataclass(frozen=True)
class EvalRun:
    """A finished comparison: the validated results and every window behind them."""

    results: Results
    windows: list[WindowRow]
    layer_diffs: dict[str, LayerDiff]


def _window_rows(
    arms: dict[str, _Scores], floor_scores: dict[CorpusName, np.ndarray]
) -> list[WindowRow]:
    rows = [
        WindowRow(arm, corpus.value, s.kl, s.top1, s.nll)
        for arm, scores in arms.items()
        for corpus, s in scores.items()
    ]
    for corpus, kl in floor_scores.items():
        blank = np.full(len(kl), np.nan)
        rows.append(WindowRow(REFERENCE_AA_ARM, corpus.value, kl, blank, blank))
    return rows


def run_eval(config: RunConfig, ctx: RunContext) -> Results:
    """The comparison's results alone; see `run_eval_detailed` for the per-window values too."""
    return run_eval_detailed(config, ctx).results


def _score_quant(
    quant: QuantSpec, config: RunConfig, ctx: RunContext, base: _Baseline
) -> tuple[QuantResult, _Scores, LayerDiff | None]:
    """Score one quant on every corpus against the baseline: result, raw scores, layer views."""
    size_bytes, scores, exact, diff = _quant_stage(quant, config, ctx.models, base)
    per_corpus: dict[CorpusName, CorpusScore] = {
        name: corpus_score(
            s,
            base.reference_scores[name],
            max(base.floor_means_nats[name], FLOOR_RESOLUTION_NATS),
            config.protocol.seed,
        ).model_copy(update={"exact": exact.get(name)})
        for name, s in scores.items()
    }
    result = QuantResult(
        quant=quant,
        size_bytes=size_bytes,
        scores=per_corpus,
        calibration_overlap=_calibration_overlap(quant, config.corpora),
    )
    return result, scores, diff


def run_eval_detailed(
    config: RunConfig, ctx: RunContext, measure: LayerMeasure | None = None
) -> EvalRun:
    """Run the whole comparison. Quants are scored one at a time so only one is ever resident.

    With `measure` the reference stays on the card beside each quant, so the layer views reuse
    the loads the scoring already paid for; without it the reference is freed after its stage."""
    windows = _load_windows(config, ctx)
    with vram_stage("reference"):
        reference, floor_scores, traces, ref_model = _reference_stage(
            config, ctx.models, windows, ctx.cache_root
        )
    resident = ref_model if measure is not None else None
    if resident is not None:
        stream_decoder_layers(resident.module)
    reference_params = ref_model.param_count
    del ref_model
    release_gpu_memory()
    arms: dict[str, _Scores] = {}
    diffs: dict[str, LayerDiff] = {}
    results: list[QuantResult] = []
    try:
        floors = {
            name: bootstrap_mean_ci(kl, seed=config.protocol.seed)
            for name, kl in floor_scores.items()
        }
        base = _Baseline(
            windows,
            _Reference(ctx.cache_root, traces),
            reference,
            {name: ci.mean for name, ci in floors.items()},
            resident,
            measure,
        )
        for quant in config.quants:
            result, scores, diff = _score_quant(quant, config, ctx, base)
            arms[quant.name] = scores
            results.append(result)
            if diff is not None:
                diffs[quant.name] = diff
            release_gpu_memory()
    finally:
        for traced in traces.values():
            traced.store.drop(traced.key)
    final = Results(
        schema_version=RESULTS_SCHEMA_VERSION,
        reference_params=reference_params,
        config=config,
        env=ctx.env,
        floors={name: interval(ci) for name, ci in floors.items()},
        quants=tuple(results),
        caveats=_caveats(config, windows),
    )
    return EvalRun(final, _window_rows(arms, floor_scores), diffs)
