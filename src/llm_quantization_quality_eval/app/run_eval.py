"""run_eval: one comparison run, reference vs each quant, on every corpus, into a validated Results."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from llm_quantization_quality_eval.adapters.analysis.layer_diff import LayerDiff
from llm_quantization_quality_eval.adapters.per_window_store import WindowRow
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.eval_stages import (
    AA_BATCH_SIZE,
    Baseline,
    LayerMeasure,
    Reference,
    Scores,
    Windows,
    quant_stage,
    reference_stage,
)
from llm_quantization_quality_eval.app.gpu_memory import (
    release_gpu_memory,
    stream_decoder_layers,
    vram_stage,
)
from llm_quantization_quality_eval.app.score_quant import corpus_score, interval
from llm_quantization_quality_eval.core.results import (
    RESULTS_SCHEMA_VERSION,
    CorpusScore,
    QuantResult,
    Results,
)
from llm_quantization_quality_eval.core.schema import (
    REFERENCE_AA_ARM,
    CorpusName,
    CorpusRef,
    KlMethod,
    QuantSpec,
    RunConfig,
    require_bootstrap_windows,
)
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import MeanCi, bootstrap_mean_ci

__all__ = [
    "FLOOR_RESOLUTION_NATS",
    "EvalRun",
    "run_eval",
    "run_eval_detailed",
]

# The cache stores float32 log-probs, so a KL below this cannot be told from zero. A re-run of a
# deterministic reference scores exactly 0; the floor never goes under this resolution.
FLOOR_RESOLUTION_NATS = 1e-7


def _calibration_overlap(
    quant: QuantSpec, corpora: tuple[CorpusRef, ...]
) -> tuple[CorpusName, ...]:
    return tuple(c.name for c in corpora if c.name.value == quant.calibration_set)


def _caveats(config: RunConfig, windows: Windows) -> tuple[str, ...]:
    notes = [
        f"Noise floor: the reference scored at batch size 1 and {AA_BATCH_SIZE} (same weights and"
        + f" tokens, different kernels). Resolution {FLOOR_RESOLUTION_NATS:g} nats: a"
        + " deterministic re-run scores 0.",
    ]
    if config.protocol.kl_method is KlMethod.TOPK:
        notes.append(
            f"KL is the fast top-{config.protocol.top_k} estimate (the reference's {config.protocol.top_k}"
            + " most likely tokens plus one lumped tail bucket), a lower bound on the full-vocabulary"
            + ' KL. Set kl_method = "full" for the exact value.'
        )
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


def _load_windows(config: RunConfig, ctx: RunContext) -> Windows:
    """Every corpus's windows, refused before any model loads when one is too short to bootstrap."""
    windows: Windows = {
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
    arms: dict[str, Scores], floor_scores: dict[CorpusName, np.ndarray]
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


@dataclass(frozen=True)
class _QuantPass:
    """One quant scored on the corpora of one pass."""

    size_bytes: int | None
    corpus: dict[CorpusName, CorpusScore]
    raw: Scores
    diff: LayerDiff | None


@dataclass(frozen=True)
class _PassOut:
    """Everything one pass measured: the reference's noise floors and every quant's scores."""

    reference_params: int
    floors: dict[CorpusName, MeanCi]
    floor_scores: dict[CorpusName, NDArray[np.float64]]
    quants: dict[str, _QuantPass]


def _score_quant(
    quant: QuantSpec, config: RunConfig, ctx: RunContext, base: Baseline
) -> _QuantPass:
    """Score one quant on the pass's corpora against the baseline."""
    size_bytes, scores, exact, diff = quant_stage(quant, config, ctx.models, base)
    per_corpus: dict[CorpusName, CorpusScore] = {
        name: corpus_score(
            s,
            base.reference_scores[name],
            max(base.floor_means_nats[name], FLOOR_RESOLUTION_NATS),
            config.protocol.seed,
        ).model_copy(update={"exact": exact.get(name)})
        for name, s in scores.items()
    }
    return _QuantPass(size_bytes, per_corpus, scores, diff)


def _passes(config: RunConfig) -> list[RunConfig]:
    """The corpora groups scored together: all at once for top-k, one at a time for full KL, whose
    float32 reference traces (~64 GB a corpus) are dropped before the next corpus writes its own."""
    if config.protocol.kl_method is KlMethod.TOPK:
        return [config]
    return [config.model_copy(update={"corpora": (ref,)}) for ref in config.corpora]


def _run_pass(
    config: RunConfig, ctx: RunContext, windows: Windows, measure: LayerMeasure | None
) -> _PassOut:
    """Reference stage, then every quant, on the corpora of `config`; the traces are dropped after.

    With `measure` the reference stays on the card beside each quant, so the layer views reuse
    the loads the scoring already paid for; without it the reference is freed after its stage."""
    with vram_stage("reference"):
        reference, floor_scores, traces, ref_model = reference_stage(
            config, ctx.models, windows, ctx.cache_root
        )
    quants: dict[str, _QuantPass] = {}
    try:
        resident = ref_model if measure is not None else None
        if resident is not None:
            stream_decoder_layers(resident.module)
        reference_params = ref_model.param_count
        del ref_model
        release_gpu_memory()
        floors = {
            name: bootstrap_mean_ci(kl, seed=config.protocol.seed)
            for name, kl in floor_scores.items()
        }
        base = Baseline(
            windows,
            Reference(ctx.cache_root, traces),
            reference,
            {name: ci.mean for name, ci in floors.items()},
            resident,
            measure,
        )
        for quant in config.quants:
            quants[quant.name] = _score_quant(quant, config, ctx, base)
            release_gpu_memory()
    finally:
        for traced in traces.values():
            traced.store.drop(traced.key)
    return _PassOut(reference_params, floors, floor_scores, quants)


def run_eval_detailed(
    config: RunConfig, ctx: RunContext, measure: LayerMeasure | None = None
) -> EvalRun:
    """Run the whole comparison. Quants are scored one at a time so only one is ever resident.

    Layer views (`measure`) are taken in the first pass only: they do not depend on the corpus."""
    windows = _load_windows(config, ctx)
    outs = [
        _run_pass(
            sub,
            ctx,
            {ref.name: windows[ref.name] for ref in sub.corpora},
            measure if i == 0 else None,
        )
        for i, sub in enumerate(_passes(config))
    ]
    reference_params = outs[0].reference_params
    floors = {name: ci for out in outs for name, ci in out.floors.items()}
    floor_scores = {name: kl for out in outs for name, kl in out.floor_scores.items()}
    arms: dict[str, Scores] = {}
    diffs: dict[str, LayerDiff] = {}
    results: list[QuantResult] = []
    for quant in config.quants:
        parts = [out.quants[quant.name] for out in outs]
        arms[quant.name] = {name: s for p in parts for name, s in p.raw.items()}
        if parts[0].diff is not None:
            diffs[quant.name] = parts[0].diff
        results.append(
            QuantResult(
                quant=quant,
                size_bytes=parts[0].size_bytes,
                scores={name: s for p in parts for name, s in p.corpus.items()},
                calibration_overlap=_calibration_overlap(quant, config.corpora),
            )
        )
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
