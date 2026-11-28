"""Per-layer views: where in the network each quant loses quality, measured on a few probe windows."""

import hashlib
import logging
import time
from pathlib import Path

import torch

from llm_quantization_quality_eval.adapters.analysis.layer_diff import (
    LayerDiff,
    measure_layer_diff,
    measure_linear_diff,
)
from llm_quantization_quality_eval.adapters.per_window_store import write_per_window
from llm_quantization_quality_eval.adapters.platform.preflight import verify_written
from llm_quantization_quality_eval.adapters.report import FileReport
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.eval_stages import LayerMeasure
from llm_quantization_quality_eval.app.gpu_memory import release_gpu_memory, vram_stage
from llm_quantization_quality_eval.app.layer_swap import LayoutMismatch, layer_swap_kl
from llm_quantization_quality_eval.app.run_eval import EvalRun, run_eval_detailed
from llm_quantization_quality_eval.core.platform.errors import PipelineError
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import QuantSpec, RunConfig
from llm_quantization_quality_eval.core.scoring.judge_models import TokenIds

__all__ = ["PER_WINDOW_FILE", "PROBE_WINDOWS", "REQUIRED_OUTPUTS", "run_report"]

_LOG = logging.getLogger(__name__)
# Every run, layer views or not, leaves these in its directory.
PER_WINDOW_FILE = "per_window.parquet"
REQUIRED_OUTPUTS = ("report.md", "results.json", PER_WINDOW_FILE)
# A diagnostic, not a benchmark: a handful of windows from the first corpus is enough to rank layers.
PROBE_WINDOWS = 4
# A shared GPU frees up as other jobs finish: wait and retry instead of dying; finished work is cached.
OOM_RETRIES = 60
OOM_WAIT_S = 120.0


def _probe(config: RunConfig, ctx: RunContext) -> list[TokenIds]:
    corpus = config.corpora[0]
    rows = ctx.corpora.windows(corpus, config.reference, config.protocol)[:PROBE_WINDOWS]
    return [tuple(row.tolist()) for row in rows]


def _sha(parts: list[str]) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _swap_kl(
    reference: LoadedModel, built: LoadedModel, prompts: list[TokenIds]
) -> dict[int, float]:
    windows = [torch.tensor(p) for p in prompts]
    # the block-error passes leave cached blocks behind; the swap needs room for full-vocab logits
    release_gpu_memory()
    try:
        return layer_swap_kl(reference, built, windows)
    except (LayoutMismatch, torch.OutOfMemoryError) as err:
        _LOG.warning("layer-swap KL skipped for %s: %s", built.ref.repo_id, err)
        return {}
    finally:
        release_gpu_memory()


def _is_cuda_fatal(err: Exception) -> bool:
    """A CUDA runtime error that is not a plain out-of-memory leaves the context unusable."""
    return (
        isinstance(err, RuntimeError)
        and not isinstance(err, torch.OutOfMemoryError)
        and "CUDA error" in str(err)
    )


def _measurer(prompts: list[TokenIds], failures: list[Exception]) -> LayerMeasure:
    """Layer views for one quant, measured while the scoring has both models on the card.

    A view that cannot be measured (out of memory, a layout the probe cannot read) is recorded in
    `failures` and degrades the run to the headline report instead of failing the comparison."""
    probe_sha = _sha([",".join(map(str, p)) for p in prompts])

    def measure(reference: LoadedModel, quant: QuantSpec, built: LoadedModel) -> LayerDiff | None:
        try:
            # one meter per view: each holds both models plus its own working set
            with vram_stage(f"layers {quant.name} block-nmse"):
                per_module = measure_layer_diff(reference.module, built.module, prompts)
            with vram_stage(f"layers {quant.name} linear-nmse"):
                per_linear = measure_linear_diff(reference.module, built.module, prompts)
            with vram_stage(f"layers {quant.name} swap-kl"):
                swap_kl = _swap_kl(reference, built, prompts)
            diff = LayerDiff(
                probe_sha=probe_sha,
                source_sha=reference.ref.revision,
                build_sha=quant.model.revision,
                per_module=per_module,
                per_linear=per_linear,
                swap_kl=swap_kl,
            )
        except (PipelineError, ValueError, RuntimeError) as err:
            if _is_cuda_fatal(err):
                raise  # a poisoned CUDA context cannot score the next quant
            _LOG.exception("layer views skipped for %s", quant.name)
            release_gpu_memory()
            failures.append(err)
            return None
        _LOG.info("layer views measured for %s on %d probe windows", quant.name, len(prompts))
        return diff

    return measure


def _attempt(
    config: RunConfig, ctx: RunContext, prompts: list[TokenIds] | None
) -> tuple[EvalRun, list[Exception]]:
    failures: list[Exception] = []
    measure = None if prompts is None else _measurer(prompts, failures)
    return run_eval_detailed(config, ctx, measure), failures


def _run_eval_surviving_oom(
    config: RunConfig, ctx: RunContext, prompts: list[TokenIds] | None
) -> tuple[EvalRun, list[Exception]]:
    for attempt in range(1, OOM_RETRIES):
        try:
            return _attempt(config, ctx, prompts)
        except torch.OutOfMemoryError:
            _LOG.warning(
                "out of memory (attempt %d of %d), retry in %.0f s",
                attempt,
                OOM_RETRIES,
                OOM_WAIT_S,
            )
        # outside the except block: inside it the traceback still pins the failed attempt's model
        release_gpu_memory()
        time.sleep(OOM_WAIT_S)
    return _attempt(config, ctx, prompts)


def run_report(config: RunConfig, ctx: RunContext, directory: Path) -> Path:
    """Run the comparison and the layer views, write every report file, return report.md's path."""
    prompts = _probe(config, ctx) if ctx.layer_views else None
    run, failures = _run_eval_surviving_oom(config, ctx, prompts)
    writer = FileReport(directory)
    writer.clear_layer_views()
    report = writer.write(run.results)
    write_per_window(directory / PER_WINDOW_FILE, run.windows)
    verify_written(directory, REQUIRED_OUTPUTS)
    if prompts is None:
        return report
    if not run.layer_diffs:
        _LOG.error("layer views skipped for %s; the headline report stands", config.name)
        writer.note_layers_skipped(failures[0] if failures else ValueError("no layer views"))
        return report
    if failures:  # the quants that did measure keep their views
        _LOG.error(
            "layer views missing for %d quant(s) of %s: %s",
            len(failures),
            config.name,
            "; ".join(str(err) for err in failures),
        )
    return writer.write(run.results, run.layer_diffs)
