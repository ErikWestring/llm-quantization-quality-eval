"""run_all: every config in a suite, one report directory each, plus results/INDEX.md."""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from llm_quantization_quality_eval.adapters.platform.preflight import verify_written
from llm_quantization_quality_eval.adapters.report import LAYERS_CSV, write_index
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.demo import with_demo_quant
from llm_quantization_quality_eval.app.layer_views import REQUIRED_OUTPUTS
from llm_quantization_quality_eval.app.smoke import check_repos, smoke
from llm_quantization_quality_eval.app.wiring import run_and_write
from llm_quantization_quality_eval.core.platform.errors import (
    OutputMissing,
    PipelineError,
    SuiteFailed,
)
from llm_quantization_quality_eval.core.schema import RunConfig

__all__ = ["run_all", "run_suite"]

_LOG = logging.getLogger(__name__)


def _is_finished(config: RunConfig, directory: Path, layer_views: bool) -> bool:
    """True when `directory` holds a complete run of exactly this config.

    A results.json of another schema raises SchemaMismatch: an old-version folder is never
    overwritten. A folder missing an output file is not finished and is re-run, and so is one
    without layer views when this suite asks for them."""
    stored = directory / "results.json"
    if not stored.exists():
        return False
    if load_results(stored).config != config:
        return False
    if layer_views and not (directory / LAYERS_CSV).exists():
        return False
    try:
        verify_written(directory, REQUIRED_OUTPUTS)
    except OutputMissing:
        return False
    return True


def run_all(configs: Sequence[RunConfig], ctx: RunContext, out_root: Path) -> Path:
    """Run each config into `out_root/<name>/`, skipping finished ones; a failure does not stop the rest.

    The index is written whatever happened; failed configs are then reported in one SuiteFailed."""
    names = [c.name for c in configs]
    if len(set(names)) != len(names):
        raise ValueError(f"config names must be unique, got {names}")
    failed: list[str] = []
    try:
        for config in configs:
            directory = out_root / config.name
            try:
                if _is_finished(config, directory, ctx.layer_views):
                    _LOG.info("skip %s: finished, same config", config.name)
                    continue
                _LOG.info("run %s", config.name)
                _ = run_and_write(config, with_demo_quant(config, ctx), out_root)
            except (PipelineError, ValueError, OSError, RuntimeError):
                _LOG.exception("config %s failed", config.name)
                failed.append(config.name)
    finally:
        index = write_index(out_root)
    if failed:
        raise SuiteFailed(f"{len(failed)} of {len(configs)} configs failed: {', '.join(failed)}")
    return index


def run_suite(
    configs: Sequence[RunConfig],
    ctx: RunContext,
    out_root: Path,
    check_gated: Callable[[str], None],
) -> Path:
    """Smoke every config first so a broken one stops the suite in seconds, then run them all.

    Every config's repos pass the gated check before the first smoke loads a model, so a gated
    repo in a later config costs no model work."""
    for config in configs:
        check_repos(config, check_gated)
    for config in configs:
        _ = smoke(config, ctx.models, ctx.corpora, check_gated)
    return run_all(configs, ctx, out_root)
