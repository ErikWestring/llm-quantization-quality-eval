"""wiring: build the real ports (Hugging Face models and corpora) a CLI run needs."""

import logging
import os
from collections.abc import Sequence
from pathlib import Path

from llm_quantization_quality_eval.adapters.config_loader import load_config, load_suite
from llm_quantization_quality_eval.adapters.corpus import HfCorpus
from llm_quantization_quality_eval.adapters.env import capture_env
from llm_quantization_quality_eval.adapters.hf_model import HfModel, check_gated
from llm_quantization_quality_eval.adapters.platform.gpu_check import check_gpu
from llm_quantization_quality_eval.adapters.platform.preflight import ensure_writable_dir
from llm_quantization_quality_eval.adapters.platform.resources import check_room
from llm_quantization_quality_eval.adapters.report import FileReport, write_failed_report
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.layer_views import run_report
from llm_quantization_quality_eval.app.logging_setup import run_event_log
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.results import Results
from llm_quantization_quality_eval.core.schema import DEMO_INT4_REPO, RunConfig

__all__ = [
    "build_context",
    "build_suite_context",
    "check_repo_access",
    "check_resources",
    "describe_gpu",
    "load_config",
    "load_results",
    "load_suite",
    "pick_device",
    "prepare_dirs",
    "render_report",
    "run_and_write",
]

_LOG = logging.getLogger(__name__)


def render_report(results: Results, out_dir: Path) -> Path:
    """Write the report for already-computed `results` into `out_dir`."""
    return FileReport(out_dir).write(results)


def check_repo_access(repo_id: str) -> None:
    """Refuse a gated Hugging Face repo (the real access check the CLI passes to the use cases)."""
    check_gated(repo_id)


def run_and_write(config: RunConfig, context: RunContext, out_dir: Path) -> Path:
    """Run one comparison and write its report under `out_dir / config.name`.

    A failed run writes FAILED.md there and re-raises, so the error still reaches the CLI."""
    run_dir = out_dir / config.name
    if isinstance(context.models, HfModel):
        _ = context.models.prefetch([config.reference, *(q.model for q in config.quants)])
    try:
        with run_event_log(run_dir / "run.jsonl"):
            report = run_report(config, context, run_dir)
    except Exception as error:
        _ = write_failed_report(run_dir, config.name, error)
        raise
    (run_dir / "FAILED.md").unlink(missing_ok=True)
    return report


def prepare_dirs(out_dir: Path | None, cache_root: Path) -> None:
    """Before any model loads: the cache and (when the command writes one) output dir are writable."""
    ensure_writable_dir(cache_root, "cache")
    if out_dir is not None:
        ensure_writable_dir(out_dir, "output")


def pick_device() -> str:
    """cuda when a usable GPU is present, cpu when there is none; a GPU that is present but unusable
    raises GpuUnusable rather than quietly running a GPU recipe on the CPU.

    Before the first allocation it asks the allocator for expandable segments: a model near the
    card's capacity (Gemma's 2 GiB fp32 logits) otherwise dies of fragmentation."""
    _ = os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    gpu = check_gpu()
    if gpu is None:
        return "cpu"
    if not gpu.native_bf16:
        _LOG.warning("%s: a bf16 recipe runs slower here and may not match results/", gpu.line())
    return "cuda"


def describe_gpu() -> str:
    """One line for a dry run: the GPU a run would use, or that it would use the CPU."""
    gpu = check_gpu()
    return (
        "gpu: none, a run uses the CPU (only demo-cpu is sized for that)"
        if gpu is None
        else gpu.line()
    )


def check_resources(config: RunConfig, dry_run: bool = False) -> list[str]:
    """Before any download: disk, GPU memory and RAM against the recipe's measured need.

    Raises ResourceShortfall when the run could never finish, except in a dry run, which reports
    it; a shortfall the run can outlast (a busy card, RAM in use) is logged as a warning. Returns
    one line per resource."""
    device = "cpu" if check_gpu() is None else "cuda"
    # the demo int4 quant is built in-process from the reference: it has no Hub repo to size
    refs = [
        config.reference,
        *(q.model for q in config.quants if q.model.repo_id != DEMO_INT4_REPO),
    ]
    lines = check_room(config.hardware, refs, device, refuse=not dry_run)
    for line in lines:
        if line.short or line.fatal:
            _LOG.warning("%s: %s", config.name, line.text)
    return [line.text for line in lines]


def build_suite_context(
    configs: Sequence[RunConfig], cache_root: Path, layer_views: bool = False
) -> RunContext:
    """One context for a suite; refuses configs whose protocols load models in different dtypes."""
    dtypes = {config.protocol.dtype for config in configs}
    if len(dtypes) > 1:
        raise ConfigError(f"suite configs disagree on dtype: {sorted(str(d) for d in dtypes)}")
    return build_context(configs[0], cache_root, layer_views)


def build_context(config: RunConfig, cache_root: Path, layer_views: bool = False) -> RunContext:
    """Real ports for `config`: the model dtype comes from its protocol, the device from the host."""
    return RunContext(
        models=HfModel(config.protocol.dtype, pick_device()),
        corpora=HfCorpus(),
        cache_root=cache_root,
        env=capture_env(),
        layer_views=layer_views,
    )
