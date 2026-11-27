"""CPU demo: score a locally made int4 round-trip of the reference, no quant download needed."""

import logging
from dataclasses import replace
from pathlib import Path

import torch

from llm_quantization_quality_eval.adapters.quantize.rtn_int4 import fake_quantize_int4
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.layer_views import run_report
from llm_quantization_quality_eval.core.platform.errors import ConfigError, SmokeFailed
from llm_quantization_quality_eval.core.ports import LoadedModel, ModelPort
from llm_quantization_quality_eval.core.schema import ModelRef, RunConfig

__all__ = ["DEMO_INT4_REPO", "DemoModels", "run_demo", "run_selfcheck", "with_demo_quant"]

_LOG = logging.getLogger(__name__)
DEMO_INT4_REPO = "local/rtn-int4"
# A deterministic fp32 reference re-run scores at the measurement resolution; anything above this
# is a pipeline fault, not noise.
_SELFCHECK_FLOOR_NATS = 1e-5


class DemoModels:
    """ModelPort that serves the demo quant by int4-rounding the reference, else defers to `inner`."""

    def __init__(self, inner: ModelPort, reference: ModelRef) -> None:
        self._inner: ModelPort = inner
        self._reference: ModelRef = reference

    def load(self, ref: ModelRef) -> LoadedModel:
        if ref.repo_id != DEMO_INT4_REPO:
            return self._inner.load(ref)
        base = self._inner.load(self._reference)
        changed = fake_quantize_int4(base.module)
        if changed == 0:
            raise ConfigError(f"{self._reference.repo_id} has no Linear layers to quantize")
        _LOG.info("int4 round trip applied to %d Linear layers", changed)
        return LoadedModel(
            ref=ref,
            directory=base.directory,
            module=base.module,
            size_bytes=None,
            param_count=base.param_count,
        )

    def forward_logprobs(
        self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        return self._inner.forward_logprobs(model, window, batch_size)


def run_selfcheck(config: RunConfig, ctx: RunContext, out_dir: Path) -> None:
    """The four smoke checks on the demo run: KL(ref||ref) = 0, KL(ref||quant) > 0, results.json
    validates, report.md exists. Raises SmokeFailed naming the first check that fails."""
    report = run_demo(config, ctx, out_dir)
    if not report.is_file():
        raise SmokeFailed(f"report.md was not written to {report}")
    results = load_results(report.parent / "results.json")
    for corpus, floor in results.floors.items():
        if floor.estimate > _SELFCHECK_FLOOR_NATS:
            raise SmokeFailed(f"KL(ref||ref) on {corpus.value} = {floor.estimate:g}, expected 0")
    for quant in results.quants:
        for corpus, score in quant.scores.items():
            if score.mean_kl.estimate <= 0:
                raise SmokeFailed(f"KL(ref||{quant.quant.name}) on {corpus.value} is not above 0")


def with_demo_quant(config: RunConfig, ctx: RunContext) -> RunContext:
    """`ctx` with the demo int4 quant servable when `config` names it; otherwise `ctx` unchanged.

    Every entry point that runs a config calls this, so `qeval run configs/demo-cpu.toml` works
    like `qeval demo` instead of looking the in-process quant up on the Hub."""
    if all(quant.model.repo_id != DEMO_INT4_REPO for quant in config.quants):
        return ctx
    return replace(ctx, models=DemoModels(ctx.models, config.reference))


def run_demo(config: RunConfig, ctx: RunContext, out_dir: Path) -> Path:
    """Run `config` with the demo int4 quant available, write the report, return report.md."""
    return run_report(config, with_demo_quant(config, ctx), out_dir)
