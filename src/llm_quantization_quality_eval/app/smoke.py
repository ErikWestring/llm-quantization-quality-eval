"""smoke: a few seconds' check that a config can run, before spending an hour on it."""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
from pydantic import BaseModel

from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.demo import DEMO_INT4_REPO
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.ports import CorpusPort, ModelPort
from llm_quantization_quality_eval.core.results import Results
from llm_quantization_quality_eval.core.schema import RunConfig

__all__ = ["SMOKE_CTX", "SMOKE_TOKENS", "SmokeReport", "check_repos", "smoke", "smoke_comparison"]

_LOG = logging.getLogger(__name__)
_NORMALISATION_TOLERANCE = 1e-3
# 2048 tokens in windows of 64 give 32 windows, just over the 30 the bootstrap interval needs.
SMOKE_CTX = 64
SMOKE_TOKENS = 2048


def _validated_copy[M: BaseModel](model: M, **changes: object) -> M:
    """`model` with `changes` applied and re-validated; `model_copy(update=)` would skip validation."""
    return type(model).model_validate({**dict(model), **changes})


@dataclass(frozen=True)
class SmokeReport:
    positions: int
    vocab: int
    max_normalisation_error: float


def check_repos(config: RunConfig, check_gated: Callable[[str], None]) -> None:
    """Check the reference first, then each quant in config order, so the first refusal is stable.

    The demo int4 quant is built in-process from the reference, so it has no Hub repo to check.
    """
    repos = dict.fromkeys([config.reference.repo_id, *(q.model.repo_id for q in config.quants)])
    for repo_id in repos:
        if repo_id == DEMO_INT4_REPO:
            continue
        check_gated(repo_id)


def smoke(
    config: RunConfig,
    models: ModelPort,
    corpora: CorpusPort,
    check_gated: Callable[[str], None],
) -> SmokeReport:
    """Refuse gated repos, load the reference, score one window of the first corpus, check the maths."""
    check_repos(config, check_gated)
    protocol = _validated_copy(config.protocol, tokens=config.protocol.ctx)
    window = corpora.windows(config.corpora[0], config.reference.repo_id, protocol)[0]
    logprobs = models.forward_logprobs(models.load(config.reference), window)
    if not bool(torch.isfinite(logprobs).all()):
        raise ConfigError("the reference produced non-finite log-probs")
    error = float((logprobs.exp().sum(-1) - 1.0).abs().max())
    if error > _NORMALISATION_TOLERANCE:
        raise ConfigError(f"log-probs do not normalise (max error {error:.2e})")
    _LOG.info("smoke ok: %d positions, vocab %d", logprobs.shape[0], logprobs.shape[1])
    return SmokeReport(logprobs.shape[0], logprobs.shape[1], error)


def smoke_comparison(config: RunConfig, ctx: RunContext) -> Results:
    """One real mini comparison: the first quant on the first corpus over 2k tokens.

    Catches what the one-window smoke cannot: a quant that will not load, a cache that will not
    round-trip, a KL that is zero or not finite. Raises ConfigError if the scores are not usable."""
    protocol = _validated_copy(
        config.protocol, ctx=SMOKE_CTX, stride=SMOKE_CTX, tokens=SMOKE_TOKENS
    )
    mini = _validated_copy(
        config,
        name=f"{config.name}-smoke",
        quants=config.quants[:1],
        corpora=config.corpora[:1],
        protocol=protocol,
    )
    results = run_eval(mini, ctx)
    mean_kl = results.quants[0].scores[mini.corpora[0].name].mean_kl.estimate
    if not mean_kl > 0.0:
        raise ConfigError(f"{mini.quants[0].name} scored KL {mean_kl}: identical to the reference?")
    _LOG.info("smoke comparison ok: %s mean KL %.5f", mini.quants[0].name, mean_kl)
    return results
