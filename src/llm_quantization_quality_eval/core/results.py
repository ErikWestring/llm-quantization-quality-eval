"""Result schema: what one comparison run measured, validated on write and on read."""

from typing import cast

from pydantic import model_validator

from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    EnvInfo,
    Frozen,
    QuantSpec,
    RunConfig,
)

__all__ = [
    "RESULTS_SCHEMA_VERSION",
    "CorpusScore",
    "ExactCheck",
    "Interval",
    "QuantResult",
    "Results",
    "results_json_schema",
]

RESULTS_SCHEMA_VERSION = 5


class Interval(Frozen):
    """A point estimate with its 95% bootstrap interval; low <= estimate <= high."""

    estimate: float
    low: float
    high: float

    @model_validator(mode="after")
    def _ordered(self) -> "Interval":
        if not self.low <= self.estimate <= self.high:
            raise ValueError(f"interval not ordered: {self.low} <= {self.estimate} <= {self.high}")
        return self


class ExactCheck(Frozen):
    """Mean KL over `windows` windows, measured two ways against a full-vocabulary trace.

    `full_kl` is the exact KL over every token; `topk_kl` is the top-k + tail estimate on the same
    windows, a lower bound on it. `full_kl - topk_kl` is what the top-k approximation leaves out.
    Under `KlMethod.FULL` it covers every window; under `KlMethod.TOPK` the first `exact_windows`."""

    windows: int
    full_kl: float
    topk_kl: float


class CorpusScore(Frozen):
    mean_kl: Interval
    median_kl: float
    p99_kl: float
    p999_kl: float
    max_kl: float
    same_top_p: Interval
    delta_ppl: Interval
    times_floor: float
    exact: ExactCheck | None = None


class QuantResult(Frozen):
    quant: QuantSpec
    size_bytes: int | None  # text weights on file; None when no checkpoint exists (the CPU demo)
    scores: dict[CorpusName, CorpusScore]
    calibration_overlap: tuple[CorpusName, ...]


class Results(Frozen):
    schema_version: int
    reference_params: int  # weights in the reference; the divisor of every quant's bits per weight
    config: RunConfig
    env: EnvInfo
    floors: dict[CorpusName, Interval]
    quants: tuple[QuantResult, ...]
    caveats: tuple[str, ...]

    @model_validator(mode="after")
    def _consistent(self) -> "Results":
        if self.schema_version != RESULTS_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version {self.schema_version}, expected {RESULTS_SCHEMA_VERSION}"
            )
        wanted = [q.name for q in self.config.quants]
        got = [r.quant.name for r in self.quants]
        if got != wanted:
            raise ValueError(f"quant results {got} do not follow the config's quants {wanted}")
        corpora = {c.name for c in self.config.corpora}
        if set(self.floors) != corpora:
            raise ValueError(f"floors cover {sorted(self.floors)}, config {sorted(corpora)}")
        for result in self.quants:
            if set(result.scores) != corpora:
                raise ValueError(
                    f"{result.quant.name}: scores cover {sorted(result.scores)}, config {sorted(corpora)}"
                )
        return self


def results_json_schema() -> dict[str, object]:
    """The JSON Schema of results.json, for the docs and the smoke check."""
    return cast(dict[str, object], Results.model_json_schema())
