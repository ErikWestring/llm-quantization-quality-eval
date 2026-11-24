"""Run configuration schema: what a comparison is, validated before anything downloads."""

import re
from enum import StrEnum
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from llm_quantization_quality_eval.core.scoring.bootstrap_ci import MIN_SUBSETS

__all__ = [
    "CorpusName",
    "CorpusRef",
    "Dtype",
    "EnvInfo",
    "EvalProtocol",
    "ModelRef",
    "QuantSpec",
    "RunConfig",
]

_SHA_RE = re.compile(r"[0-9a-f]{40}")
UNKNOWN_CALIBRATION = "unknown"


class _Frozen(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class Dtype(StrEnum):
    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"


class CorpusName(StrEnum):
    WIKITEXT2 = "wikitext2"
    C4 = "c4"
    PYTHON = "python"


class EvalProtocol(_Frozen):
    ctx: int
    stride: int
    tokens: int
    top_k: int
    dtype: Dtype
    seed: int
    # windows per corpus that also get a full-vocabulary reference trace and an exact-KL check (0 = off)
    exact_windows: int = 0

    @model_validator(mode="after")
    def _positive_and_fitting(self) -> Self:
        if self.exact_windows < 0:
            raise ValueError(f"exact_windows must be >= 0, got {self.exact_windows}")
        for name in ("ctx", "stride", "tokens", "top_k"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.stride > self.ctx:
            raise ValueError(
                f"stride {self.stride} exceeds ctx {self.ctx}: windows would skip tokens"
            )
        if self.tokens < self.ctx:
            raise ValueError(f"tokens {self.tokens} is below ctx {self.ctx}: no full window")
        return self

    @property
    def n_windows(self) -> int:
        """Full windows of `ctx` tokens every `stride` tokens over `tokens` (as the corpus cuts them)."""
        return (self.tokens - self.ctx) // self.stride + 1


def _require_sha(value: str) -> str:
    if not _SHA_RE.fullmatch(value):
        raise ValueError(f"revision must be a full 40-hex commit SHA, got {value!r}")
    return value


class _Pinned(_Frozen):
    """A Hub artifact addressed by repo and an exact commit; a branch or tag name is refused."""

    repo_id: str
    revision: str

    @field_validator("revision")
    @classmethod
    def _full_sha(cls, value: str) -> str:
        return _require_sha(value)


class ModelRef(_Pinned):
    pass


class CorpusRef(_Pinned):
    name: CorpusName
    config: str | None = None
    split: str


class QuantSpec(_Frozen):
    name: str
    model: ModelRef
    calibration_set: str = UNKNOWN_CALIBRATION


class RunConfig(_Frozen):
    name: str
    reference: ModelRef
    quants: tuple[QuantSpec, ...]
    corpora: tuple[CorpusRef, ...]
    protocol: EvalProtocol

    @model_validator(mode="after")
    def _distinct_arms(self) -> Self:
        names = [q.name for q in self.quants]
        if not names:
            raise ValueError("a run needs at least one quant")
        if len(set(names)) != len(names):
            raise ValueError(f"quant names must be unique, got {names}")
        if not self.corpora:
            raise ValueError("a run needs at least one corpus")
        n_windows = self.protocol.n_windows
        if n_windows < MIN_SUBSETS:
            raise ValueError(
                f"{n_windows} windows per corpus; the bootstrap interval needs at least {MIN_SUBSETS}"
                + " (raise tokens or lower ctx/stride)"
            )
        return self


class EnvInfo(_Frozen):
    """Where a result was measured; None means the probe does not apply (no git checkout, no GPU)."""

    git_sha: str | None
    git_dirty: bool | None
    python: str
    torch: str
    transformers: str
    cuda: str | None
    gpu: str | None
    driver: str | None
