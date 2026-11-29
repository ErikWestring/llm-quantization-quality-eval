"""Run configuration schema: what a comparison is, validated before anything downloads."""

import re
from enum import StrEnum
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, PositiveFloat, field_validator, model_validator

from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import MIN_SUBSETS

__all__ = [
    "DEMO_INT4_REPO",
    "REFERENCE_AA_ARM",
    "CorpusName",
    "CorpusRef",
    "Dtype",
    "EnvInfo",
    "EvalProtocol",
    "Frozen",
    "HardwareNeed",
    "KlMethod",
    "ModelRef",
    "QuantSpec",
    "RunConfig",
    "require_bootstrap_windows",
]

_SHA_RE = re.compile(r"[0-9a-f]{40}")
_RUN_NAME_RE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")
UNKNOWN_CALIBRATION = "unknown"
# The demo's int4 quant is built in-process from the reference: no Hub repo stands behind this id.
DEMO_INT4_REPO = "local/rtn-int4"
REFERENCE_AA_ARM = "reference-aa"  # the A/A repeat of the reference in per_window.parquet


def require_bootstrap_windows(corpus: "CorpusName", n_windows: int) -> None:
    """Raise ConfigError when a corpus yielded too few windows for the bootstrap interval.

    The protocol check covers the windows asked for; this one covers the windows a corpus gave."""
    if n_windows < MIN_SUBSETS:
        raise ConfigError(
            f"{corpus.value} gave {n_windows} windows; the bootstrap interval needs at least"
            + f" {MIN_SUBSETS} (lower tokens, ctx or stride)"
        )


class Frozen(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class Dtype(StrEnum):
    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"


class CorpusName(StrEnum):
    WIKITEXT2 = "wikitext2"
    C4 = "c4"
    PYTHON = "python"
    # User-chosen prompt sets: a Hub dataset of prompts or chats, and a private local file.
    PROMPTS = "prompts"
    PRIVATE_PROMPTS = "private-prompts"


class KlMethod(StrEnum):
    """How each token's KL(P||Q) is computed.

    TOPK (default) sums over the reference's top_k tokens plus one tail bucket: a lower bound on
    FULL that keeps the ranking of builds, cheap enough for any recipe.
    FULL sums over the whole vocabulary, the textbook definition (llama.cpp --kl-divergence); it
    needs about 64 GB of scratch disk per corpus."""

    FULL = "full"
    TOPK = "topk"


class EvalProtocol(Frozen):
    ctx: int
    stride: int
    tokens: int
    top_k: int
    dtype: Dtype
    seed: int
    # windows per corpus that also get a full-vocabulary reference trace and an exact-KL check (0 = off)
    exact_windows: int = 0
    kl_method: KlMethod = KlMethod.TOPK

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
        if self.stride < self.ctx:
            raise ValueError(
                f"stride {self.stride} is below ctx {self.ctx}: overlapping windows are not"
                + " independent, so the bootstrap interval would be too narrow"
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


class _Pinned(Frozen):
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
    """A pinned text source. For `private-prompts`, repo_id is a local file path and revision is
    that file's sha1, so a changed file is refused like a moved Hub commit."""

    name: CorpusName
    config: str | None = None
    column: str | None = None  # prompt sets: the column to read; None detects it
    split: str


class QuantSpec(Frozen):
    name: str
    model: ModelRef
    calibration_set: str = UNKNOWN_CALIBRATION

    @field_validator("name")
    @classmethod
    def _printable_unreserved_name(cls, value: str) -> str:
        """The name is a table cell, a parquet arm and a csv key: no pipe, no control character, and
        never the A/A arm's name, whose rows it would merge with."""
        if not value.strip() or not value.isprintable() or "|" in value:
            raise ValueError(f"quant name {value!r} must be non-blank printable text without '|'")
        if value == REFERENCE_AA_ARM:
            raise ValueError(f"quant name {value!r} is reserved for the reference's A/A repeat")
        return value


class HardwareNeed(Frozen):
    """Peak GPU memory and host RAM a recipe measured on a real run, for the preflight check."""

    vram_gib: PositiveFloat
    ram_gib: PositiveFloat


class RunConfig(Frozen):
    name: str
    reference: ModelRef
    quants: tuple[QuantSpec, ...]
    corpora: tuple[CorpusRef, ...]
    protocol: EvalProtocol
    hardware: HardwareNeed | None = None

    @field_validator("name")
    @classmethod
    def _safe_dir_name(cls, value: str) -> str:
        """The name is the run's directory under --out, so it must stay one plain path component."""
        if not _RUN_NAME_RE.fullmatch(value):
            raise ValueError(
                f"run name {value!r} must be letters, digits, '.', '_' or '-' and not start"
                + " with '.' (it names the report directory)"
            )
        return value

    @model_validator(mode="after")
    def _distinct_arms(self) -> Self:
        names = [q.name for q in self.quants]
        if not names:
            raise ValueError("a run needs at least one quant")
        if len(set(names)) != len(names):
            raise ValueError(f"quant names must be unique, got {names}")
        if not self.corpora:
            raise ValueError("a run needs at least one corpus")
        corpus_names = [c.name.value for c in self.corpora]
        if len(set(corpus_names)) != len(corpus_names):
            raise ValueError(
                f"corpus names must be unique (results are keyed by name), got {corpus_names}"
            )
        n_windows = self.protocol.n_windows
        if n_windows < MIN_SUBSETS:
            raise ValueError(
                f"{n_windows} windows per corpus; the bootstrap interval needs at least {MIN_SUBSETS}"
                + " (raise tokens or lower ctx/stride)"
            )
        return self


class EnvInfo(Frozen):
    """Where a result was measured; None means the probe does not apply (no git checkout, no GPU)."""

    git_sha: str | None
    git_dirty: bool | None
    python: str
    torch: str
    transformers: str
    cuda: str | None
    gpu: str | None
    driver: str | None
