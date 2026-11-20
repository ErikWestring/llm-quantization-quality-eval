"""Data shapes of the judging path. Pure data, no behaviour."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import NewType

__all__ = [
    "BenchId",
    "Bucket",
    "CacheKey",
    "Category",
    "CellRef",
    "ControlResult",
    "CorpusVersion",
    "KlTop1",
    "MetricId",
    "ModelId",
    "NoiseFloor",
    "Report",
    "RunSpec",
    "ShardId",
    "SplitName",
    "TeacherCache",
    "TeacherIdentity",
    "TokenIds",
]

ModelId = NewType("ModelId", str)
Category = NewType("Category", str)
Bucket = NewType("Bucket", str)
MetricId = NewType("MetricId", str)
CorpusVersion = NewType("CorpusVersion", str)
ShardId = NewType("ShardId", str)
CacheKey = NewType("CacheKey", str)
BenchId = NewType("BenchId", str)
TokenIds = tuple[int, ...]


class SplitName(StrEnum):
    DEV_B = "dev_b"
    TEST = "test"


@dataclass(frozen=True)
class TeacherIdentity:
    """What pins a teacher cache: the model, its weights and tokenizer, and the corpus."""

    model: ModelId
    corpus_version: CorpusVersion
    tokenizer_hash: str
    model_hash: str


@dataclass(frozen=True)
class CellRef:
    category: Category
    bucket: Bucket
    metric: MetricId


@dataclass(frozen=True)
class RunSpec:
    """One repeat run of a floor measurement; the batch and kernel are what may differ.

    `values[i]` is the metric on item i, which belongs to cell `cells[i]`.
    """

    prompts_hash: str
    sampling: str
    weights_hash: str
    batch: int
    kernel: str
    cells: tuple[CellRef, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.cells) != len(self.values):
            raise ValueError(f"{len(self.cells)} cells for {len(self.values)} values")
        bad = [
            cell for cell, value in zip(self.cells, self.values, strict=True) if not isfinite(value)
        ]
        if bad:
            raise ValueError(f"non-finite values for {len(bad)} cells, first {bad[0]}")


@dataclass(frozen=True)
class NoiseFloor:
    """Stored; a shape change bumps the version."""

    reference_weights_hash: str
    reference_precision: str
    per_cell: tuple[tuple[CellRef, float], ...]
    n: int
    batch_and_kernel: tuple[tuple[int, str], ...]
    schema_version: int = 1


@dataclass(frozen=True)
class ControlResult:
    k0_floor: float
    teacher_agrees: bool


@dataclass(frozen=True)
class KlTop1:
    kl: float
    top1: float
    n_tokens: int
    n_docs: int
    low_mass_share: float
    kl_lo: float  # 95% BCa bounds of kl over docs; [0, inf) when too few docs for an interval
    kl_hi: float


@dataclass(frozen=True)
class TeacherCache:
    """Top tokens plus tail mass per position; a shape change rejects and rebuilds it."""

    key: CacheKey
    root: Path
    top_k: int


@dataclass(frozen=True)
class Report:
    path: Path
    layers_named: tuple[str, ...]
