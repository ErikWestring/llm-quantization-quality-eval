"""per_window.parquet: every window's KL, top-1 agreement and NLL, so a report regenerates without a GPU."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from llm_quantization_quality_eval.adapters.platform.atomic_write import partial_path
from llm_quantization_quality_eval.core.platform.errors import SchemaMismatch

__all__ = ["WindowRow", "read_per_window", "write_per_window"]

_SCHEMA = pa.schema(
    [
        ("arm", pa.string()),
        ("corpus", pa.string()),
        ("window", pa.int32()),
        ("kl", pa.float64()),
        ("top1", pa.float64()),
        ("nll", pa.float64()),
    ]
)


class WindowRow:
    """One (arm, corpus) block of per-window values, all arrays of the same length."""

    def __init__(
        self,
        arm: str,
        corpus: str,
        kl: NDArray[np.float64],
        top1: NDArray[np.float64],
        nll: NDArray[np.float64],
    ) -> None:
        if not (len(kl) == len(top1) == len(nll)):
            raise ValueError(f"{arm}/{corpus}: kl, top1 and nll differ in length")
        self.arm: str = arm
        self.corpus: str = corpus
        self.kl: NDArray[np.float64] = kl
        self.top1: NDArray[np.float64] = top1
        self.nll: NDArray[np.float64] = nll


def write_per_window(path: Path, rows: list[WindowRow]) -> None:
    """Write `rows` to `path` (via a temp file, so a crash leaves no half-written parquet)."""
    if not rows:
        raise ValueError("no per-window rows to write")
    table = pa.table(
        {
            "arm": [r.arm for r in rows for _ in range(len(r.kl))],
            "corpus": [r.corpus for r in rows for _ in range(len(r.kl))],
            "window": [i for r in rows for i in range(len(r.kl))],
            "kl": np.concatenate([r.kl for r in rows]),
            "top1": np.concatenate([r.top1 for r in rows]),
            "nll": np.concatenate([r.nll for r in rows]),
        },
        schema=_SCHEMA,
    )
    partial = partial_path(path)
    try:
        pq.write_table(table, partial)
        _ = partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def read_per_window(path: Path) -> dict[tuple[str, str], WindowRow]:
    """(arm, corpus) -> its per-window arrays; a file with the wrong columns is a SchemaMismatch."""
    try:
        table = pq.read_table(path)
    except (OSError, pa.ArrowException) as err:
        raise SchemaMismatch(f"{path}: {err}") from err
    if table.schema.names != _SCHEMA.names:
        raise SchemaMismatch(f"{path}: columns {table.schema.names}, expected {_SCHEMA.names}")
    frame = table.to_pydict()
    blocks: dict[tuple[str, str], list[int]] = {}
    for i, key in enumerate(zip(frame["arm"], frame["corpus"], strict=True)):
        blocks.setdefault(key, []).append(i)
    return {
        key: WindowRow(
            key[0],
            key[1],
            np.array([frame["kl"][i] for i in idx], dtype=np.float64),
            np.array([frame["top1"][i] for i in idx], dtype=np.float64),
            np.array([frame["nll"][i] for i in idx], dtype=np.float64),
        )
        for key, idx in blocks.items()
    }
