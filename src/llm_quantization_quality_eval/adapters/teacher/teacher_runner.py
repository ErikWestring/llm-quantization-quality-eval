"""Teacher cache host-storage pre-flight.

The pre-flight refuses before any forward when the computed cache size exceeds the free host storage or the
free storage cannot be read.
"""

import shutil
from pathlib import Path
from typing import Final

from llm_quantization_quality_eval.core.scoring.judge_errors import HostStorageInsufficient

__all__ = ["cache_bytes", "require_host_storage"]

# per cached position: top_k int64 ids + top_k float32 log-probs + one float32 tail mass
_ID_BYTES: Final = 8
_LOGPROB_BYTES: Final = 4
_TAIL_BYTES: Final = 4


def cache_bytes(positions: int, top_k: int) -> int:
    return positions * (top_k * (_ID_BYTES + _LOGPROB_BYTES) + _TAIL_BYTES)


def require_host_storage(root: Path, needed_bytes: int) -> None:
    """Raise HostStorageInsufficient when `needed_bytes` exceed the free space under `root`, or it is unreadable."""
    try:
        free_bytes = shutil.disk_usage(root).free
    except OSError as error:
        raise HostStorageInsufficient(
            f"free storage under {root} is unreadable: {error}"
        ) from error
    if needed_bytes > free_bytes:
        raise HostStorageInsufficient(
            f"teacher cache needs {needed_bytes} bytes, {root} has {free_bytes} free"
        )
