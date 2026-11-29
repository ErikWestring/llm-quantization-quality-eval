"""Full-vocabulary reference traces on disk: the exact-KL companion of the top-k teacher cache.

One safetensors file per (cache key, corpus, window) holding the reference's float32 log-probs
[T, V]. The file metadata carries a digest of the window's token ids, so a trace made from other
tokens raises CacheMismatch instead of being scored against. Traces are large (a 262k-vocab model is
~1 GB per 1024-token window), so callers keep the window count small and `drop` them after scoring."""

import hashlib
import os
import shutil
import socket
import uuid
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from llm_quantization_quality_eval.adapters.platform.atomic_write import partial_path, pid_alive
from llm_quantization_quality_eval.adapters.teacher.teacher_cache import tokens_digest
from llm_quantization_quality_eval.adapters.teacher.teacher_runner import require_host_storage
from llm_quantization_quality_eval.core.scoring.judge_errors import CacheMismatch, NoTeacherCache
from llm_quantization_quality_eval.core.scoring.judge_models import CacheKey, ShardId

__all__ = ["FullTraceStore"]

_FLOAT32_BYTES = 4
_LOGPROB_DIMS = 2  # [tokens, vocabulary]
_TENSOR = "logprobs"
_DIGEST = "tokens_sha256"


def _require_trace_shape(path: Path, trace: torch.Tensor, positions: int) -> None:
    """A trace is float32 [positions, V]; anything else was not written by `save` for this window."""
    if trace.dtype != torch.float32 or trace.ndim != _LOGPROB_DIMS or trace.shape[0] != positions:
        raise CacheMismatch(
            f"trace {path} is {trace.dtype} {tuple(trace.shape)}, expected float32"
            + f" [{positions}, V]"
        )


def host_stamp() -> str:
    """A short stamp of this machine's name: a pid means something only on the host that owns it."""
    return hashlib.sha1(socket.gethostname().encode(), usedforsecurity=False).hexdigest()[:8]


class FullTraceStore:
    """Writes, reads and drops the full-vocabulary traces under `<root>/full/<store id>/`.

    Each store owns its directory: traces live for one run, so two runs on one cache with the
    same reference and corpus never read or drop each other's files."""

    def __init__(self, root: Path) -> None:
        self._root: Path = (
            root / "full" / f"run-{os.getpid()}-{uuid.uuid4().hex[:12]}-{host_stamp()}"
        )

    def require_space(self, windows: int, positions: int, vocab_size: int) -> None:
        """Raise HostStorageInsufficient unless `windows` traces of [positions, vocab_size] fit on disk."""
        self._sweep_dead_runs()
        self._root.mkdir(parents=True, exist_ok=True)
        require_host_storage(self._root, windows * positions * vocab_size * _FLOAT32_BYTES)

    def _sweep_dead_runs(self) -> None:
        """Free the traces of runs on this host that were killed (their pid is gone) before they
        could drop them. A run stamped with another host, or an unstamped folder, is left alone:
        its pid cannot be checked from here (shared cache, container)."""
        host = host_stamp()
        for leftover in self._root.parent.glob("run-*"):
            _, pid, _, owner = [*leftover.name.split("-"), "", "", ""][:4]
            if owner == host and pid.isdigit() and not pid_alive(int(pid)):
                shutil.rmtree(leftover, ignore_errors=True)

    def _path(self, key: CacheKey, shard: ShardId, index: int) -> Path:
        return self._root / key / f"{shard}-{index}.safetensors"

    def save(
        self,
        key: CacheKey,
        shard: ShardId,
        index: int,
        token_ids: Sequence[int],
        logprobs: torch.Tensor,
    ) -> None:
        """Write one window's float32 log-probs [T, V] atomically."""
        if logprobs.dtype != torch.float32 or logprobs.ndim != _LOGPROB_DIMS:
            raise ValueError(
                f"a trace is float32 [T, V], got {logprobs.dtype} {tuple(logprobs.shape)}"
            )
        if logprobs.shape[0] != len(token_ids) - 1:
            raise ValueError(
                f"a trace has one row per predicted token: {len(token_ids) - 1} expected,"
                + f" got {logprobs.shape[0]}"
            )
        path = self._path(key, shard, index)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = partial_path(path)
        try:
            save_file(
                {_TENSOR: logprobs.cpu().contiguous()},
                str(partial),
                metadata={_DIGEST: tokens_digest([token_ids])},
            )
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)

    def load(
        self, key: CacheKey, shard: ShardId, index: int, token_ids: Sequence[int]
    ) -> torch.Tensor:
        """The window's trace; NoTeacherCache when missing, CacheMismatch when made from other tokens."""
        path = self._path(key, shard, index)
        if not path.exists():
            raise NoTeacherCache(f"no full-vocabulary trace at {path}")
        try:
            with safe_open(str(path), framework="pt") as handle:
                stored = (handle.metadata() or {}).get(_DIGEST)
                if stored != tokens_digest([token_ids]):
                    raise CacheMismatch(f"trace {path} was made from other tokens")
                trace = handle.get_tensor(_TENSOR)
        except (SafetensorError, OSError, RuntimeError) as err:
            raise CacheMismatch(f"trace {path} is damaged ({err}); drop it and rebuild") from err
        _require_trace_shape(path, trace, len(token_ids) - 1)
        return trace

    def drop(self, key: CacheKey) -> None:
        """Free the disk of every trace under `key`."""
        shutil.rmtree(self._root / key, ignore_errors=True)
        if self._root.is_dir() and not any(self._root.iterdir()):  # other keys keep it alive
            self._root.rmdir()
