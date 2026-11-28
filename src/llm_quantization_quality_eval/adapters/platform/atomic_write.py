"""Crash-safe file write: a unique temp file in the target directory, then an atomic rename."""

import os
import tempfile
import time
import uuid
from pathlib import Path

__all__ = [
    "drop_torn_tail",
    "partial_path",
    "pid_alive",
    "read_whole_lines",
    "sweep_dead_partials",
    "write_bytes_atomic",
]

_PARTIAL = ".partial"
_PARTIAL_GRACE_S = 600.0  # a pid missing here may still be a live writer in another container
_PARTIAL_MAX_AGE_S = 86_400.0  # no shard write takes a day: older is abandoned whatever its pid


def read_whole_lines(path: Path) -> list[str]:
    """The lines of an append-only file, without a torn last line (no newline: a killed append). Never writes, so
    a concurrent appender loses nothing."""
    whole, _, _torn = path.read_text().rpartition("\n")
    return whole.splitlines()


def drop_torn_tail(path: Path) -> None:
    """Cut a torn last line by atomic replace; only the file's sole writer calls it, right before it appends."""
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open("rb") as fh:
        _ = fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return
    whole, _, _torn = path.read_bytes().rpartition(b"\n")
    write_bytes_atomic(path, whole + b"\n" if whole else b"")


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write `data` to `path` so a reader sees the old file or the whole new one, never a part.

    The temp file is removed when the write or the rename fails."""
    with tempfile.NamedTemporaryFile(
        "wb", dir=path.parent, prefix=f"{path.stem}.", suffix=".tmp", delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            _ = handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp, path)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise


def partial_path(path: Path) -> Path:
    """A temp name for `path` that no other writer shares: not another process, not another thread."""
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}{_PARTIAL}")


def pid_alive(pid: int) -> bool:
    """Whether a process with this pid exists (any user's); pid <= 0 never names one (kill(0) hits
    the caller's whole process group and would always report alive)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # another user's live process
    return True


def _is_abandoned(leftover: Path, pid_text: str, now_s: float) -> bool:
    """A partial is abandoned when its writer's pid is gone here and it has not grown for a while,
    or when it is far older than any write takes (a recycled pid, a writer in another container)."""
    try:
        age_s = now_s - leftover.stat().st_mtime
    except FileNotFoundError:
        return False  # its writer just renamed it into place
    if age_s > _PARTIAL_MAX_AGE_S:
        return True
    return age_s > _PARTIAL_GRACE_S and not (pid_text.isdigit() and pid_alive(int(pid_text)))


def sweep_dead_partials(path: Path) -> None:
    """Remove temp files for `path` left by killed writers; a live or recent writer's file is kept."""
    now_s = time.time()
    for leftover in path.parent.glob(f"{path.name}.*{_PARTIAL}"):
        owner = leftover.name[len(path.name) + 1 : -len(_PARTIAL)]  # "<pid>.<uuid>"
        if _is_abandoned(leftover, owner.split(".")[0], now_s):
            leftover.unlink(missing_ok=True)
