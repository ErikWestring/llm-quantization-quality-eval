"""Crash-safe file write: a unique temp file in the target directory, then an atomic rename."""

import os
import tempfile
from pathlib import Path

__all__ = ["drop_torn_tail", "read_whole_lines", "write_bytes_atomic"]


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
