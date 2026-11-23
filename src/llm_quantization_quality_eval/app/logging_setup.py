"""Logging setup for the CLI: one stderr handler, optional run log file, no logic at import."""

import json
import logging
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO, override

__all__ = ["configure_logging", "run_event_log"]

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_PACKAGE = "llm_quantization_quality_eval"


class _JsonlHandler(logging.Handler):
    """One JSON object per log record, flushed at once so a crashed run keeps its trail."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self._file: TextIO = path.open("w", encoding="utf-8")

    @override
    def emit(self, record: logging.LogRecord) -> None:
        event = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        _ = self._file.write(json.dumps(event) + "\n")
        self._file.flush()

    @override
    def close(self) -> None:
        self._file.close()
        super().close()


@contextmanager
def run_event_log(path: Path) -> Generator[None]:
    """Write every package log record made inside the block to `path` as JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = _JsonlHandler(path)
    logger = logging.getLogger(_PACKAGE)
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Route the package's logs to stderr (and `log_file`); an unknown level name raises."""
    numeric = logging.getLevelNamesMapping().get(level.upper())
    if numeric is None:
        raise ValueError(f"unknown log level {level!r}")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=numeric, format=_FORMAT, handlers=handlers, force=True)
