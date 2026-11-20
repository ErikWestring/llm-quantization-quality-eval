"""Directory checks around a run: fail in a second before a model loads, and confirm the files after."""

import tempfile
from collections.abc import Iterable
from pathlib import Path

from llm_quantization_quality_eval.core.platform.errors import ConfigError, OutputMissing

__all__ = ["ensure_writable_dir", "verify_written"]


def ensure_writable_dir(path: Path, label: str) -> None:
    """Create `path` if needed and prove a file can be written there; ConfigError names `label`.

    A real probe write is used, not os.access, so a read-only mount or a full disk is caught."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".qeval-probe-") as probe:
            _ = probe.write(b"x")
            probe.flush()
    except OSError as err:
        raise ConfigError(
            f"{label} directory {path} is not writable: {err.strerror or err}"
        ) from err


def verify_written(directory: Path, names: Iterable[str]) -> None:
    """Raise OutputMissing unless every `names` file exists in `directory` and is non-empty."""
    missing = [
        n for n in names if not (directory / n).is_file() or (directory / n).stat().st_size == 0
    ]
    if missing:
        raise OutputMissing(f"{directory} lacks {', '.join(missing)} after the run")
