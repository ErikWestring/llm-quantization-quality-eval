"""Read run and suite TOML files from disk; core validates the parsed mapping."""

import tomllib
from pathlib import Path

from pydantic import ValidationError

from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import RunConfig

__all__ = ["load_config", "load_suite"]


def load_config(path: Path) -> RunConfig:
    """Parse and validate a run TOML; every failure is a ConfigError naming the file."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        return RunConfig.model_validate(raw)
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as err:
        raise ConfigError(f"{path}: {err}") from err


def load_suite(path: Path) -> list[RunConfig]:
    """Read a suite TOML (`configs = [...]`, paths relative to it) and validate every config."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as err:
        raise ConfigError(f"{path}: {err}") from err
    names = raw.get("configs")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ConfigError(f"{path}: `configs` must be a non-empty list of file names")
    return [load_config(path.parent / name) for name in names]
