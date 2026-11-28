"""Read run and suite TOML files from disk; core validates the parsed mapping."""

import tomllib
from pathlib import Path
from typing import cast

from pydantic import ValidationError
from pydantic_core import ErrorDetails

from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import RunConfig

__all__ = ["load_config", "load_suite"]


def load_config(path: Path) -> RunConfig:
    """Parse and validate a run TOML; every failure is a ConfigError naming the file."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as err:
        raise ConfigError(f"{path}: {err}") from err
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as err:
        raise ConfigError(f"{path}: {err}{_quant_names(err.errors(), raw)}") from err


def _quant_names(errors: list[ErrorDetails], raw: dict[str, object]) -> str:
    """Pydantic locates a quant by list index; name each one an error points at."""
    indices = sorted({i for e in errors if (i := _quant_index(e["loc"])) is not None})
    named = [(i, _quant_name(raw, i)) for i in indices]
    return "".join(f"\nquants.{i} is quant {name!r}" for i, name in named if name is not None)


def _quant_index(loc: tuple[int | str, ...]) -> int | None:
    match loc:
        case ("quants", int(index), *_):
            return index
        case _:
            return None


def _quant_name(raw: dict[str, object], index: int) -> str | None:
    quants = raw.get("quants")
    if not isinstance(quants, list) or not 0 <= index < len(quants):
        return None
    entry = cast(list[object], quants)[index]
    if not isinstance(entry, dict):
        return None
    name = cast(dict[str, object], entry).get("name")
    return name if isinstance(name, str) else None


def load_suite(path: Path) -> list[RunConfig]:
    """Read a suite TOML (`configs = [...]`, paths relative to it) and validate every config."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as err:
        raise ConfigError(f"{path}: {err}") from err
    names = raw.get("configs")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ConfigError(f"{path}: `configs` must be a non-empty list of file names")
    configs = [load_config(path.parent / name) for name in names]
    run_names = [config.name for config in configs]
    duplicates = sorted({name for name in run_names if run_names.count(name) > 1})
    if duplicates:
        raise ConfigError(f"{path}: config names must be unique, repeated: {duplicates}")
    return configs
