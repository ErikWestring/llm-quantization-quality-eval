"""`qeval list`: one line per TOML in a directory, so similar configs can be told apart."""

import tomllib
from pathlib import Path

from llm_quantization_quality_eval.adapters.config_loader import load_config
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import RunConfig

__all__ = ["describe_configs"]

_SUITE_KEY = "configs"


def _suite_members(path: Path) -> list[str] | None:
    """The config file names a suite lists, or None when the TOML is a run config."""
    with path.open("rb") as handle:
        try:
            raw = tomllib.load(handle)
        except (UnicodeDecodeError, tomllib.TOMLDecodeError) as err:
            raise ConfigError(f"{path}: not valid TOML: {err}") from err
    members = raw.get(_SUITE_KEY)
    if members is None:
        return None
    if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
        raise ConfigError(f"{path}: `{_SUITE_KEY}` must be a list of file names")
    return [str(m) for m in members]


def _describe_run(path: Path, config: RunConfig) -> str:
    quants = ", ".join(q.name for q in config.quants)
    corpora = ", ".join(c.name for c in config.corpora)
    return (
        f"{path.name}: {config.reference.repo_id}; "
        f"{len(config.quants)} quants ({quants}); {corpora}; {config.protocol.tokens} tokens"
    )


def describe_configs(directory: Path) -> list[str]:
    """One line per TOML: a run config shows its reference, quants and corpora; a suite its members."""
    if not directory.is_dir():
        raise ConfigError(f"{directory}: not a directory")
    lines: list[str] = []
    for path in sorted(directory.glob("*.toml")):
        members = _suite_members(path)
        if members is None:
            lines.append(_describe_run(path, load_config(path)))
        else:
            lines.append(f"{path.name}: suite of {', '.join(members)}")
    return lines
