"""Run config schema: pinned revisions, protocol sanity, unique arms, every failure a ConfigError."""

from pathlib import Path

import pytest

from llm_quantization_quality_eval.adapters.config_loader import load_config, load_suite
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    ModelRef,
    RunConfig,
)

_SHA = "a" * 40
_TOML = f"""
name = "demo"
[reference]
repo_id = "org/ref"
revision = "{_SHA}"
[[quants]]
name = "q4"
[quants.model]
repo_id = "org/q4"
revision = "{_SHA}"
[[corpora]]
name = "wikitext2"
repo_id = "Salesforce/wikitext"
config = "wikitext-2-raw-v1"
revision = "{_SHA}"
split = "test"
[protocol]
ctx = 8
stride = 8
tokens = 320
top_k = 4
dtype = "fp32"
seed = 1
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "run.toml"
    _ = path.write_text(text, encoding="utf-8")
    return path


def test_valid_config_loads_with_defaults(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, _TOML))
    assert isinstance(config, RunConfig)
    assert config.quants[0].calibration_set == "unknown"
    assert config.corpora[0].name is CorpusName.WIKITEXT2


@pytest.mark.parametrize("revision", ["main", "abc123", "A" * 40, "a" * 39, ""])
def test_unpinned_revision_is_refused(revision: str) -> None:
    with pytest.raises(ValueError, match="40-hex"):
        _ = ModelRef(repo_id="org/m", revision=revision)
    with pytest.raises(ValueError, match="40-hex"):
        _ = CorpusRef(
            name=CorpusName.C4, repo_id="x/y", config=None, revision=revision, split="train"
        )


@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("stride = 8", "stride = 9", "skip tokens"),
        ("tokens = 320", "tokens = 4", "no full window"),
        ("tokens = 320", "tokens = 64", "bootstrap interval needs at least 30"),
        ("top_k = 4", "top_k = 0", ">= 1"),
        ('name = "wikitext2"', 'name = "nope"', "wikitext2"),
        ('dtype = "fp32"', 'dtype = "int4"', "fp32"),
    ],
)
def test_bad_protocol_or_corpus_raises_config_error(
    tmp_path: Path, old: str, new: str, why: str
) -> None:
    with pytest.raises(ConfigError, match=why):
        _ = load_config(_write(tmp_path, _TOML.replace(old, new)))


def test_duplicate_quant_names_and_unknown_keys_are_refused(tmp_path: Path) -> None:
    twin = (
        _TOML + f'\n[[quants]]\nname = "q4"\n[quants.model]\nrepo_id = "o/q"\nrevision = "{_SHA}"\n'
    )
    with pytest.raises(ConfigError, match="unique"):
        _ = load_config(_write(tmp_path, twin))
    with pytest.raises(ConfigError, match=r"extra|Extra"):
        _ = load_config(
            _write(tmp_path, _TOML.replace('name = "demo"', 'name = "demo"\nbogus = 1'))
        )


@pytest.mark.parametrize("name", ["../escape", "a/b", ".hidden", "", "x y", ".."])
def test_a_run_name_that_is_not_a_safe_directory_name_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(ConfigError, match="names the report directory"):
        _ = load_config(_write(tmp_path, _TOML.replace('name = "demo"', f'name = "{name}"')))


def test_a_run_name_with_dots_dashes_and_underscores_loads(tmp_path: Path) -> None:
    named = _TOML.replace('name = "demo"', 'name = "qwen3.5-4b_int4"')
    assert load_config(_write(tmp_path, named)).name == "qwen3.5-4b_int4"


def test_a_corpus_listed_twice_is_refused(tmp_path: Path) -> None:
    corpus = _TOML[_TOML.index("[[corpora]]") : _TOML.index("[protocol]")]
    twice = _TOML.replace("[protocol]", corpus + "[protocol]")
    with pytest.raises(ConfigError, match="corpus names must be unique"):
        _ = load_config(_write(tmp_path, twice))


def test_a_suite_with_two_configs_of_one_name_is_refused(tmp_path: Path) -> None:
    for member in ("a.toml", "b.toml"):
        _ = (tmp_path / member).write_text(_TOML, encoding="utf-8")
    suite = tmp_path / "suite.toml"
    _ = suite.write_text('configs = ["a.toml", "b.toml"]', encoding="utf-8")
    with pytest.raises(ConfigError, match=r"repeated: \['demo'\]"):
        _ = load_suite(suite)


def test_missing_and_malformed_files_raise_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"run.toml"):
        _ = load_config(tmp_path / "run.toml")
    with pytest.raises(ConfigError, match=r"run.toml"):
        _ = load_config(_write(tmp_path, "name = = 1"))
