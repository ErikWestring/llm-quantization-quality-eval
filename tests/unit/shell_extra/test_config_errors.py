"""Config validation through the CLI and the loader: each mistake exits 1 and the message says which."""

from pathlib import Path

import pytest
from fakes import SHA
from typer.testing import CliRunner, Result

from llm_quantization_quality_eval.adapters.config_loader import load_config, load_suite
from llm_quantization_quality_eval.cli import main as cli
from llm_quantization_quality_eval.core.platform.errors import ConfigError

from ._factory import config_text

_RUNNER = CliRunner(env={"COLUMNS": "400", "NO_COLOR": "1"})


@pytest.fixture(autouse=True)
def _no_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "check_repo_access", lambda _repo: None)


def _dry_run(tmp_path: Path, text: str) -> tuple[Result, Path]:
    path = tmp_path / "bad.toml"
    _ = path.write_text(text, encoding="utf-8")
    result = _RUNNER.invoke(
        cli.app, ["run", str(path), "--dry-run", "--cache", str(tmp_path / "c")]
    )
    return result, path


def test_a_valid_config_passes_validation(tmp_path: Path) -> None:
    result, _ = _dry_run(tmp_path, config_text())
    assert result.exit_code == 0, result.output


def test_unknown_top_level_key_is_refused_and_named(tmp_path: Path) -> None:
    result, path = _dry_run(tmp_path, config_text(extra_top="colour = 1"))
    assert result.exit_code == 1
    assert result.output.startswith(f"error: {path}: 1 validation error for RunConfig\ncolour\n")
    assert "Extra inputs are not permitted" in result.output


def test_unknown_protocol_key_is_refused_with_its_path(tmp_path: Path) -> None:
    result, _ = _dry_run(tmp_path, config_text(protocol_extra="batchsize = 4"))
    assert result.exit_code == 1
    assert "protocol.batchsize" in result.output
    assert "Extra inputs are not permitted" in result.output


def test_malformed_toml_exits_1_and_names_the_file(tmp_path: Path) -> None:
    result, path = _dry_run(tmp_path, "name = = 3\n")
    assert result.exit_code == 1
    assert result.output.startswith(f"error: {path}: ")
    assert "Traceback" not in result.output


def test_empty_config_lists_every_missing_required_section(tmp_path: Path) -> None:
    result, _ = _dry_run(tmp_path, "")
    assert result.exit_code == 1
    for field in ("name", "reference", "protocol", "quants", "corpora"):
        assert f"\n{field}\n  Field required" in result.output


def test_duplicate_quant_names_are_refused_and_listed(tmp_path: Path) -> None:
    result, _ = _dry_run(tmp_path, config_text(quants=(("q-a", SHA), ("q-a", SHA))))
    assert result.exit_code == 1
    assert "quant names must be unique, got ['q-a', 'q-a']" in result.output


def test_no_quants_is_refused(tmp_path: Path) -> None:
    result, _ = _dry_run(tmp_path, config_text(quants=()))
    assert result.exit_code == 1
    assert "quants" in result.output


@pytest.mark.parametrize("revision", ["main", "v1.0", SHA[:7], SHA.upper(), SHA + "0", ""])
def test_a_quant_revision_that_is_not_a_full_lowercase_sha_exits_1(
    tmp_path: Path, revision: str
) -> None:
    result, path = _dry_run(tmp_path, config_text(quants=(("q-a", SHA), ("q-b", revision))))
    assert result.exit_code == 1
    assert str(path) in result.output
    assert "quants.1.model.revision" in result.output
    assert f"revision must be a full 40-hex commit SHA, got {revision!r}" in result.output


def test_an_unpinned_reference_revision_names_the_reference_field(tmp_path: Path) -> None:
    result, _ = _dry_run(tmp_path, config_text(ref_rev="main"))
    assert result.exit_code == 1
    assert "reference.revision" in result.output
    assert "got 'main'" in result.output


@pytest.mark.xfail(
    strict=True,
    reason="the message locates the quant by list index (quants.1) and never prints its name",
)
def test_an_unpinned_quant_revision_names_the_quant(tmp_path: Path) -> None:
    result, _ = _dry_run(tmp_path, config_text(quants=(("q-a", SHA), ("q-b", "main"))))
    assert result.exit_code == 1
    assert "q-b" in result.output


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        (config_text(stride=16), "stride 16 exceeds ctx 8"),
        (config_text(tokens=4), "tokens 4 is below ctx 8"),
        (config_text(ctx=0, stride=0), "ctx must be >= 1, got 0"),
        (config_text(tokens=16), "2 windows per corpus; the bootstrap interval needs at least"),
        (config_text(dtype="int8"), "protocol.dtype"),
    ],
)
def test_protocol_mistakes_are_named(tmp_path: Path, text: str, needle: str) -> None:
    result, _ = _dry_run(tmp_path, text)
    assert result.exit_code == 1
    assert needle in result.output


def test_negative_exact_windows_is_refused(tmp_path: Path) -> None:
    result, _ = _dry_run(tmp_path, config_text(protocol_extra="exact_windows = -1"))
    assert result.exit_code == 1
    assert "exact_windows must be >= 0, got -1" in result.output


def test_load_config_raises_config_error_with_the_path_for_a_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "none.toml"
    with pytest.raises(ConfigError, match=str(missing)):
        _ = load_config(missing)


def test_load_config_parses_a_valid_file_into_the_typed_model(tmp_path: Path) -> None:
    path = tmp_path / "ok.toml"
    _ = path.write_text(config_text(name="named"), encoding="utf-8")
    config = load_config(path)
    assert config.name == "named"
    assert [q.name for q in config.quants] == ["q-a", "q-b"]
    assert config.reference.revision == SHA


def test_calibration_set_defaults_to_unknown(tmp_path: Path) -> None:
    path = tmp_path / "ok.toml"
    _ = path.write_text(config_text(), encoding="utf-8")
    assert {q.calibration_set for q in load_config(path).quants} == {"unknown"}


def test_load_suite_resolves_members_relative_to_the_suite_file(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    _ = (tmp_path / "sub" / "m.toml").write_text(config_text(name="member"), encoding="utf-8")
    suite = tmp_path / "sub" / "suite.toml"
    _ = suite.write_text('configs = ["m.toml"]\n', encoding="utf-8")
    assert [c.name for c in load_suite(suite)] == ["member"]


@pytest.mark.parametrize(
    "body", ["", "configs = 3\n", "configs = [1, 2]\n", 'configs = ["a", 2]\n']
)
def test_load_suite_refuses_a_bad_configs_key(tmp_path: Path, body: str) -> None:
    suite = tmp_path / "suite.toml"
    _ = suite.write_text(body, encoding="utf-8")
    with pytest.raises(ConfigError, match=f"{suite}: `configs` must be a non-empty list"):
        _ = load_suite(suite)


def test_load_suite_names_the_broken_member(tmp_path: Path) -> None:
    _ = (tmp_path / "m.toml").write_text(config_text(extra_top="x = 1"), encoding="utf-8")
    suite = tmp_path / "suite.toml"
    _ = suite.write_text('configs = ["m.toml"]\n', encoding="utf-8")
    with pytest.raises(ConfigError, match=str(tmp_path / "m.toml")):
        _ = load_suite(suite)
