"""Preflight: unusable output or cache dirs fail in one message before a model loads; outputs are verified."""

import os
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_quantization_quality_eval.adapters.platform.preflight import (
    ensure_writable_dir,
    verify_written,
)
from llm_quantization_quality_eval.cli.main import app
from llm_quantization_quality_eval.core.platform.errors import ConfigError, OutputMissing

_DEMO = Path(__file__).parents[2] / "configs" / "demo-cpu.toml"


def test_missing_dir_is_created_and_leaves_no_probe_file(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b"
    ensure_writable_dir(target, "output")
    assert target.is_dir()
    assert list(target.iterdir()) == []


def test_path_that_is_a_file_is_refused_naming_the_label(tmp_path: Path) -> None:
    blocker = tmp_path / "cache"
    _ = blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ConfigError, match="cache directory"):
        ensure_writable_dir(blocker, "cache")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_read_only_dir_is_refused(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        with pytest.raises(ConfigError, match="not writable"):
            ensure_writable_dir(locked, "output")
    finally:
        locked.chmod(stat.S_IRWXU)


def test_verify_written_passes_when_every_file_is_present(tmp_path: Path) -> None:
    for name in ("report.md", "results.json"):
        _ = (tmp_path / name).write_text("x", encoding="utf-8")
    verify_written(tmp_path, ("report.md", "results.json"))


def test_verify_written_names_missing_and_empty_files(tmp_path: Path) -> None:
    _ = (tmp_path / "report.md").write_text("", encoding="utf-8")
    with pytest.raises(OutputMissing, match=r"report\.md, results\.json"):
        verify_written(tmp_path, ("report.md", "results.json"))


@pytest.mark.parametrize("command", ["run", "demo"])
def test_command_with_an_unusable_output_dir_exits_1_before_any_model_work(
    command: str, tmp_path: Path
) -> None:
    blocker = tmp_path / "out"
    _ = blocker.write_text("x", encoding="utf-8")
    result = CliRunner().invoke(
        app, [command, str(_DEMO), "--out", str(blocker), "--cache", str(tmp_path / "c")]
    )
    assert result.exit_code == 1
    assert "output directory" in result.output
