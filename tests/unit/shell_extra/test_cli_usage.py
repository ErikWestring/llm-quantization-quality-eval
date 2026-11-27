"""CLI argument validation, help text and exit codes (0 ok, 2 usage, 1 run failure) without any run."""

import errno
import logging
import re
from pathlib import Path

import pytest
import typer.rich_utils
from fakes import SHA
from typer.testing import CliRunner, Result

from llm_quantization_quality_eval.cli import main as cli
from llm_quantization_quality_eval.core.platform.errors import GatedModel

from ._factory import config_text

_RUNNER = CliRunner(env={"COLUMNS": "400", "NO_COLOR": "1"})
_RUN_FLAGS = ("--out", "--cache", "--layers", "--no-layers", "--dry-run")
_SUBCOMMANDS = ("list", "smoke", "run", "run-all", "report", "demo")


def _invoke(*args: str) -> Result:
    return _RUNNER.invoke(cli.app, list(args))


@pytest.fixture(autouse=True)
def plain_help(monkeypatch: pytest.MonkeyPatch) -> None:
    """Typer forces a styled terminal at import when GITHUB_ACTIONS is set; help must stay plain text."""
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the Hub access check by a recorder; a dry run then touches nothing remote."""
    seen: list[str] = []
    monkeypatch.setattr(cli, "check_repo_access", seen.append)
    return seen


@pytest.fixture
def valid_toml(tmp_path: Path) -> Path:
    path = tmp_path / "run.toml"
    _ = path.write_text(config_text(), encoding="utf-8")
    return path


def test_top_level_help_lists_every_subcommand() -> None:
    result = _invoke("--help")
    assert result.exit_code == 0
    assert all(re.search(rf"^│ {c}\s", result.output, re.M) for c in _SUBCOMMANDS)


def test_top_level_help_mentions_the_global_flags() -> None:
    out = _invoke("--help").output
    assert all(flag in out for flag in ("--log-level", "--log-file", "--version"))


def test_no_arguments_prints_the_help_and_exits_with_the_usage_code() -> None:
    result = _invoke()
    assert result.exit_code == 2
    assert "Usage: qeval [OPTIONS] COMMAND [ARGS]..." in result.output


def test_version_prints_the_package_version_and_exits_zero() -> None:
    result = _invoke("--version")
    assert result.exit_code == 0
    assert re.fullmatch(r"qeval \d+\.\d+\.\d+\S*\n", result.output)


@pytest.mark.parametrize("command", ["run", "run-all", "demo"])
@pytest.mark.parametrize("flag", _RUN_FLAGS)
def test_help_of_each_run_command_mentions_each_flag(command: str, flag: str) -> None:
    result = _invoke(command, "--help")
    assert result.exit_code == 0
    assert flag in result.output


@pytest.mark.parametrize("flag", ["--gpu", "--cache"])
def test_smoke_help_mentions_each_flag(flag: str) -> None:
    assert flag in _invoke("smoke", "--help").output


@pytest.mark.parametrize("command", _SUBCOMMANDS)
def test_every_subcommand_help_exits_zero_and_shows_an_example(command: str) -> None:
    result = _invoke(command, "--help")
    assert result.exit_code == 0
    assert f"Example: qeval {command}" in result.output


@pytest.mark.parametrize("command", ["run", "smoke", "report", "run-all", "demo", "list"])
def test_an_undefined_option_exits_2_and_names_it(command: str) -> None:
    result = _invoke(command, "--no-such-flag")
    assert result.exit_code == 2
    assert "No such option: --no-such-flag" in result.output


@pytest.mark.parametrize("command", ["run", "smoke"])
def test_a_missing_config_file_exits_2_and_names_the_path(command: str, tmp_path: Path) -> None:
    missing = tmp_path / "absent.toml"
    result = _invoke(command, str(missing))
    assert result.exit_code == 2
    assert f"file '{missing}' does not exist" in result.output


def test_run_requires_a_config_argument() -> None:
    result = _invoke("run")
    assert result.exit_code == 2
    assert "Missing argument 'config_path'" in result.output


def test_a_directory_given_as_the_config_exits_2(tmp_path: Path) -> None:
    result = _invoke("run", str(tmp_path))
    assert result.exit_code == 2
    assert "is a directory" in result.output


def test_report_requires_a_run_directory() -> None:
    assert _invoke("report").exit_code == 2


def test_report_of_a_missing_directory_exits_2_and_names_it(tmp_path: Path) -> None:
    result = _invoke("report", str(tmp_path / "nope"))
    assert result.exit_code == 2
    assert str(tmp_path / "nope") in result.output


def test_report_given_a_file_instead_of_a_directory_exits_2(valid_toml: Path) -> None:
    result = _invoke("report", str(valid_toml))
    assert result.exit_code == 2
    assert "is a file" in result.output


def test_report_of_a_folder_without_results_exits_1_naming_results_json(tmp_path: Path) -> None:
    result = _invoke("report", str(tmp_path))
    assert result.exit_code == 1
    assert result.output.startswith(f"error: {tmp_path / 'results.json'}")
    assert "Traceback" not in result.output


def test_a_bad_cache_option_value_for_a_flag_without_a_value_exits_2(valid_toml: Path) -> None:
    result = _invoke("run", str(valid_toml), "--cache")
    assert result.exit_code == 2
    assert "Option '--cache' requires an argument" in result.output


def test_layers_flag_pair_rejects_a_value(valid_toml: Path) -> None:
    result = _invoke("run", str(valid_toml), "--layers=maybe")
    assert result.exit_code == 2


def test_dry_run_prints_the_plan_and_exits_zero(
    valid_toml: Path, tmp_path: Path, no_network: list[str]
) -> None:
    result = _invoke("run", str(valid_toml), "--dry-run", "--cache", str(tmp_path / "c"))
    assert result.exit_code == 0, result.output
    gpu, disk, plan = result.output.splitlines()[:3]
    assert gpu == "gpu: none, a run uses the CPU (only demo-cpu is sized for that)"
    assert disk.startswith("disk: 0.0 GiB to download into ")
    assert plan == "run: t"
    assert result.output.rstrip().endswith("dry run: nothing was loaded or written")


def test_dry_run_checks_the_reference_then_each_quant_once(
    valid_toml: Path, tmp_path: Path, no_network: list[str]
) -> None:
    _ = _invoke("run", str(valid_toml), "--dry-run", "--cache", str(tmp_path / "c"))
    assert no_network == ["org/ref", "org/q-a", "org/q-b"]


def test_dry_run_writes_nothing_into_the_output_directory(
    valid_toml: Path, tmp_path: Path, no_network: list[str]
) -> None:
    out = tmp_path / "out"
    _ = _invoke(
        "run", str(valid_toml), "--dry-run", "--out", str(out), "--cache", str(tmp_path / "c")
    )
    assert not out.exists()


def test_dry_run_plan_names_each_quant_with_its_pinned_revision(
    valid_toml: Path, tmp_path: Path, no_network: list[str]
) -> None:
    out = _invoke("run", str(valid_toml), "--dry-run", "--cache", str(tmp_path / "c")).output
    assert f"  q-a: org/q-a@{SHA}" in out
    assert f"  q-b: org/q-b@{SHA}" in out


def test_a_gated_repo_in_a_dry_run_exits_1_with_one_error_line(
    valid_toml: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(repo: str) -> None:
        raise GatedModel(f"{repo} is gated")

    monkeypatch.setattr(cli, "check_repo_access", refuse)
    result = _invoke("run", str(valid_toml), "--dry-run", "--cache", str(tmp_path / "c"))
    assert result.exit_code == 1
    assert result.output == "error: org/ref is gated\n"


def test_unwritable_cache_exits_1_and_names_the_cache_directory(
    valid_toml: Path, tmp_path: Path
) -> None:
    blocker = tmp_path / "file"
    _ = blocker.write_text("x", encoding="utf-8")
    result = _invoke("run", str(valid_toml), "--cache", str(blocker / "sub"))
    assert result.exit_code == 1
    assert "cache directory" in result.output
    assert str(blocker / "sub") in result.output


def test_unwritable_output_exits_1_and_names_the_output_directory(
    valid_toml: Path, tmp_path: Path
) -> None:
    blocker = tmp_path / "file"
    _ = blocker.write_text("x", encoding="utf-8")
    result = _invoke(
        "run", str(valid_toml), "--out", str(blocker / "sub"), "--cache", str(tmp_path / "c")
    )
    assert result.exit_code == 1
    assert "output directory" in result.output


def test_list_of_an_empty_directory_prints_nothing_and_exits_zero(tmp_path: Path) -> None:
    result = _invoke("list", str(tmp_path))
    assert result.exit_code == 0
    assert result.output == ""


def test_list_describes_a_run_config_in_one_line(valid_toml: Path) -> None:
    result = _invoke("list", str(valid_toml.parent))
    assert result.output == ("run.toml: org/ref; 2 quants (q-a, q-b); wikitext2; 400 tokens\n")


def test_list_describes_a_suite_by_its_members(tmp_path: Path) -> None:
    _ = (tmp_path / "suite.toml").write_text('configs = ["a.toml", "b.toml"]\n', encoding="utf-8")
    assert _invoke("list", str(tmp_path)).output == "suite.toml: suite of a.toml, b.toml\n"


def test_list_with_a_malformed_toml_exits_1_and_names_the_file(tmp_path: Path) -> None:
    _ = (tmp_path / "broken.toml").write_text("name = = 1\n", encoding="utf-8")
    result = _invoke("list", str(tmp_path))
    assert result.exit_code == 1
    assert f"error: {tmp_path / 'broken.toml'}: not valid TOML" in result.output


def test_list_with_a_suite_whose_configs_is_not_a_list_exits_1(tmp_path: Path) -> None:
    _ = (tmp_path / "suite.toml").write_text('configs = "a.toml"\n', encoding="utf-8")
    result = _invoke("list", str(tmp_path))
    assert result.exit_code == 1
    assert "`configs` must be a list of file names" in result.output


def test_run_all_dry_run_prints_one_plan_per_config(tmp_path: Path, no_network: list[str]) -> None:
    for name in ("one", "two"):
        _ = (tmp_path / f"{name}.toml").write_text(config_text(name=name), encoding="utf-8")
    suite = tmp_path / "suite.toml"
    _ = suite.write_text('configs = ["one.toml", "two.toml"]\n', encoding="utf-8")
    out = _invoke("run-all", str(suite), "--dry-run").output
    assert [line for line in out.splitlines() if line.startswith("run: ")] == [
        "run: one",
        "run: two",
    ]


def test_run_all_with_an_empty_configs_list_exits_1(tmp_path: Path) -> None:
    suite = tmp_path / "suite.toml"
    _ = suite.write_text("configs = []\n", encoding="utf-8")
    result = _invoke("run-all", str(suite))
    assert result.exit_code == 1
    assert "`configs` must be a non-empty list of file names" in result.output


def test_run_all_with_a_missing_member_exits_1_naming_it(tmp_path: Path) -> None:
    suite = tmp_path / "suite.toml"
    _ = suite.write_text('configs = ["gone.toml"]\n', encoding="utf-8")
    result = _invoke("run-all", str(suite))
    assert result.exit_code == 1
    assert str(tmp_path / "gone.toml") in result.output


def test_run_all_refuses_a_suite_whose_configs_disagree_on_dtype(
    tmp_path: Path, no_network: list[str]
) -> None:
    for name, dtype in (("one", "fp32"), ("two", "bf16")):
        _ = (tmp_path / f"{name}.toml").write_text(
            config_text(name=name, dtype=dtype), encoding="utf-8"
        )
    suite = tmp_path / "suite.toml"
    _ = suite.write_text('configs = ["one.toml", "two.toml"]\n', encoding="utf-8")
    result = _invoke(
        "run-all", str(suite), "--out", str(tmp_path / "o"), "--cache", str(tmp_path / "c")
    )
    assert result.exit_code == 1
    assert "suite configs disagree on dtype" in result.output


def test_an_unknown_log_level_is_a_usage_error_naming_the_flag(valid_toml: Path) -> None:
    result = _invoke("--log-level", "LOUD", "list", str(valid_toml.parent))
    assert result.exit_code == 2
    assert "--log-level" in result.output
    assert "LOUD" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("level", ["debug", "INFO", "Warning", "error"])
def test_log_level_names_are_case_insensitive(level: str, valid_toml: Path) -> None:
    assert _invoke("--log-level", level, "list", str(valid_toml.parent)).exit_code == 0


def test_log_file_receives_the_package_log(tmp_path: Path, valid_toml: Path) -> None:
    log = tmp_path / "logs" / "q.log"
    result = _invoke("--log-file", str(log), "--log-level", "INFO", "list", str(valid_toml.parent))
    logging.getLogger("llm_quantization_quality_eval.test").info("hello-log-file")
    assert result.exit_code == 0
    assert "hello-log-file" in log.read_text(encoding="utf-8")


def _list_raising(monkeypatch: pytest.MonkeyPatch, error: OSError) -> Result:
    def failing(_directory: Path) -> list[str]:
        raise error

    monkeypatch.setattr(cli, "describe_configs", failing)
    return _invoke("list", "configs")


def test_a_full_disk_is_one_error_line_naming_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    full = OSError(errno.ENOSPC, "No space left on device", "/cache/x.bin")
    result = _list_raising(monkeypatch, full)
    assert result.exit_code == 1
    assert "error: no space left on device writing /cache/x.bin: free space" in result.output
    assert "Traceback" not in result.output


def test_a_full_disk_without_a_file_name_still_gives_the_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _list_raising(monkeypatch, OSError(errno.ENOSPC, "No space left on device"))
    assert result.exit_code == 1
    assert "error: no space left on device: free space" in result.output


def test_any_other_os_error_is_not_dressed_as_a_full_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    denied = PermissionError(errno.EACCES, "Permission denied", "/cache")
    result = _list_raising(monkeypatch, denied)
    assert isinstance(result.exception, PermissionError)
    assert "no space left" not in result.output
