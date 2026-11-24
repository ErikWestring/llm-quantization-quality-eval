"""Every `qeval` command in the README's shell blocks names a real subcommand and real files."""

import re
import shlex
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_quantization_quality_eval.cli.main import app

_ROOT = Path(__file__).parents[2]
_BLOCK = re.compile(r"```sh\n(.*?)```", re.DOTALL)
_RUNNER = CliRunner()


def _qeval_invocations() -> list[list[str]]:
    invocations: list[list[str]] = []
    for block in _BLOCK.findall((_ROOT / "README.md").read_text(encoding="utf-8")):
        for line in block.splitlines():
            code = line.split("#", 1)[0].strip()
            words = shlex.split(code)
            if "qeval" in words:
                invocations.append(words[words.index("qeval") + 1 :])
    return invocations


def test_readme_has_qeval_commands_to_check() -> None:
    assert _qeval_invocations()


@pytest.mark.parametrize("words", _qeval_invocations(), ids=" ".join)
def test_readme_command_parses_and_its_files_exist(words: list[str]) -> None:
    subcommand = words[0]
    assert _RUNNER.invoke(app, [subcommand, "--help"]).exit_code == 0
    for word in words[1:]:
        if word.endswith((".toml", ".json")):
            assert (_ROOT / word).exists(), word
