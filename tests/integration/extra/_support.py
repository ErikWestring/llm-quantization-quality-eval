"""Fake-port CLI runs shared by the extra integration tests."""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import override

import pytest
from fakes import ENV, FakeCorpus, FakeModels, make_config
from typer.testing import CliRunner, Result

from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.cli import main as cli
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import ModelRef, RunConfig

__all__ = ["RUN_NAME", "FailingModels", "RunWorld", "events", "invoke", "patch_ports"]

RUN_NAME = make_config(("q-small",)).name
_RUNNER = CliRunner(env={"COLUMNS": "400", "NO_COLOR": "1"})


class FailingModels(FakeModels):
    """FakeModels whose load of `repo` raises, to stop a run part way."""

    def __init__(self, repo: str, error: Exception) -> None:
        super().__init__()
        self._repo: str = repo
        self._error: Exception = error

    @override
    def load(self, ref: ModelRef) -> LoadedModel:
        if ref.repo_id == self._repo:
            raise self._error
        return super().load(ref)


class RunWorld:
    """The fake ports behind the CLI for one test; `models` can be swapped between runs."""

    def __init__(self, config: RunConfig, models: FakeModels) -> None:
        self.config: RunConfig = config
        self.models: FakeModels = models


def patch_ports(monkeypatch: pytest.MonkeyPatch, world: RunWorld, toml: Path) -> None:
    def context(_config: RunConfig, cache: Path, layer_views: bool = False) -> RunContext:
        return RunContext(world.models, FakeCorpus(), cache, ENV, layer_views=layer_views)

    _ = toml.write_text("# the loader is patched\n", encoding="utf-8")
    monkeypatch.setattr(cli, "load_config", lambda _path: world.config)
    monkeypatch.setattr(cli, "build_context", context)
    monkeypatch.setattr(cli, "check_repo_access", lambda _repo: None)
    monkeypatch.setattr(cli, "check_resources", lambda _config, dry_run=False: [])


def invoke(toml: Path, out: Path, cache: Path, *extra: str) -> Result:
    args = ["run", str(toml), "--out", str(out), "--cache", str(cache), "--no-layers", *extra]
    return _RUNNER.invoke(cli.app, args)


def events(run_dir: Path) -> list[dict[str, str]]:
    lines = (run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def copy_run(source: Path, target: Path) -> Path:
    _ = shutil.copytree(source, target)
    return target


def iter_files(directory: Path) -> Iterator[Path]:
    yield from sorted(p for p in directory.rglob("*") if p.is_file())
