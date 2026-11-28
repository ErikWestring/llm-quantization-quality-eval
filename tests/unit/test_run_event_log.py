"""run.jsonl and env.json: every run folder says what happened and where it was measured."""

import json
import logging
from pathlib import Path

import pytest
from fakes import ENV, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.logging_setup import run_event_log
from llm_quantization_quality_eval.app.wiring import run_and_write
from llm_quantization_quality_eval.core.schema import EnvInfo


def test_event_log_holds_one_json_object_per_record(tmp_path: Path) -> None:
    path = tmp_path / "run" / "run.jsonl"
    logger = logging.getLogger("llm_quantization_quality_eval.test")
    with run_event_log(path):
        logger.warning("first %d", 1)
        logger.error("second")
    logger.warning("after the block")
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [e["message"] for e in events] == ["first 1", "second"]
    assert [e["level"] for e in events] == ["WARNING", "ERROR"]
    assert all({"time", "logger"} <= e.keys() for e in events)


def test_event_log_is_closed_when_the_block_raises(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    package = logging.getLogger("llm_quantization_quality_eval")
    before = list(package.handlers)
    with pytest.raises(RuntimeError, match="boom"), run_event_log(path):
        raise RuntimeError("boom")
    assert package.handlers == before


@pytest.mark.integration
def test_run_folder_has_the_event_log_and_the_environment(tmp_path: Path) -> None:
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV, layer_views=False)
    config = make_config(("q-small",))
    report = run_and_write(config, ctx, tmp_path / "out")
    run_dir = report.parent
    assert (run_dir / "run.jsonl").exists()
    env = EnvInfo.model_validate_json((run_dir / "env.json").read_text(encoding="utf-8"))
    assert env == ENV
