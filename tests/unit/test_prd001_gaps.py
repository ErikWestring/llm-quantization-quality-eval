"""Acceptance criteria on a stored run: provenance, repeatability, report content."""

import re
from pathlib import Path

import pytest
import torch
from fakes import ENV, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.adapters.env import capture_env
from llm_quantization_quality_eval.adapters.report import render_markdown
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.core.results import Interval, Results
from llm_quantization_quality_eval.core.schema import CorpusName, EnvInfo

_PLOTS = {CorpusName.WIKITEXT2: "kl.png"}
_REVISION = re.compile(r"[0-9a-f]{40}")


def _run(tmp_path: Path, quants: tuple[str, ...], env: EnvInfo = ENV) -> Results:
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path, env)
    return run_eval(make_config(quants), ctx)


@pytest.mark.integration
def test_stored_run_pins_every_input_and_names_software_and_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _index=0: "Test GPU 9000")
    results = _run(tmp_path / "cache", ("q-small",), env=capture_env())
    stored = tmp_path / "results.json"
    _ = stored.write_text(results.model_dump_json(), encoding="utf-8")
    loaded = load_results(stored)
    config = loaded.config
    pinned = [config.reference, *(q.model for q in config.quants), *config.corpora]
    assert all(_REVISION.fullmatch(item.revision) for item in pinned)
    assert loaded.env.python
    assert loaded.env.torch
    assert loaded.env.transformers
    assert loaded.env.gpu == "Test GPU 9000"


@pytest.mark.integration
def test_repeating_a_run_reproduces_every_mean_divergence(tmp_path: Path) -> None:
    quants = ("q-small", "q-big")
    first = _run(tmp_path / "a", quants)
    again = _run(tmp_path / "b", quants)
    for before, after in zip(first.quants, again.quants, strict=True):
        for corpus, score in before.scores.items():
            assert abs(after.scores[corpus].mean_kl.estimate - score.mean_kl.estimate) <= 1e-7


@pytest.mark.integration
def test_report_states_context_stride_tokens_and_precision(tmp_path: Path) -> None:
    results = _run(tmp_path, ("q-small",))
    text = render_markdown(results, _PLOTS)
    proto = results.config.protocol
    line = next(row for row in text.splitlines() if row.startswith("Protocol:"))
    assert f"context length {proto.ctx}" in line
    assert f"stride {proto.stride}" in line
    assert f"{proto.tokens} tokens" in line
    assert f"precision {proto.dtype.value}" in line


def test_report_states_the_bootstrap_settings(tmp_path: Path) -> None:
    results = _run(tmp_path, ("q-small",))
    text = render_markdown(results, _PLOTS)
    line = next(row for row in text.splitlines() if row.startswith("Intervals:"))
    assert line == (
        f"Intervals: 95% BCa bootstrap, 10,000 resamples over windows,"
        f" seed {results.config.protocol.seed}"
    )


@pytest.mark.integration
def test_every_checkpoint_has_a_row_in_the_same_table(tmp_path: Path) -> None:
    results = _run(tmp_path, ("q-small", "q-big"))
    lines = render_markdown(results, _PLOTS).splitlines()
    header = next(i for i, row in enumerate(lines) if row.startswith("| quant |"))
    table = []
    for row in lines[header:]:
        if not row.startswith("|"):
            break
        table.append(row)
    names = [row.split("|")[1].strip() for row in table[2:]]
    assert names == ["q-small", "q-big"]
    for row, quant in zip(table[2:], results.quants, strict=True):
        assert f"{quant.scores[CorpusName.WIKITEXT2].mean_kl.estimate:.4f}" in row


@pytest.mark.integration
def test_a_checkpoint_within_the_noise_floor_keeps_its_row_and_numbers(tmp_path: Path) -> None:
    results = _run(tmp_path, ("q-small", "q-big"))
    small, big = (q.scores[CorpusName.WIKITEXT2].mean_kl for q in results.quants)
    cut = (small.high + big.low) / 2  # a floor above q-small's interval, below q-big's
    floor = Interval(estimate=cut, low=cut, high=cut)
    noisy = results.model_copy(update={"floors": {CorpusName.WIKITEXT2: floor}})
    rows: dict[str, str] = {}
    for line in render_markdown(noisy, _PLOTS).splitlines():
        if line.startswith("| q-"):  # the headline row comes before the detail row
            _ = rows.setdefault(line.split("|")[1].strip(), line)
    assert "within noise" in rows["q-small"]
    assert "above noise" in rows["q-big"]
    assert f"{small.estimate:.4f}" in rows["q-small"]
