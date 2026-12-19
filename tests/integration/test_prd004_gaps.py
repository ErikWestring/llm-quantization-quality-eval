"""Reporting criteria on the report content, offline regeneration, the run log, interrupts and the index."""

import json
import logging
import socket
import time
from pathlib import Path

import pytest
import torch
from fakes import ENV, SHA, FakeCorpus, FakeModels, make_config
from transformers import LlamaConfig, LlamaForCausalLM

from llm_quantization_quality_eval.adapters import hf_model
from llm_quantization_quality_eval.adapters.hf_model import HfModel
from llm_quantization_quality_eval.adapters.per_window_store import read_per_window
from llm_quantization_quality_eval.adapters.report import render_markdown, write_index
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app import wiring
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.layer_views import PER_WINDOW_FILE
from llm_quantization_quality_eval.app.logging_setup import run_event_log
from llm_quantization_quality_eval.app.regenerate import regenerate_report
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.app.wiring import run_and_write
from llm_quantization_quality_eval.core.results import Results
from llm_quantization_quality_eval.core.schema import CorpusName, Dtype, ModelRef, RunConfig

_PACKAGE = "llm_quantization_quality_eval"
_REL_TOL = 1e-6
_NFR_BUDGET_S = 120.0


def _ctx(tmp_path: Path) -> RunContext:
    return RunContext(FakeModels(), FakeCorpus(), tmp_path / "cache", ENV)


def _two_corpus_config() -> RunConfig:
    config = make_config(("q-small", "q-big"))
    first = config.corpora[0]
    return config.model_copy(
        update={"corpora": (first, first.model_copy(update={"name": CorpusName.C4}))}
    )


def _results(tmp_path: Path) -> Results:
    return run_eval(make_config(("q-small", "q-big")), _ctx(tmp_path))


def _headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("#")]


@pytest.mark.integration
def test_report_states_reference_revision_noise_floor_per_corpus_and_environment(
    tmp_path: Path,
) -> None:
    results = run_eval(_two_corpus_config(), _ctx(tmp_path))
    text = render_markdown(
        results, {c.name: f"kl_{c.name.value}.png" for c in results.config.corpora}
    )
    assert f"Reference: `org/ref@{SHA}`" in text
    assert "- wikitext2: " in text
    assert "- c4: " in text
    assert "## Environment" in text
    assert "python 3, torch 2, transformers 5, gpu none" in text


@pytest.mark.integration
def test_caveat_appears_under_the_caveats_heading(tmp_path: Path) -> None:
    results = _results(tmp_path).model_copy(update={"caveats": ("a tiny demo caveat",)})
    text = render_markdown(results, {CorpusName.WIKITEXT2: "kl.png"})
    lines = text.splitlines()
    assert lines[lines.index("## Caveats") + 2] == "- a tiny demo caveat"
    clean = render_markdown(
        results.model_copy(update={"caveats": ()}), {CorpusName.WIKITEXT2: "kl.png"}
    )
    assert "## Caveats" not in clean


@pytest.mark.integration
def test_report_sections_run_from_disclaimer_through_corpus_tables_to_environment(
    tmp_path: Path,
) -> None:
    run = run_eval(_two_corpus_config(), _ctx(tmp_path))
    results = run.model_copy(update={"caveats": ()})
    plots = {c.name: f"kl_{c.name.value}.png" for c in results.config.corpora}
    text = render_markdown(results, plots)
    assert _headings(text) == ["# fake", "## wikitext2", "## c4", "## Environment"]
    assert text.index("tuned for different goals") < text.index("## wikitext2")
    assert "![mean KL](kl_wikitext2.png)" in text
    assert "![mean KL](kl_c4.png)" in text


@pytest.mark.integration
def test_regeneration_loads_no_model_and_opens_no_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "out" / "fake"
    _ = run_and_write(make_config(("q-small",)), _ctx(tmp_path), tmp_path / "out")
    original = (run_dir / "report.md").read_text(encoding="utf-8")

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("regeneration reached for a model or the network")

    monkeypatch.setattr(HfModel, "load", forbidden)
    monkeypatch.setattr(hf_model, "snapshot_download", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _ = regenerate_report(run_dir)
    assert (run_dir / "report.md").read_text(encoding="utf-8") == original


def _tiny_checkpoint(directory: Path) -> None:
    _ = torch.manual_seed(3)
    config = LlamaConfig(
        vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
    )  # fmt: skip
    LlamaForCausalLM(config).save_pretrained(directory, safe_serialization=True)


def _records(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_folder_log_holds_timestamped_records_of_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_PACKAGE)
    config = make_config(("q-small",))
    _ = run_and_write(config, _ctx(tmp_path), tmp_path / "out")
    records = _records(tmp_path / "out" / config.name / "run.jsonl")
    assert records
    assert all(set(r) == {"time", "level", "logger", "message"} for r in records)
    messages = [r["message"] for r in records]
    assert any(m.startswith("reference scored on wikitext2") for m in messages)
    assert any(m == "q-small scored on wikitext2" for m in messages)


def test_run_folder_log_names_the_resolved_revision_of_a_loaded_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=_PACKAGE)

    class _Api:
        def model_info(self, repo_id: str, revision: str | None = None) -> object:
            return type("Info", (), {"sha": SHA, "gated": False})()

    checkpoint = tmp_path / "ckpt"
    _tiny_checkpoint(checkpoint)
    monkeypatch.setattr(hf_model, "HfApi", _Api)
    monkeypatch.setattr(hf_model, "snapshot_download", lambda repo_id, revision: str(checkpoint))
    log = tmp_path / "run" / "run.jsonl"
    with run_event_log(log):
        _ = HfModel(Dtype.FP32, "cpu").load(ModelRef(repo_id="org/tiny", revision=SHA))
    loads = [r["message"] for r in _records(log) if r["message"].startswith("load ")]
    assert len(loads) == 1
    assert f"org/tiny@{SHA}" in loads[0]


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_an_interrupted_run_leaves_no_failed_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: type[BaseException]
) -> None:
    def stop(*_args: object) -> Path:
        raise interrupt()

    monkeypatch.setattr(wiring, "run_report", stop)
    config = make_config(("q-small",))
    with pytest.raises(interrupt):
        _ = run_and_write(config, _ctx(tmp_path), tmp_path / "out")
    assert not (tmp_path / "out" / config.name / "FAILED.md").exists()


def test_index_lists_run_folders_in_alphabetical_order_of_name(tmp_path: Path) -> None:
    for name in ("b-run", "a-run"):  # the later-finished folder sorts last
        (tmp_path / name).mkdir()
        _ = (tmp_path / name / "report.md").write_text("# r", encoding="utf-8")
    links = write_index(tmp_path).read_text(encoding="utf-8").splitlines()
    entries = [line for line in links if line.startswith("- ")]
    assert entries == ["- [a-run](a-run/report.md)", "- [b-run](b-run/report.md)"]


@pytest.mark.integration
def test_mean_kl_recomputed_from_the_per_window_file_matches_the_stored_value(
    tmp_path: Path,
) -> None:
    config = make_config(("q-small", "q-big"))
    _ = run_and_write(config, _ctx(tmp_path), tmp_path / "out")
    run_dir = tmp_path / "out" / config.name
    results = load_results(run_dir / "results.json")
    windows = read_per_window(run_dir / PER_WINDOW_FILE)
    for quant in results.quants:
        for corpus, score in quant.scores.items():
            recomputed = float(windows[(quant.quant.name, corpus.value)].kl.mean())
            assert recomputed == pytest.approx(score.mean_kl.estimate, rel=_REL_TOL)


@pytest.mark.integration
def test_regeneration_of_a_two_quant_two_corpus_run_fits_the_time_budget(tmp_path: Path) -> None:
    config = _two_corpus_config()
    _ = run_and_write(config, _ctx(tmp_path), tmp_path / "out")
    started = time.perf_counter()
    _ = regenerate_report(tmp_path / "out" / config.name)
    assert time.perf_counter() - started <= _NFR_BUDGET_S
