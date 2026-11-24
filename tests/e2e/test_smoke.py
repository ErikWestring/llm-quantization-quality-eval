"""smoke and run_all on fake ports."""

from pathlib import Path

import pytest
from fakes import ENV, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.run_all import run_all
from llm_quantization_quality_eval.app.smoke import SMOKE_CTX, smoke, smoke_comparison
from llm_quantization_quality_eval.core.platform.errors import GatedModel, SuiteFailed


def _open(repo_id: str) -> None:
    return None


def _ctx(cache_root: Path) -> RunContext:
    return RunContext(FakeModels(), FakeCorpus(), cache_root / "cache", ENV)


def test_smoke_reports_the_window_it_scored() -> None:
    report = smoke(make_config(("q-small",)), FakeModels(), FakeCorpus(), _open)
    assert report.positions == 8
    assert report.vocab == 32
    assert report.max_normalisation_error < 1e-3


def test_smoke_refuses_a_gated_quant_before_loading_anything() -> None:
    models = FakeModels()

    def closed(repo_id: str) -> None:
        if repo_id.endswith("q-small"):
            raise GatedModel(repo_id)

    with pytest.raises(GatedModel):
        _ = smoke(make_config(("q-small",)), models, FakeCorpus(), closed)
    assert models.loads == []


def test_run_all_writes_each_run_and_an_index(tmp_path: Path) -> None:
    first = make_config(("q-small",)).model_copy(update={"name": "one"})
    second = make_config(("q-big",)).model_copy(update={"name": "two"})
    index = run_all([first, second], _ctx(tmp_path), tmp_path / "out")
    assert "[one](one/report.md)" in index.read_text(encoding="utf-8")
    assert load_results(tmp_path / "out" / "two" / "results.json").config.name == "two"


def test_run_all_refuses_duplicate_names(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    with pytest.raises(ValueError, match="unique"):
        _ = run_all([config, config], _ctx(tmp_path), tmp_path)
    assert list(tmp_path.iterdir()) == [], "no run starts before the refusal"


def test_smoke_comparison_scores_only_the_first_quant_on_a_mini_protocol(tmp_path: Path) -> None:
    results = smoke_comparison(make_config(("q-small", "q-big")), _ctx(tmp_path))
    assert [q.quant.name for q in results.quants] == ["q-small"]
    assert results.config.protocol.ctx == SMOKE_CTX
    assert results.config.name == "fake-smoke"


def test_smoke_comparison_refuses_a_quant_identical_to_the_reference(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="never quantized"):
        _ = smoke_comparison(make_config(("q-clone",)), _ctx(tmp_path))


def test_run_all_skips_a_finished_config_and_reruns_a_changed_one(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    _ = run_all([config], _ctx(tmp_path), tmp_path / "out")
    models = FakeModels()
    ctx = RunContext(models, FakeCorpus(), tmp_path / "cache", ENV)
    _ = run_all([config], ctx, tmp_path / "out")
    assert models.loads == []
    changed = make_config(("q-big",)).model_copy(update={"name": config.name})
    _ = run_all([changed], ctx, tmp_path / "out")
    assert models.loads == ["org/ref", "org/q-big"]


def test_run_all_continues_past_a_failure_then_reports_it(tmp_path: Path) -> None:
    bad = make_config(("q-clone",)).model_copy(update={"name": "bad"})
    good = make_config(("q-small",)).model_copy(update={"name": "good"})
    out = tmp_path / "out"
    with pytest.raises(SuiteFailed, match="1 of 2 configs failed: bad"):
        _ = run_all([bad, good], _ctx(tmp_path), out)
    assert load_results(out / "good" / "results.json").config.name == "good"
    assert (out / "INDEX.md").exists()
