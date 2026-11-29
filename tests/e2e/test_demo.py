"""E2E: the demo scores a real tiny Llama against its own int4 round trip and writes a valid report."""

from pathlib import Path

import pytest
from fakes import ENV, SHA, FakeCorpus, FakeModels, TinyLlamaModels, make_config

from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.demo import (
    run_demo,
    run_selfcheck,
    with_demo_quant,
)
from llm_quantization_quality_eval.app.wiring import run_and_write
from llm_quantization_quality_eval.core.schema import (
    DEMO_INT4_REPO,
    CorpusName,
    ModelRef,
    QuantSpec,
)


@pytest.mark.e2e
def test_selfcheck_passes_on_a_real_tiny_llama(tmp_path: Path) -> None:
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    config = make_config(("x",)).model_copy(update={"quants": (quant,)})
    ctx = RunContext(TinyLlamaModels(), FakeCorpus(), tmp_path / "c", ENV)
    run_selfcheck(config, ctx, tmp_path / "out")
    run_dir = tmp_path / "out"
    results = load_results(run_dir / "results.json")
    assert (run_dir / "report.md").is_file()
    assert all(floor.estimate <= 1e-5 for floor in results.floors.values())
    assert all(
        score.mean_kl.estimate > 0 for quant in results.quants for score in quant.scores.values()
    )


def test_run_path_serves_the_demo_quant_without_the_hub(tmp_path: Path) -> None:
    """`qeval run configs/demo-cpu.toml` goes through run_and_write, not run_demo."""
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    config = make_config(("x",)).model_copy(update={"quants": (quant,)})
    ctx = RunContext(TinyLlamaModels(), FakeCorpus(), tmp_path / "c", ENV)
    report = run_and_write(config, with_demo_quant(config, ctx), tmp_path / "out")
    results = load_results(report.parent / "results.json")
    assert [q.quant.name for q in results.quants] == ["rtn-int4"]


def test_with_demo_quant_leaves_a_hub_only_config_alone(tmp_path: Path) -> None:
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "c", ENV)
    assert with_demo_quant(make_config(("q-small",)), ctx) is ctx


def test_selfcheck_refuses_a_quant_identical_to_the_reference(tmp_path: Path) -> None:
    ctx = RunContext(FakeModels(), FakeCorpus(), tmp_path / "c", ENV)
    with pytest.raises(ValueError, match="never quantized"):
        run_selfcheck(make_config(("q-clone",)), ctx, tmp_path / "out")


def test_demo_quant_is_scored_and_sized_as_packed_int4(tmp_path: Path) -> None:
    base = make_config(("x",))
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    config = base.model_copy(update={"quants": (quant,)})
    ctx = RunContext(TinyLlamaModels(), FakeCorpus(), tmp_path / "c", ENV, layer_views=True)
    report = run_demo(config, ctx, tmp_path / "out")
    for name in ("layers.md", "layers.png"):
        assert (report.parent / name).stat().st_size > 0
    results = load_results(report.parent / "results.json")
    score = results.quants[0].scores[CorpusName.WIKITEXT2]
    assert score.mean_kl.estimate > 0
    assert score.times_floor > 1
    assert results.quants[0].size_bytes is None  # no checkpoint is written, so no size is claimed
    assert "rtn-int4" in report.read_text(encoding="utf-8")
