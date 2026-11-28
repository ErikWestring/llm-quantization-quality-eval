"""Layer analysis criteria on a layer-count mismatch, the layer table's contents and the probe size."""

from pathlib import Path
from typing import override

import pytest
import torch
from fakes import ENV, WINDOWS, FakeCorpus, TinyLlamaModels, make_config
from transformers import LlamaConfig, LlamaForCausalLM

from llm_quantization_quality_eval.adapters.analysis import layer_diff
from llm_quantization_quality_eval.adapters.analysis.layer_diff import (
    LOCAL,
    PROPAGATED,
    LayerDiff,
    measure_layer_diff,
)
from llm_quantization_quality_eval.adapters.layer_tables import render_layers
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app import layer_views
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.layer_views import PROBE_WINDOWS, run_report
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import ModelRef

_VOCAB = 32
_PROMPT = tuple(range(9))


def _llama(layers: int) -> torch.nn.Module:
    _ = torch.manual_seed(3)
    config = LlamaConfig(
        vocab_size=_VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
    )  # fmt: skip
    return LlamaForCausalLM(config).eval().requires_grad_(False)


class _ShallowQuantModels(TinyLlamaModels):
    """The reference has two layers; any model whose name contains `shallow` has one."""

    @override
    def load(self, ref: ModelRef) -> LoadedModel:
        loaded = super().load(ref)
        if "shallow" not in ref.repo_id:
            return loaded
        return LoadedModel(
            ref=ref, directory=Path("."), module=_llama(1), size_bytes=1000, param_count=1000
        )


def test_a_quant_with_fewer_layers_is_refused_naming_the_reference_modules_it_lacks() -> None:
    with pytest.raises(ValueError, match=r"never reached reference modules.*layers\.1"):
        _ = measure_layer_diff(_llama(2), _llama(1), [_PROMPT])


@pytest.mark.integration
def test_a_layer_count_mismatch_leaves_the_headline_report_and_says_so_in_layers_md(
    tmp_path: Path,
) -> None:
    config = make_config(("q-shallow",))
    ctx = RunContext(_ShallowQuantModels(), FakeCorpus(), tmp_path / "cache", ENV, layer_views=True)
    run_dir = tmp_path / "run"
    report = run_report(config, ctx, run_dir)
    assert report == run_dir / "report.md"
    assert "| q-shallow |" in report.read_text("utf-8")
    assert load_results(run_dir / "results.json").quants[0].quant.name == "q-shallow"
    layers = (run_dir / "layers.md").read_text(encoding="utf-8")
    assert "Not measured: ValueError: quantized forward never reached reference modules" in layers


def _diff(per_module: dict[str, dict[str, float]]) -> LayerDiff:
    return LayerDiff(
        probe_sha="p", source_sha="s", build_sha="b", per_module=per_module, per_linear={}
    )


def test_layer_table_lists_modules_by_local_error_with_the_largest_first() -> None:
    errors = {"layers.0.mlp": 0.2, "layers.1.self_attn": 0.9, "layers.2.mlp": 0.5}
    diff = _diff({k: {LOCAL: v, PROPAGATED: v / 2} for k, v in errors.items()})
    rows = [r for r in render_layers({"q4": diff}).splitlines() if r.startswith("| layers.")]
    assert [r.split(" | ")[0] for r in rows] == [
        "| layers.1.self_attn",
        "| layers.2.mlp",
        "| layers.0.mlp",
    ]
    assert "sentence" not in render_layers({"q4": diff}).lower()


@pytest.mark.integration
def test_layer_analysis_reads_only_the_probe_windows_of_the_first_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []
    real = layer_diff.measure_layer_diff

    def spy(
        reference: torch.nn.Module, quantized: torch.nn.Module, prompts: list[tuple[int, ...]]
    ) -> dict[str, dict[str, float]]:
        seen.append(len(prompts))
        return real(reference, quantized, prompts)

    monkeypatch.setattr(layer_views, "measure_layer_diff", spy)
    config = make_config(("q-small",))
    ctx = RunContext(TinyLlamaModels(), FakeCorpus(), tmp_path / "cache", ENV, layer_views=True)
    prompts = layer_views._probe(config, ctx)
    reference = ctx.models.load(config.reference)
    built = ctx.models.load(config.quants[0].model)
    diff = layer_views._measurer(prompts, [])(reference, config.quants[0], built)
    assert diff is not None
    assert seen == [PROBE_WINDOWS]
    assert PROBE_WINDOWS < WINDOWS
