"""run_eval end to end on fake ports: no network, no model, but the real cache, scoring and statistics."""

from importlib.metadata import version
from pathlib import Path
from typing import override

import pytest
import torch
from fakes import ENV, WINDOWS, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.eval_stages import AA_BATCH_SIZE, identity_of, stack_of
from llm_quantization_quality_eval.app.run_eval import FLOOR_RESOLUTION_NATS, run_eval
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    Dtype,
    EvalProtocol,
    ModelRef,
    RunConfig,
)
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import MIN_SUBSETS


def _ctx(models: FakeModels, cache_root: Path) -> RunContext:
    return RunContext(models, FakeCorpus(), cache_root, ENV)


@pytest.mark.integration
def test_more_noise_means_more_kl_and_results_validate(tmp_path: Path) -> None:
    models = FakeModels()
    results = run_eval(make_config(("q-small", "q-big")), _ctx(models, tmp_path))
    small, big = (r.scores[CorpusName.WIKITEXT2] for r in results.quants)
    assert 0 < small.mean_kl.estimate < big.mean_kl.estimate
    assert big.times_floor > small.times_floor > 1
    assert big.same_top_p.estimate <= small.same_top_p.estimate
    # the reported floor is the raw A/A mean (below the resolution here); only the divisor is clamped to it
    assert 0 <= results.floors[CorpusName.WIKITEXT2].estimate < FLOOR_RESOLUTION_NATS
    assert small.times_floor == pytest.approx(small.mean_kl.estimate / FLOOR_RESOLUTION_NATS)
    assert models.loads == ["org/ref", "org/q-small", "org/q-big"]


@pytest.mark.integration
def test_noise_floor_rescores_the_reference_at_a_second_batch_size(tmp_path: Path) -> None:
    models = FakeModels()
    results = run_eval(make_config(("q-small",)), _ctx(models, tmp_path))
    assert AA_BATCH_SIZE in models.batch_sizes
    assert models.batch_sizes.count(AA_BATCH_SIZE) == models.batch_sizes.count(1) // 3
    assert any("batch size 1 and 2" in note for note in results.caveats)


@pytest.mark.integration
def test_second_run_reuses_the_teacher_cache(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    first = run_eval(config, _ctx(FakeModels(), tmp_path))
    again = run_eval(config, _ctx(FakeModels(), tmp_path))
    assert again.quants[0].scores == first.quants[0].scores


@pytest.mark.integration
def test_reference_traces_stay_on_disk_after_runs(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    _ = run_eval(config, _ctx(FakeModels(), tmp_path))
    traces = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.safetensors")}
    assert traces
    _ = run_eval(config, _ctx(FakeModels(), tmp_path))
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.safetensors")} == traces


@pytest.mark.integration
def test_unquantized_clone_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="never quantized"):
        _ = run_eval(make_config(("q-clone",)), _ctx(FakeModels(), tmp_path))


@pytest.mark.integration
def test_nan_quant_outputs_are_refused_with_the_windows_named(tmp_path: Path) -> None:
    class NanQuantModels(FakeModels):
        @override
        def forward_logprobs(
            self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
        ) -> torch.Tensor:
            out = super().forward_logprobs(model, window, batch_size)
            return out * float("nan") if model.ref.repo_id.endswith("q-small") else out

    with pytest.raises(ValueError, match="non-finite per-window"):
        _ = run_eval(make_config(("q-small",)), _ctx(NanQuantModels(), tmp_path))


@pytest.mark.integration
def test_exact_windows_report_full_and_topk_kl_and_free_the_disk(tmp_path: Path) -> None:
    config = make_config(("q-small",))
    on = config.model_copy(
        update={"protocol": config.protocol.model_copy(update={"exact_windows": 2})}
    )
    results = run_eval(on, _ctx(FakeModels(), tmp_path))
    exact = results.quants[0].scores[CorpusName.WIKITEXT2].exact
    assert exact is not None
    assert exact.windows == 2
    assert exact.full_kl >= exact.topk_kl > 0  # top-k is a lower bound on the exact KL
    assert not list((tmp_path / "full").rglob("*.safetensors"))


def _with_exact(windows: int) -> RunConfig:
    config = make_config(("q-small",))
    return config.model_copy(
        update={"protocol": config.protocol.model_copy(update={"exact_windows": windows})}
    )


def test_a_corpus_too_short_to_bootstrap_is_refused_before_any_model_loads(
    tmp_path: Path,
) -> None:
    class ShortCorpus(FakeCorpus):
        @override
        def windows(
            self, corpus: CorpusRef, tokenizer: ModelRef, protocol: EvalProtocol
        ) -> torch.Tensor:
            return super().windows(corpus, tokenizer, protocol)[: MIN_SUBSETS - 1]

    models = FakeModels()
    with pytest.raises(ConfigError, match=f"wikitext2 gave {MIN_SUBSETS - 1} windows"):
        _ = run_eval(make_config(("q-small",)), RunContext(models, ShortCorpus(), tmp_path, ENV))
    assert models.loads == []


def test_traces_are_freed_when_the_reference_stage_fails(tmp_path: Path) -> None:
    class FailAfterTraces(FakeModels):
        @override
        def forward_logprobs(
            self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
        ) -> torch.Tensor:
            if len(self.batch_sizes) > 2 * WINDOWS:  # scored twice, one window traced
                raise RuntimeError("boom")
            return super().forward_logprobs(model, window, batch_size)

    with pytest.raises(RuntimeError, match="boom"):
        _ = run_eval(_with_exact(2), _ctx(FailAfterTraces(), tmp_path))
    assert not list((tmp_path / "full").rglob("*.safetensors"))


@pytest.mark.integration
def test_traces_are_freed_when_a_quant_fails(tmp_path: Path) -> None:
    config = _with_exact(2)
    clone = config.model_copy(update={"quants": make_config(("q-clone",)).quants})
    with pytest.raises(ValueError, match="never quantized"):
        _ = run_eval(clone, _ctx(FakeModels(), tmp_path))
    assert not list((tmp_path / "full").rglob("*.safetensors"))


@pytest.mark.integration
def test_exact_check_is_off_by_default(tmp_path: Path) -> None:
    results = run_eval(make_config(("q-small",)), _ctx(FakeModels(), tmp_path))
    assert results.quants[0].scores[CorpusName.WIKITEXT2].exact is None
    assert not (tmp_path / "full").exists()


def test_dtype_is_part_of_the_teacher_identity() -> None:
    fp32 = make_config(("q-small",))
    bf16 = fp32.model_copy(
        update={"protocol": fp32.protocol.model_copy(update={"dtype": Dtype.BF16})}
    )
    corpus = fp32.corpora[0]
    assert identity_of(fp32, corpus, "s").model_hash != identity_of(bf16, corpus, "s").model_hash


def test_the_software_stack_is_part_of_the_teacher_identity() -> None:
    config, corpus = make_config(("q-small",)), make_config(("q-small",)).corpora[0]
    old = identity_of(config, corpus, "torch=2.13,transformers=5.0,device=cpu")
    new = identity_of(config, corpus, "torch=2.14,transformers=5.0,device=cpu")
    assert old.model_hash != new.model_hash


def test_the_stack_names_qeval_the_libraries_and_the_device() -> None:
    loaded = FakeModels().load(make_config(("q-small",)).reference)
    stack = stack_of(loaded)
    qeval = version("llm-quantization-quality-eval")
    assert stack.startswith(f"qeval={qeval},torch={torch.__version__},transformers=")
    assert stack.endswith(",device=cpu")


@pytest.mark.integration
def test_a_quant_with_a_larger_vocabulary_is_refused(tmp_path: Path) -> None:
    class PaddedVocabModels(FakeModels):
        @override
        def forward_logprobs(
            self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
        ) -> torch.Tensor:
            out = super().forward_logprobs(model, window, batch_size)
            if not model.ref.repo_id.endswith("q-small"):
                return out
            padded = torch.full((out.shape[0], 8), -1e4)
            return torch.cat([out, padded], dim=-1).log_softmax(-1)

    with pytest.raises(ValueError, match="vocabulary is 40 tokens, the reference's 32"):
        _ = run_eval(make_config(("q-small",)), _ctx(PaddedVocabModels(), tmp_path))


@pytest.mark.integration
def test_a_larger_vocabulary_is_refused_by_the_exact_check_with_the_clear_message(
    tmp_path: Path,
) -> None:
    class PaddedVocabModels(FakeModels):
        @override
        def forward_logprobs(
            self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
        ) -> torch.Tensor:
            out = super().forward_logprobs(model, window, batch_size)
            if not model.ref.repo_id.endswith("q-small"):
                return out
            padded = torch.full((out.shape[0], 8), -1e4)
            return torch.cat([out, padded], dim=-1).log_softmax(-1)

    config = make_config(("q-small",))
    config = config.model_copy(
        update={"protocol": config.protocol.model_copy(update={"exact_windows": 2})}
    )
    with pytest.raises(ValueError, match="vocabulary is 40 tokens, the reference's 32"):
        _ = run_eval(config, _ctx(PaddedVocabModels(), tmp_path))
