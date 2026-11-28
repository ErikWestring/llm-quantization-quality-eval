"""A whole run under the default full-vocabulary KL: per-corpus traces, exact KL, floor, cleanup."""

from pathlib import Path
from typing import override

import pytest
import torch
from fakes import ENV, WINDOWS, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import CorpusName, KlMethod, RunConfig


def _full_config(quants: tuple[str, ...]) -> RunConfig:
    config = make_config(quants)
    protocol = config.protocol.model_copy(update={"kl_method": KlMethod.FULL})
    return config.model_copy(update={"protocol": protocol})


def _ctx(models: FakeModels, cache_root: Path) -> RunContext:
    return RunContext(models, FakeCorpus(), cache_root, ENV)


def test_a_full_run_scores_every_window_exactly_and_frees_the_traces(tmp_path: Path) -> None:
    results = run_eval(_full_config(("q-small", "q-big")), _ctx(FakeModels(), tmp_path))
    small, big = (r.scores[CorpusName.WIKITEXT2] for r in results.quants)
    assert 0 < small.mean_kl.estimate < big.mean_kl.estimate
    assert small.exact is not None
    assert small.exact.windows == WINDOWS
    assert small.exact.full_kl == pytest.approx(small.mean_kl.estimate)
    assert small.exact.full_kl >= small.exact.topk_kl > 0  # top-k is a lower bound
    assert not list((tmp_path / "full").rglob("*.safetensors"))


def test_the_full_floor_is_measured_against_the_batch_one_trace(tmp_path: Path) -> None:
    models = FakeModels()
    results = run_eval(_full_config(("q-small",)), _ctx(models, tmp_path))
    assert 0 <= results.floors[CorpusName.WIKITEXT2].estimate < 1e-5
    assert results.config.protocol.kl_method is KlMethod.FULL


def test_a_quant_with_a_larger_vocabulary_is_refused_under_full_kl(tmp_path: Path) -> None:
    class WideQuant(FakeModels):
        @override
        def forward_logprobs(
            self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
        ) -> torch.Tensor:
            out = super().forward_logprobs(model, window, batch_size)
            if not model.ref.repo_id.endswith("q-small"):
                return out
            pad = torch.full((*out.shape[:-1], 8), -30.0)
            return torch.cat([out, pad], dim=-1)

    with pytest.raises(ValueError, match="vocabulary is 40 tokens, the reference's 32"):
        _ = run_eval(_full_config(("q-small",)), _ctx(WideQuant(), tmp_path))
