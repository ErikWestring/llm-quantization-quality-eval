"""A whole run under the default full-vocabulary KL: per-corpus traces, exact KL, floor, cleanup."""

from collections.abc import Sequence
from pathlib import Path
from typing import override

import numpy as np
import pytest
import torch
from fakes import ENV, WINDOWS, FakeCorpus, FakeModels, make_config, model_ref

from llm_quantization_quality_eval.adapters.analysis.layer_diff import LayerDiff
from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.eval_stages import AA_BATCH_SIZE
from llm_quantization_quality_eval.app.run_eval import run_eval, run_eval_detailed
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    KlMethod,
    QuantSpec,
    RunConfig,
)
from llm_quantization_quality_eval.core.scoring.judge_models import CacheKey, ShardId

_TWO_CORPORA = (CorpusName.WIKITEXT2, CorpusName.C4)


def _full_config(
    quants: tuple[str, ...], corpora: tuple[CorpusName, ...] = (CorpusName.WIKITEXT2,)
) -> RunConfig:
    config = make_config(quants, corpora)
    protocol = config.protocol.model_copy(update={"kl_method": KlMethod.FULL})
    return config.model_copy(update={"protocol": protocol})


def _ctx(models: FakeModels, cache_root: Path) -> RunContext:
    return RunContext(models, FakeCorpus(), cache_root, ENV)


def _spy_on_trace_saves(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the window index of every trace `FullTraceStore.save` writes."""
    saved: list[int] = []
    real_save = FullTraceStore.save

    def spy(  # noqa: PLR0917 - mirrors FullTraceStore.save
        self: FullTraceStore,
        key: CacheKey,
        shard: ShardId,
        index: int,
        token_ids: Sequence[int],
        logprobs: torch.Tensor,
    ) -> None:
        saved.append(index)
        real_save(self, key, shard, index, token_ids, logprobs)

    monkeypatch.setattr(FullTraceStore, "save", spy)
    return saved


def _numpy_mean_kl(config: RunConfig, quant: str) -> float:
    """Mean per-position KL(reference || quant) over every window, in plain float64 numpy."""
    models = FakeModels()
    ref, student = models.load(model_ref("ref")), models.load(model_ref(quant))
    corpus = config.corpora[0]
    windows = FakeCorpus().windows(corpus, config.reference, config.protocol)
    kls: list[float] = []
    for window in windows:
        p = models.forward_logprobs(ref, window).numpy().astype(np.float64)
        q = models.forward_logprobs(student, window).numpy().astype(np.float64)
        kls.append(float((np.exp(p) * (p - q)).sum(-1).mean()))
    return float(np.mean(kls))


class _PerturbedBatchTwo(FakeModels):
    """The reference's batch-2 forward differs slightly from its batch-1 trace: a real A/A noise."""

    @override
    def forward_logprobs(
        self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        out = super().forward_logprobs(model, window, batch_size)
        if batch_size != AA_BATCH_SIZE:
            return out
        gen = torch.Generator().manual_seed(int(window.sum()) + 1)
        return torch.log_softmax(out + 1e-2 * torch.randn(out.shape, generator=gen), dim=-1)


@pytest.mark.integration
def test_a_full_run_scores_every_window_exactly_and_frees_the_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _spy_on_trace_saves(monkeypatch)
    config = _full_config(("q-small", "q-big"))
    results = run_eval(config, _ctx(FakeModels(), tmp_path))
    small, big = (r.scores[CorpusName.WIKITEXT2] for r in results.quants)
    assert 0 < small.mean_kl.estimate < big.mean_kl.estimate
    assert small.mean_kl.estimate == pytest.approx(_numpy_mean_kl(config, "q-small"), rel=1e-4)
    assert big.mean_kl.estimate == pytest.approx(_numpy_mean_kl(config, "q-big"), rel=1e-4)
    assert small.exact is not None
    assert small.exact.windows == WINDOWS
    assert small.exact.full_kl >= small.exact.topk_kl > 0  # top-k is a lower bound
    assert sorted(saved) == list(range(WINDOWS))  # every window's trace was written ...
    assert not list((tmp_path / "full").rglob("*.safetensors"))  # ... and is gone


@pytest.mark.integration
def test_the_full_floor_is_measured_against_the_batch_one_trace(tmp_path: Path) -> None:
    results = run_eval(_full_config(("q-small",)), _ctx(FakeModels(), tmp_path))
    assert 0 <= results.floors[CorpusName.WIKITEXT2].estimate < 1e-5
    assert results.config.protocol.kl_method is KlMethod.FULL


@pytest.mark.integration
def test_the_full_floor_is_positive_when_the_batch_two_forward_differs(tmp_path: Path) -> None:
    results = run_eval(_full_config(("q-small",)), _ctx(_PerturbedBatchTwo(), tmp_path))
    assert results.floors[CorpusName.WIKITEXT2].estimate > 1e-6


def test_full_never_writes_the_top_k_cache(tmp_path: Path) -> None:
    _ = run_eval(_full_config(("q-small",)), _ctx(FakeModels(), tmp_path))
    written = [
        p for p in tmp_path.rglob("*.safetensors") if "full" not in p.relative_to(tmp_path).parts
    ]
    assert not written


@pytest.mark.integration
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


def test_full_over_two_corpora_merges_floors_scores_and_window_rows(tmp_path: Path) -> None:
    config = _full_config(("q-small", "q-big"), _TWO_CORPORA)
    run = run_eval_detailed(config, _ctx(FakeModels(), tmp_path))
    assert set(run.results.floors) == set(_TWO_CORPORA)
    for result in run.results.quants:
        assert set(result.scores) == set(_TWO_CORPORA)
    arms = {(row.arm, row.corpus) for row in run.windows}
    expected = {
        (arm, corpus.value)
        for arm in ("q-small", "q-big", "reference-aa")
        for corpus in _TWO_CORPORA
    }
    assert arms == expected
    assert all(len(row.kl) == WINDOWS for row in run.windows)


def test_layer_views_are_measured_in_the_first_pass_only(tmp_path: Path) -> None:
    measured: list[str] = []

    def measure(_ref: LoadedModel, quant: QuantSpec, _built: LoadedModel) -> LayerDiff | None:
        measured.append(quant.name)
        return None

    config = _full_config(("q-small", "q-big"), _TWO_CORPORA)  # two passes under FULL
    _ = run_eval_detailed(config, _ctx(FakeModels(), tmp_path), measure)
    assert measured == ["q-small", "q-big"]


class _RaisesOn(FakeModels):
    """Raises once a forward hits the chosen model (and, for the reference, only the A/A batch)."""

    def __init__(self, repo_suffix: str, batch_size: int) -> None:
        super().__init__()
        self._suffix: str = repo_suffix
        self._batch: int = batch_size

    @override
    def forward_logprobs(
        self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        if model.ref.repo_id.endswith(self._suffix) and batch_size == self._batch:
            raise RuntimeError("forced failure")
        return super().forward_logprobs(model, window, batch_size)


@pytest.mark.parametrize(
    ("suffix", "batch_size"), [("ref", AA_BATCH_SIZE), ("q-small", 1)], ids=["reference", "quant"]
)
def test_the_traces_are_dropped_when_a_stage_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, batch_size: int
) -> None:
    saved = _spy_on_trace_saves(monkeypatch)
    models = _RaisesOn(suffix, batch_size)
    with pytest.raises(RuntimeError, match="forced failure"):
        _ = run_eval(_full_config(("q-small",), _TWO_CORPORA), _ctx(models, tmp_path))
    assert saved  # traces existed when the failure hit
    assert not list((tmp_path / "full").rglob("*.safetensors"))


def test_topk_with_exact_windows_checks_that_many_windows_and_frees_the_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _spy_on_trace_saves(monkeypatch)
    config = make_config(("q-small",))
    protocol = config.protocol.model_copy(update={"exact_windows": 5})
    config = config.model_copy(update={"protocol": protocol})
    results = run_eval(config, _ctx(FakeModels(), tmp_path))
    exact = results.quants[0].scores[CorpusName.WIKITEXT2].exact
    assert exact is not None
    assert exact.windows == 5
    assert saved == list(range(5))
    assert not list((tmp_path / "full").rglob("*.safetensors"))
