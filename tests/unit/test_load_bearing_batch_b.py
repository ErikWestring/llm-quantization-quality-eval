"""Batch B: 20 more tests on the load-bearing paths, different cases from batch A. Per path two
hypothesis properties, one failing and one passing example. Paths: top-k KL, bootstrap CI,
run_eval, config/results schema, teacher cache."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fakes import ENV, FakeCorpus, FakeModels, make_config
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from llm_quantization_quality_eval.adapters.teacher.teacher_cache import tokens_digest
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.core.results import Results
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    EvalProtocol,
    ModelRef,
    RunConfig,
)
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import (
    TooFewSubsets,
    bootstrap_mean_ci,
)
from llm_quantization_quality_eval.core.scoring.divergence import topk_kl, topk_of

_FAST = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_PIPELINE = settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_SEEDS = st.integers(min_value=0, max_value=2**32 - 1)
_POSITIONS, _VOCAB = 5, 32


def _logprobs(seed: int, scale: float = 2.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(_POSITIONS, _VOCAB, generator=gen) * scale, dim=-1)


# ---- top-k KL ---------------------------------------------------------------------------------


@_FAST
@given(seed=_SEEDS, top_k=st.integers(1, _VOCAB))
def test_cached_top_k_is_sorted_unique_and_leaves_a_non_negative_tail(
    seed: int, top_k: int
) -> None:
    cached = topk_of(_logprobs(seed), top_k)
    assert cached.ids.shape == (_POSITIONS, top_k)
    assert bool((cached.logprobs[:, :-1] >= cached.logprobs[:, 1:]).all())
    assert all(len(set(row.tolist())) == top_k for row in cached.ids)
    assert bool((cached.tail >= -1e-6).all())


@_FAST
@given(seed=_SEEDS, other=_SEEDS)
def test_kl_returns_one_value_and_one_flag_per_position(seed: int, other: int) -> None:
    kl, agree = topk_kl(topk_of(_logprobs(seed), 6), _logprobs(other))
    assert kl.shape == (_POSITIONS,)
    assert agree.shape == (_POSITIONS,)
    assert agree.dtype == torch.bool


def test_top_k_larger_than_the_vocabulary_is_refused() -> None:
    with pytest.raises(RuntimeError, match="out of range"):
        _ = topk_of(_logprobs(1), _VOCAB + 1)


def test_kl_of_a_sharper_student_is_larger_than_of_a_close_one() -> None:
    teacher = _logprobs(3)
    close = torch.log_softmax(teacher + 0.01 * torch.randn_like(teacher), dim=-1)
    far = _logprobs(4, scale=6.0)
    cached = topk_of(teacher, 8)
    assert float(topk_kl(cached, close)[0].mean()) < float(topk_kl(cached, far)[0].mean())


# ---- bootstrap CI -----------------------------------------------------------------------------


@_FAST
@given(value=st.floats(-100, 100, allow_nan=False), seed=_SEEDS)
def test_a_constant_sample_has_a_zero_width_interval(value: float, seed: int) -> None:
    ci = bootstrap_mean_ci(np.full(60, value), seed=seed)
    assert ci.low == pytest.approx(value, abs=1e-9)
    assert ci.high == pytest.approx(value, abs=1e-9)


@_FAST
@given(seed=_SEEDS, shift=st.floats(-50, 50, allow_nan=False))
def test_shifting_the_sample_shifts_the_whole_interval(seed: int, shift: float) -> None:
    sample = np.random.default_rng(seed).normal(0.0, 1.0, 60)
    base = bootstrap_mean_ci(sample, seed=3)
    moved = bootstrap_mean_ci(sample + shift, seed=3)
    assert moved.mean == pytest.approx(base.mean + shift, abs=1e-6)
    assert moved.low == pytest.approx(base.low + shift, abs=1e-6)
    assert moved.high == pytest.approx(base.high + shift, abs=1e-6)


@pytest.mark.parametrize("size", [0, 1, 5])
def test_a_sample_too_small_to_split_into_subsets_is_refused(size: int) -> None:
    with pytest.raises(TooFewSubsets, match="30 disjoint subsets"):
        _ = bootstrap_mean_ci(np.ones(size), seed=1)


def test_a_noisier_sample_gets_a_wider_interval() -> None:
    gen = np.random.default_rng(5)
    calm = bootstrap_mean_ci(gen.normal(0, 1, 600), seed=1)
    noisy = bootstrap_mean_ci(gen.normal(0, 5, 600), seed=1)
    assert noisy.high - noisy.low > calm.high - calm.low


# ---- run_eval ---------------------------------------------------------------------------------

_QUANT_SETS = st.sampled_from([("q-small",), ("q-big",), ("q-small", "q-big")])


def _run(quants: tuple[str, ...]) -> Results:
    with tempfile.TemporaryDirectory() as tmp:
        return run_eval(make_config(quants), RunContext(FakeModels(), FakeCorpus(), Path(tmp), ENV))


@_PIPELINE
@given(quants=_QUANT_SETS)
@pytest.mark.integration
def test_the_same_config_gives_equal_results_twice(quants: tuple[str, ...]) -> None:
    assert _run(quants) == _run(quants)


def test_a_run_with_no_quant_is_refused() -> None:
    config = make_config(("q-small",))
    with pytest.raises(ValueError, match="at least one quant"):
        _ = RunConfig.model_validate({**config.model_dump(), "quants": ()})


@pytest.mark.integration
def test_scores_stay_inside_their_valid_ranges() -> None:
    score = _run(("q-small",)).quants[0].scores[CorpusName.WIKITEXT2]
    assert 0.0 <= score.same_top_p.estimate <= 1.0
    assert score.mean_kl.low <= score.mean_kl.estimate <= score.mean_kl.high
    assert score.max_kl >= score.p999_kl >= score.p99_kl >= score.median_kl


# ---- config / results schema ------------------------------------------------------------------


@_FAST
@given(ctx=st.integers(max_value=0, min_value=-1000))
def test_a_non_positive_context_is_refused(ctx: int) -> None:
    protocol = make_config(("q-small",)).protocol
    with pytest.raises(ValueError, match="must be >= 1"):
        _ = EvalProtocol.model_validate({**dict(protocol), "ctx": ctx})


@_FAST
@given(repo=st.from_regex(r"[a-z][a-z0-9-]{0,10}/[a-z][a-z0-9.-]{0,10}", fullmatch=True))
def test_a_model_ref_keeps_its_repo_id_through_json(repo: str) -> None:
    ref = ModelRef(repo_id=repo, revision="a" * 40)
    assert ModelRef.model_validate_json(ref.model_dump_json()).repo_id == repo


def test_a_run_with_no_corpus_is_refused() -> None:
    config = make_config(("q-small",))
    with pytest.raises(ValueError, match="at least one corpus"):
        _ = RunConfig.model_validate({**config.model_dump(), "corpora": ()})


def test_a_protocol_whose_tokens_equal_one_window_is_accepted() -> None:
    protocol = make_config(("q-small",)).protocol
    ok = EvalProtocol.model_validate({**dict(protocol), "tokens": protocol.ctx})
    assert ok.tokens == ok.ctx


# ---- teacher cache ----------------------------------------------------------------------------

_PROMPTS = st.lists(
    st.lists(st.integers(0, 50_000), min_size=1, max_size=20), min_size=1, max_size=5
)


@_FAST
@given(prompts=_PROMPTS)
def test_token_digest_is_a_64_char_hex_string(prompts: list[list[int]]) -> None:
    digest = tokens_digest(prompts)
    assert len(digest) == 64
    _ = int(digest, 16)


@_FAST
@given(prompts=_PROMPTS, extra=st.lists(st.integers(0, 50_000), min_size=1, max_size=5))
def test_token_digest_changes_when_a_prompt_is_added(
    prompts: list[list[int]], extra: list[int]
) -> None:
    assert tokens_digest(prompts) != tokens_digest([*prompts, extra])


def test_token_digest_separates_prompt_boundaries() -> None:
    assert tokens_digest([[1, 2], [3]]) != tokens_digest([[1], [2, 3]])


def test_token_digest_is_stable_for_equal_input() -> None:
    assert tokens_digest([[1, 2], [3]]) == tokens_digest([[1, 2], [3]])


def test_model_ref_with_a_short_revision_is_refused() -> None:
    with pytest.raises(ValidationError):
        _ = ModelRef(repo_id="org/model", revision="abc123")
