"""Batch A: 20 tests on the load-bearing paths. Per path two hypothesis properties, one failing and
one passing example. Paths: top-k KL, bootstrap CI, run_eval, config/results schema, teacher cache."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fakes import ENV, FakeCorpus, FakeModels, make_config
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.special import rel_entr

from llm_quantization_quality_eval.adapters.teacher.teacher_cache import tokens_digest
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.run_eval import run_eval
from llm_quantization_quality_eval.core.results import Results
from llm_quantization_quality_eval.core.schema import EvalProtocol, ModelRef, RunConfig
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import bootstrap_mean_ci
from llm_quantization_quality_eval.core.scoring.divergence import topk_kl, topk_of

_FAST = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_PIPELINE = settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_SEEDS = st.integers(min_value=0, max_value=2**32 - 1)
_POSITIONS, _VOCAB, _TOP_K = 6, 40, 8


def _logprobs(seed: int, scale: float = 3.0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(_POSITIONS, _VOCAB, generator=gen) * scale, dim=-1)


# ---- top-k KL ---------------------------------------------------------------------------------


@_FAST
@given(seed=_SEEDS, other=_SEEDS)
def test_kl_is_never_negative_and_self_kl_is_zero(seed: int, other: int) -> None:
    teacher_lp = _logprobs(seed)
    cached = topk_of(teacher_lp, _TOP_K)
    kl, _ = topk_kl(cached, _logprobs(other))
    assert bool((kl >= 0).all())
    self_kl, agree = topk_kl(cached, teacher_lp)
    assert float(self_kl.max()) < 1e-4
    assert bool(agree.all())


@_FAST
@given(seed=_SEEDS, other=_SEEDS)
def test_topk_kl_never_exceeds_the_full_kl(seed: int, other: int) -> None:
    teacher_lp, student_lp = _logprobs(seed), _logprobs(other)
    kl, _ = topk_kl(topk_of(teacher_lp, _TOP_K), student_lp)
    full = rel_entr(teacher_lp.double().exp().numpy(), student_lp.double().exp().numpy()).sum(1)
    assert bool((kl.numpy() <= full + 1e-4).all())


def test_kl_refuses_a_student_with_another_position_count() -> None:
    cached = topk_of(_logprobs(1), _TOP_K)
    with pytest.raises(ValueError, match="positions"):
        _ = topk_kl(cached, _logprobs(1)[:-1])


def test_kl_of_a_shifted_student_is_positive_and_flags_disagreement() -> None:
    teacher_lp = _logprobs(2)
    student_lp = torch.log_softmax(teacher_lp.flip(-1), dim=-1)
    kl, agree = topk_kl(topk_of(teacher_lp, _TOP_K), student_lp)
    assert float(kl.mean()) > 0.1
    assert not bool(agree.all())


# ---- bootstrap CI -----------------------------------------------------------------------------


def _sample(seed: int, n: int = 60) -> np.ndarray:
    return np.random.default_rng(seed).normal(1.0, 2.0, n)


@_FAST
@given(seed=_SEEDS)
def test_bootstrap_ci_is_ordered_and_centred_on_the_sample_mean(seed: int) -> None:
    sample = _sample(seed)
    ci = bootstrap_mean_ci(sample, seed=seed)
    assert ci.low <= ci.high
    assert ci.mean == pytest.approx(float(sample.mean()))


@_FAST
@given(seed=_SEEDS)
def test_bootstrap_ci_is_deterministic_for_one_seed(seed: int) -> None:
    sample = _sample(seed)
    assert bootstrap_mean_ci(sample, seed=7) == bootstrap_mean_ci(sample, seed=7)


def test_bootstrap_ci_brackets_the_true_mean_of_a_large_sample() -> None:
    ci = bootstrap_mean_ci(_sample(4, n=2000), seed=1)
    assert ci.low < 1.0 < ci.high
    assert ci.high - ci.low < 0.5


# ---- run_eval ---------------------------------------------------------------------------------

_QUANTS = st.lists(st.sampled_from(["q-small", "q-big"]), min_size=1, max_size=2, unique=True)


def _run(quants: tuple[str, ...]) -> Results:
    with tempfile.TemporaryDirectory() as tmp:
        return run_eval(make_config(quants), RunContext(FakeModels(), FakeCorpus(), Path(tmp), ENV))


@_PIPELINE
@given(quants=_QUANTS)
@pytest.mark.integration
def test_run_eval_keeps_the_quant_order_it_was_given(quants: list[str]) -> None:
    results = _run(tuple(quants))
    assert [r.quant.name for r in results.quants] == quants


@_PIPELINE
@given(quants=_QUANTS)
@pytest.mark.integration
def test_every_noisy_quant_scores_above_the_noise_floor(quants: list[str]) -> None:
    results = _run(tuple(quants))
    assert all(next(iter(r.scores.values())).times_floor > 1 for r in results.quants)


def test_run_config_with_a_duplicate_quant_name_is_refused() -> None:
    with pytest.raises(ValueError, match="unique"):
        _ = make_config(("q-small", "q-small"))


@pytest.mark.integration
def test_run_eval_results_survive_a_json_round_trip() -> None:
    results = _run(("q-small",))
    assert Results.model_validate_json(results.model_dump_json()) == results


# ---- config / results schema ------------------------------------------------------------------


@_FAST
@given(revision=st.text(alphabet="0123456789abcdef", min_size=40, max_size=40))
def test_any_40_hex_revision_is_accepted(revision: str) -> None:
    assert ModelRef(repo_id="org/model", revision=revision).revision == revision


@_FAST
@given(revision=st.text(max_size=60).filter(lambda s: len(s) != 40))
def test_a_revision_that_is_not_40_chars_is_refused(revision: str) -> None:
    with pytest.raises(ValidationError):
        _ = ModelRef(repo_id="org/model", revision=revision)


def test_protocol_with_fewer_tokens_than_one_window_is_refused() -> None:
    protocol = make_config(("q-small",)).protocol
    with pytest.raises(ValueError, match="no full window"):
        _ = EvalProtocol.model_validate({**dict(protocol), "ctx": 64, "stride": 64, "tokens": 8})


def test_run_config_round_trips_through_json() -> None:
    config = make_config(("q-small", "q-big"))
    assert RunConfig.model_validate_json(config.model_dump_json()) == config


# ---- teacher cache ----------------------------------------------------------------------------

_PROMPTS = st.lists(
    st.lists(st.integers(0, 50_000), min_size=1, max_size=20), min_size=1, max_size=5
)


@_FAST
@given(prompts=_PROMPTS, bump=st.integers(1, 100))
def test_token_digest_changes_when_any_token_changes(prompts: list[list[int]], bump: int) -> None:
    changed = [list(p) for p in prompts]
    changed[0][0] += bump
    assert tokens_digest(prompts) == tokens_digest([list(p) for p in prompts])
    assert tokens_digest(prompts) != tokens_digest(changed)


@_FAST
@given(seed=_SEEDS)
def test_cached_top_k_is_sorted_and_holds_all_the_probability_mass(seed: int) -> None:
    cached = topk_of(_logprobs(seed), _TOP_K)
    assert bool((cached.logprobs[:, :-1] >= cached.logprobs[:, 1:]).all())
    mass = cached.logprobs.double().exp().sum(-1) + cached.tail.double()
    assert bool(((mass - 1.0).abs() < 1e-5).all())


def test_top_k_larger_than_the_vocabulary_is_refused() -> None:
    with pytest.raises(RuntimeError):
        _ = topk_of(_logprobs(5), _VOCAB + 1)


def test_cached_top_1_is_the_argmax() -> None:
    lp = _logprobs(6)
    assert torch.equal(topk_of(lp, _TOP_K).ids[:, 0], lp.argmax(-1))
