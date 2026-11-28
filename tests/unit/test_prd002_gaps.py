"""Acceptance criteria on the interval, the floor multiple and the stored scores."""

from pathlib import Path

import numpy as np
import pytest
from fakes import ENV, NOISE, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.run_eval import FLOOR_RESOLUTION_NATS, run_eval
from llm_quantization_quality_eval.core.results import QuantResult, Results
from llm_quantization_quality_eval.core.schema import CorpusName
from llm_quantization_quality_eval.core.scoring.bootstrap_ci import bootstrap_mean_ci
from llm_quantization_quality_eval.core.stats import paired_diff_ci

_CORPUS = CorpusName.WIKITEXT2


def _run(tmp_path: Path, quants: tuple[str, ...]) -> Results:
    return run_eval(make_config(quants), RunContext(FakeModels(), FakeCorpus(), tmp_path, ENV))


def test_interval_with_spread_brackets_its_mean_strictly() -> None:
    values = np.random.default_rng(4).normal(0.3, 0.1, 60)
    ci = bootstrap_mean_ci(values, seed=1)
    assert ci.low < ci.mean < ci.high


def test_interval_width_is_stable_across_resampling_seeds() -> None:
    # the default 10,000 resamples; the seeds differ only in this test, a run uses one fixed seed
    values = np.random.default_rng(5).gamma(2.0, 0.05, 120)
    for seed_a, seed_b in ((1, 2), (3, 4), (5, 6)):
        ci_a, ci_b = (bootstrap_mean_ci(values, seed=s) for s in (seed_a, seed_b))
        width_a, width_b = ci_a.high - ci_a.low, ci_b.high - ci_b.low
        assert abs(width_a - width_b) / ((width_a + width_b) / 2) <= 0.05


@pytest.mark.integration
def test_a_zero_floor_is_divided_at_the_resolution_and_stored_as_measured(
    tmp_path: Path,
) -> None:
    results = _run(tmp_path, ("q-small",))
    floor = results.floors[_CORPUS]
    # the fake reference scores the same at both batch sizes: the floor is float rounding only
    assert 0.0 <= floor.estimate < FLOOR_RESOLUTION_NATS
    score = results.quants[0].scores[_CORPUS]
    assert np.isfinite(score.times_floor)
    assert score.times_floor == pytest.approx(score.mean_kl.estimate / FLOOR_RESOLUTION_NATS)


@pytest.mark.integration
def test_three_quants_hold_independent_scores_against_the_reference(tmp_path: Path) -> None:
    names = ("q-small", "q-big", "q-clone-free")
    NOISE["q-clone-free"] = 0.2
    try:
        together = _run(tmp_path / "all", names)
        alone = _run(tmp_path / "one", ("q-big",))
    finally:
        del NOISE["q-clone-free"]
    assert [r.quant.name for r in together.quants] == list(names)
    assert set(QuantResult.model_fields) == {
        "quant",
        "size_bytes",
        "scores",
        "calibration_overlap",
    }
    assert all(set(r.scores) == {_CORPUS} for r in together.quants)
    # a quant's score does not depend on which other quants were scored with it
    assert together.quants[1].scores == alone.quants[0].scores


def test_null_and_inconclusive_pairs_keep_their_difference_and_interval() -> None:
    base = np.random.default_rng(6).normal(1.0, 0.2, 60)
    noise = np.random.default_rng(7).normal(0.0, 0.1, 60)
    cases = {"zero": base + 0.0, "negative": base - 0.5, "spanning": base + noise}
    for label, case_arm in cases.items():
        arm = case_arm.copy()
        if label == "zero":  # an identical arm is refused as a wiring bug, so nudge one value
            arm[0] += 1e-12
        ci = paired_diff_ci(arm, base, seed=0)
        assert ci.low <= ci.mean <= ci.high, label
    spanning = paired_diff_ci(cases["spanning"], base, seed=0)
    assert spanning.low < 0 < spanning.high
    assert paired_diff_ci(cases["negative"], base, seed=0).high < 0


@pytest.mark.integration
def test_a_barely_noisy_quant_is_stored_with_its_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(NOISE, "q-small", 1e-4)
    results = _run(tmp_path, ("q-small",))
    stored = Results.model_validate_json(results.model_dump_json())
    score = stored.quants[0].scores[_CORPUS]
    assert score.mean_kl.low <= score.mean_kl.estimate <= score.mean_kl.high
    assert score.delta_ppl.low <= score.delta_ppl.estimate <= score.delta_ppl.high
    assert score.times_floor >= 0


@pytest.mark.integration
def test_calibration_set_equal_to_a_scored_corpus_is_listed_as_overlap(tmp_path: Path) -> None:
    config = make_config(("q-small", "q-big"))
    marked = config.quants[0].model_copy(update={"calibration_set": _CORPUS.value})
    config = config.model_copy(update={"quants": (marked, config.quants[1])})
    results = run_eval(config, RunContext(FakeModels(), FakeCorpus(), tmp_path, ENV))
    assert results.quants[0].calibration_overlap == (_CORPUS,)
    assert results.quants[1].calibration_overlap == ()


@pytest.mark.integration
def test_stored_score_holds_median_p99_p999_and_max_in_order(tmp_path: Path) -> None:
    results = _run(tmp_path, ("q-small",))
    stored = Results.model_validate_json(results.model_dump_json())
    score = stored.quants[0].scores[_CORPUS]
    assert 0 < score.median_kl <= score.p99_kl <= score.p999_kl <= score.max_kl
