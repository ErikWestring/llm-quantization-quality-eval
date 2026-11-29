"""Schema and results validation: bad shapes, missing or extra keys, version, ordering."""

from typing import cast

import pytest
from fakes import ENV, SHA, make_config, model_ref
from pydantic import ValidationError

from llm_quantization_quality_eval.core.results import (
    RESULTS_SCHEMA_VERSION,
    CorpusScore,
    ExactCheck,
    Interval,
    QuantResult,
    Results,
    results_json_schema,
)
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    Dtype,
    EvalProtocol,
    ModelRef,
    QuantSpec,
    RunConfig,
)

_PROTOCOL: dict[str, object] = {
    "ctx": 8,
    "stride": 8,
    "tokens": 8 * 30,
    "top_k": 4,
    "dtype": "fp32",
    "seed": 0,
}


def _interval() -> Interval:
    return Interval(estimate=0.1, low=0.05, high=0.2)


def _score() -> CorpusScore:
    return CorpusScore(
        mean_kl=_interval(),
        median_kl=0.1,
        p99_kl=0.5,
        p999_kl=0.9,
        max_kl=1.0,
        same_top_p=Interval(estimate=0.9, low=0.8, high=0.95),
        delta_ppl=_interval(),
        times_floor=2.0,
    )


def _results(**over: object) -> Results:
    config = make_config(("a", "b"))
    fields: dict[str, object] = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "reference_params": 10,
        "config": config,
        "env": ENV,
        "floors": {CorpusName.WIKITEXT2: _interval()},
        "quants": tuple(
            QuantResult(
                quant=q,
                size_bytes=5,
                scores={CorpusName.WIKITEXT2: _score()},
                calibration_overlap=(),
            )
            for q in config.quants
        ),
        "caveats": (),
    }
    fields.update(over)
    return Results.model_validate(fields)


@pytest.mark.parametrize(
    ("name", "value"),
    [("ctx", 0), ("stride", 0), ("tokens", 0), ("top_k", 0), ("top_k", -3), ("ctx", -1)],
)
def test_protocol_refuses_non_positive_sizes(name: str, value: int) -> None:
    fields = {**_PROTOCOL, name: value}
    with pytest.raises(ValidationError, match=f"{name} must be >= 1, got {value}"):
        _ = EvalProtocol.model_validate(fields)


def test_protocol_refuses_negative_exact_windows() -> None:
    with pytest.raises(ValidationError, match="exact_windows must be >= 0"):
        _ = EvalProtocol.model_validate({**_PROTOCOL, "exact_windows": -1})


def test_protocol_refuses_stride_above_ctx() -> None:
    with pytest.raises(ValidationError, match="windows would skip tokens"):
        _ = EvalProtocol.model_validate({**_PROTOCOL, "stride": 9})


def test_protocol_refuses_overlapping_windows() -> None:
    with pytest.raises(ValidationError, match="overlapping windows are not independent"):
        _ = EvalProtocol.model_validate({**_PROTOCOL, "stride": 4})


def test_protocol_refuses_tokens_below_ctx() -> None:
    with pytest.raises(ValidationError, match="no full window"):
        _ = EvalProtocol.model_validate({**_PROTOCOL, "tokens": 7})


def test_protocol_accepts_tokens_equal_to_ctx() -> None:
    assert EvalProtocol.model_validate({**_PROTOCOL, "tokens": 8}).tokens == 8


def test_protocol_refuses_unknown_dtype() -> None:
    with pytest.raises(ValidationError, match="dtype"):
        _ = EvalProtocol.model_validate({**_PROTOCOL, "dtype": "int4"})


def test_protocol_refuses_a_missing_key() -> None:
    fields = {k: v for k, v in _PROTOCOL.items() if k != "seed"}
    with pytest.raises(ValidationError, match="seed"):
        _ = EvalProtocol.model_validate(fields)


def test_protocol_refuses_an_extra_key() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        _ = EvalProtocol.model_validate({**_PROTOCOL, "warmup": 3})


def test_protocol_is_frozen() -> None:
    protocol = EvalProtocol.model_validate(_PROTOCOL)
    with pytest.raises(ValidationError, match="frozen"):
        protocol.ctx = 4


def test_protocol_exact_windows_defaults_to_off() -> None:
    assert EvalProtocol.model_validate(_PROTOCOL).exact_windows == 0


@pytest.mark.parametrize(
    "revision",
    ["main", "v1.0", "", "a" * 39, "a" * 41, "A" * 40, "g" * 40, " " + "a" * 39, "a" * 40 + "\n"],
)
def test_model_ref_refuses_anything_but_a_lowercase_40_hex_sha(revision: str) -> None:
    with pytest.raises(ValidationError, match="40-hex commit SHA"):
        _ = ModelRef(repo_id="org/m", revision=revision)


def test_model_ref_accepts_a_full_sha() -> None:
    assert ModelRef(repo_id="org/m", revision=SHA).revision == SHA


def test_corpus_ref_refuses_unknown_corpus_name() -> None:
    with pytest.raises(ValidationError, match="name"):
        _ = CorpusRef.model_validate(
            {"repo_id": "o/c", "revision": SHA, "name": "imdb", "split": "test"}
        )


def test_corpus_ref_config_defaults_to_none() -> None:
    ref = CorpusRef(repo_id="o/c", revision=SHA, name=CorpusName.C4, split="validation")
    assert ref.config is None


def test_corpus_ref_requires_a_split() -> None:
    with pytest.raises(ValidationError, match="split"):
        _ = CorpusRef.model_validate({"repo_id": "o/c", "revision": SHA, "name": CorpusName.C4})


def test_quant_spec_calibration_defaults_to_unknown() -> None:
    assert QuantSpec(name="q", model=model_ref("q")).calibration_set == "unknown"


def test_run_config_refuses_no_quants() -> None:
    base = make_config(("a",))
    with pytest.raises(ValidationError, match="at least one quant"):
        _ = RunConfig(
            name="x",
            reference=base.reference,
            quants=(),
            corpora=base.corpora,
            protocol=base.protocol,
        )


def test_run_config_refuses_no_corpora() -> None:
    base = make_config(("a",))
    with pytest.raises(ValidationError, match="at least one corpus"):
        _ = RunConfig(
            name="x",
            reference=base.reference,
            quants=base.quants,
            corpora=(),
            protocol=base.protocol,
        )


def test_run_config_refuses_duplicate_quant_names() -> None:
    with pytest.raises(ValidationError, match="quant names must be unique"):
        _ = make_config(("a", "a"))


def test_run_config_refuses_too_few_windows_for_the_bootstrap() -> None:
    base = make_config(("a",))
    protocol = EvalProtocol.model_validate({**_PROTOCOL, "tokens": 8 * 29})
    with pytest.raises(ValidationError, match="29 windows per corpus"):
        _ = RunConfig(
            name="x",
            reference=base.reference,
            quants=base.quants,
            corpora=base.corpora,
            protocol=protocol,
        )


def test_run_config_accepts_exactly_thirty_windows() -> None:
    base = make_config(("a",))
    protocol = EvalProtocol.model_validate(_PROTOCOL)
    config = RunConfig(
        name="x",
        reference=base.reference,
        quants=base.quants,
        corpora=base.corpora,
        protocol=protocol,
    )
    assert config.protocol.tokens == 240


def test_run_config_refuses_an_extra_key() -> None:
    base = make_config(("a",))
    with pytest.raises(ValidationError, match="Extra inputs"):
        _ = RunConfig.model_validate(
            {**base.model_dump(), "notes": "hi"},
        )


def test_dtype_values_are_the_config_strings() -> None:
    assert [d.value for d in Dtype] == ["bf16", "fp16", "fp32"]


@pytest.mark.parametrize(
    ("estimate", "low", "high"), [(0.1, 0.2, 0.3), (0.5, 0.1, 0.3), (0.1, 0.3, 0.1)]
)
def test_interval_refuses_unordered_bounds(estimate: float, low: float, high: float) -> None:
    with pytest.raises(ValidationError, match="interval not ordered"):
        _ = Interval(estimate=estimate, low=low, high=high)


@pytest.mark.parametrize("value", [0.1, 0.0])
def test_interval_accepts_a_degenerate_point(value: float) -> None:
    assert Interval(estimate=value, low=value, high=value).low == value


def test_interval_refuses_a_nan_bound() -> None:
    with pytest.raises(ValidationError, match="interval not ordered"):
        _ = Interval(estimate=0.1, low=float("nan"), high=0.2)


def test_exact_check_requires_all_fields() -> None:
    with pytest.raises(ValidationError, match="topk_kl"):
        _ = ExactCheck.model_validate({"windows": 2, "full_kl": 0.1})


def test_corpus_score_exact_defaults_to_none() -> None:
    assert _score().exact is None


def test_results_accept_a_consistent_run() -> None:
    assert _results().schema_version == RESULTS_SCHEMA_VERSION


@pytest.mark.parametrize("version", [0, 3, 4, -1])
def test_results_refuse_a_wrong_schema_version(version: int) -> None:
    with pytest.raises(ValidationError, match=f"schema_version {version}, expected 5"):
        _ = _results(schema_version=version)


def test_results_refuse_a_missing_key() -> None:
    config = make_config(("a",))
    with pytest.raises(ValidationError, match="caveats"):
        _ = Results.model_validate(
            {
                "schema_version": 5,
                "reference_params": 1,
                "config": config,
                "env": ENV,
                "floors": {},
                "quants": (),
            }
        )


def test_results_refuse_an_extra_key() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        _ = _results(note="x")


def test_results_refuse_quants_in_another_order() -> None:
    quants = tuple(reversed(_results().quants))
    with pytest.raises(ValidationError, match="do not follow the config's quants"):
        _ = _results(quants=quants)


def test_results_refuse_a_missing_quant() -> None:
    with pytest.raises(ValidationError, match="do not follow the config's quants"):
        _ = _results(quants=_results().quants[:1])


def test_results_refuse_floors_for_the_wrong_corpus() -> None:
    with pytest.raises(ValidationError, match="floors cover"):
        _ = _results(floors={CorpusName.C4: _interval()})


def test_results_refuse_scores_missing_a_corpus() -> None:
    first, second = _results().quants
    bare = QuantResult(quant=second.quant, size_bytes=5, scores={}, calibration_overlap=())
    with pytest.raises(ValidationError, match="b: scores cover"):
        _ = _results(quants=(first, bare))


def test_results_round_trip_through_json() -> None:
    results = _results()
    assert Results.model_validate_json(results.model_dump_json()) == results


def test_results_round_trip_rejects_a_tampered_version() -> None:
    payload = _results().model_dump_json().replace('"schema_version":5', '"schema_version":3')
    with pytest.raises(ValidationError, match="schema_version 3, expected 5"):
        _ = Results.model_validate_json(payload)


def test_results_are_frozen() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        _results().reference_params = 3


def test_results_json_schema_lists_every_top_level_field() -> None:
    schema = results_json_schema()
    assert set(cast("dict[str, object]", schema["properties"])) == {
        "schema_version",
        "reference_params",
        "config",
        "env",
        "floors",
        "quants",
        "caveats",
    }


def test_results_json_schema_forbids_extra_properties() -> None:
    assert results_json_schema()["additionalProperties"] is False


def test_schema_version_constant_is_five() -> None:
    assert RESULTS_SCHEMA_VERSION == 5
