"""Hand-made Results for rendering tests: every number is chosen by the test, nothing is measured."""

from dataclasses import dataclass

from fakes import ENV, SHA, make_config

from llm_quantization_quality_eval.core.results import (
    CorpusScore,
    ExactCheck,
    Interval,
    QuantResult,
    Results,
)
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    EnvInfo,
    QuantSpec,
    RunConfig,
)

__all__ = ["GIB", "ArmSpec", "config_text", "corpus_ref", "make_results", "score"]

GIB = 2**30
REFERENCE_PARAMS = 1_000_000_000


def interval(estimate: float, half_width: float = 0.0) -> Interval:
    return Interval(estimate=estimate, low=estimate - half_width, high=estimate + half_width)


def score(
    mean_kl: float = 0.1,
    half_width: float = 0.01,
    times_floor: float = 5.0,
    delta_ppl: float = 0.5,
    exact: ExactCheck | None = None,
) -> CorpusScore:
    return CorpusScore(
        mean_kl=interval(mean_kl, half_width),
        median_kl=mean_kl / 2,
        p99_kl=mean_kl * 3,
        p999_kl=mean_kl * 5,
        max_kl=mean_kl * 9,
        same_top_p=interval(0.9, 0.01),
        delta_ppl=interval(delta_ppl, abs(delta_ppl) / 2 + 0.01),
        times_floor=times_floor,
        exact=exact,
    )


@dataclass(frozen=True)
class ArmSpec:
    name: str
    score: CorpusScore
    size_bytes: int = GIB
    calibration_overlap: tuple[CorpusName, ...] = ()


def make_results(
    arms: list[ArmSpec],
    *,
    floor: Interval | None = None,
    caveats: tuple[str, ...] = (),
    corpora: tuple[CorpusRef, ...] | None = None,
    env: EnvInfo = ENV,
    reference_params: int = REFERENCE_PARAMS,
) -> Results:
    config: RunConfig = make_config(tuple(a.name for a in arms))
    if corpora is not None:
        config = config.model_copy(update={"corpora": corpora})
    floor = floor or Interval(estimate=0.001, low=0.0005, high=0.002)
    names = [c.name for c in config.corpora]
    quants = tuple(
        QuantResult(
            quant=QuantSpec(name=a.name, model=config.quants[i].model),
            size_bytes=a.size_bytes,
            scores=dict.fromkeys(names, a.score),
            calibration_overlap=a.calibration_overlap,
        )
        for i, a in enumerate(arms)
    )
    return Results(
        schema_version=4,
        reference_params=reference_params,
        config=config,
        env=env,
        floors=dict.fromkeys(names, floor),
        quants=quants,
        caveats=caveats,
    )


def corpus_ref(name: CorpusName) -> CorpusRef:
    return CorpusRef(
        repo_id=f"org/{name.value}", revision=SHA, name=name, config=None, split="test"
    )


_TOML = """\
name = "{name}"
{extra_top}
[reference]
repo_id = "org/ref"
revision = "{ref_rev}"

[protocol]
ctx = {ctx}
stride = {stride}
tokens = {tokens}
top_k = 8
dtype = "{dtype}"
seed = 1
{protocol_extra}
{quants}
[[corpora]]
name = "wikitext2"
repo_id = "org/c"
revision = "{ref_rev}"
config = "c"
split = "test"
"""
_QUANT = """
[[quants]]
name = "{name}"
[quants.model]
repo_id = "org/{name}"
revision = "{rev}"
"""


def config_text(
    *,
    name: str = "t",
    quants: tuple[tuple[str, str], ...] = (("q-a", SHA), ("q-b", SHA)),
    extra_top: str = "",
    protocol_extra: str = "",
    ref_rev: str = SHA,
    ctx: int = 8,
    stride: int = 8,
    tokens: int = 400,
    dtype: str = "fp32",
) -> str:
    """A valid run TOML; arguments break exactly one thing at a time. `quants` is (name, revision)."""
    rendered = "".join(_QUANT.format(name=n, rev=r) for n, r in quants)
    return _TOML.format(
        name=name,
        extra_top=extra_top,
        ref_rev=ref_rev,
        ctx=ctx,
        stride=stride,
        tokens=tokens,
        dtype=dtype,
        protocol_extra=protocol_extra,
        quants=rendered,
    )
