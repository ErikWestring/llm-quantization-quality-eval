"""report.md rendering from hand-made Results: exact cells, label boundary, formatting, sections."""

import re

import pytest
from fakes import ENV

from llm_quantization_quality_eval.adapters.report import (
    bits_per_weight,
    noise_label,
    render_markdown,
)
from llm_quantization_quality_eval.core.results import CorpusScore, ExactCheck, Interval
from llm_quantization_quality_eval.core.schema import CorpusName

from ._factory import GIB, ArmSpec, corpus_ref, make_results, score

_PLOTS = {CorpusName.WIKITEXT2: "kl_wikitext2.png", CorpusName.C4: "kl_c4.png"}
_FLOOR = Interval(estimate=0.00105, low=0.0005, high=0.00105)


def _rows(text: str, quant: str) -> list[list[str]]:
    """Every table row of `text` that starts with `quant`, split into stripped cells."""
    return [
        [c.strip() for c in line.strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith(f"| {quant} |")
    ]


def _with_mean_kl(low: float, estimate: float, high: float) -> CorpusScore:
    return score().model_copy(update={"mean_kl": Interval(estimate=estimate, low=low, high=high)})


def _render(
    arms: list[ArmSpec], *, floor: Interval | None = None, caveats: tuple[str, ...] = ()
) -> str:
    return render_markdown(make_results(arms, floor=floor, caveats=caveats), _PLOTS)


def test_headline_row_renders_floor_multiple_with_one_decimal_and_above_noise() -> None:
    mean_kl = 0.0086
    s = score(mean_kl=mean_kl, half_width=0.0005, times_floor=mean_kl / 0.00105)
    text = _render([ArmSpec("q-a", s)], floor=_FLOOR)
    cells = _rows(text, "q-a")[0]
    assert cells[4] == "8.2x"
    assert cells[5] == "above noise"


def test_lower_bound_exactly_at_the_floor_upper_bound_is_within_noise() -> None:
    s = _with_mean_kl(low=0.00105, estimate=0.002, high=0.003)
    assert noise_label(s, _FLOOR) == "within noise"


def test_lower_bound_just_above_the_floor_upper_bound_is_above_noise() -> None:
    s = _with_mean_kl(low=0.0010500001, estimate=0.002, high=0.003)
    assert noise_label(s, _FLOOR) == "above noise"


def test_lower_bound_below_the_floor_is_within_noise() -> None:
    s = _with_mean_kl(low=0.0001, estimate=0.002, high=0.003)
    assert noise_label(s, _FLOOR) == "within noise"


def test_boundary_label_reaches_the_rendered_table() -> None:
    at_floor = _with_mean_kl(0.00105, 0.002, 0.003)
    above = _with_mean_kl(0.0011, 0.002, 0.003)
    text = _render([ArmSpec("q-at", at_floor), ArmSpec("q-up", above)], floor=_FLOOR)
    assert _rows(text, "q-at")[0][5] == "within noise"
    assert _rows(text, "q-up")[0][5] == "above noise"


def test_negative_delta_ppl_keeps_its_minus_sign_with_three_decimals() -> None:
    s = score(delta_ppl=-49.8)
    detail = _rows(_render([ArmSpec("q-a", s)]), "q-a")[1]
    assert detail[5] == "-49.800 [-74.710, -24.890]"


def test_positive_delta_ppl_has_no_plus_sign() -> None:
    detail = _rows(_render([ArmSpec("q-a", score(delta_ppl=2.0))]), "q-a")[1]
    assert detail[5] == "2.000 [0.990, 3.010]"


def test_mean_kl_interval_prints_both_bounds_at_four_decimals() -> None:
    s = _with_mean_kl(0.1818, 0.1917, 0.2016)
    assert _rows(_render([ArmSpec("q-a", s)]), "q-a")[0][3] == "0.1917 [0.1818, 0.2016]"


def test_top1_interval_prints_three_decimals() -> None:
    assert _rows(_render([ArmSpec("q-a", score())]), "q-a")[0][6] == "0.900 [0.890, 0.910]"


@pytest.mark.parametrize("estimate", [0.0, 1e-9, 0.12345678, 3.0, 123.456789])
def test_every_interval_cell_uses_one_precision_for_estimate_and_bounds(estimate: float) -> None:
    s = score(mean_kl=estimate, half_width=estimate / 10, delta_ppl=estimate)
    text = _render([ArmSpec("q-a", s)])
    for cell in re.findall(r"-?\d+\.(\d+) \[-?\d+\.(\d+), -?\d+\.(\d+)\]", text):
        assert len({len(d) for d in cell}) == 1


def test_floor_interval_in_the_header_uses_six_decimals() -> None:
    assert "- wikitext2: 0.001050 [0.000500, 0.001050]" in _render(
        [ArmSpec("q", score())], floor=_FLOOR
    )


@pytest.mark.parametrize(
    ("multiple", "expected"),
    [(0.0, "0.0x"), (0.95, "0.9x"), (1.0, "1.0x"), (12.34, "12.3x"), (10_000.0, "10000.0x")],
)
def test_floor_multiple_formats(multiple: float, expected: str) -> None:
    text = _render([ArmSpec("q", score(times_floor=multiple))])
    assert _rows(text, "q")[0][4] == expected


def test_floor_multiple_above_the_cap_is_shown_as_a_bound() -> None:
    text = _render([ArmSpec("q", score(times_floor=10_000.5))])
    assert _rows(text, "q")[0][4] == ">10,000x"


def test_headline_table_column_order_and_separator_width() -> None:
    lines = _render([ArmSpec("q", score())]).splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith("| quant | GiB"))
    assert lines[head] == (
        "| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |"
    )
    assert lines[head + 1] == "| --- | --- | --- | --- | --- | --- | --- |"


def test_detail_table_column_order() -> None:
    assert (
        "| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI]"
        " | calibrated on eval data |"
    ) in _render([ArmSpec("q", score())]).splitlines()


def test_every_table_row_has_seven_cells() -> None:
    text = _render([ArmSpec("q-a", score()), ArmSpec("q-b", score())])
    rows = [r for name in ("q-a", "q-b") for r in _rows(text, name)]
    assert len(rows) == 4
    assert {len(r) for r in rows} == {7}


def test_rows_follow_the_quant_order_of_the_config() -> None:
    text = _render([ArmSpec("zz", score()), ArmSpec("aa", score())])
    assert text.index("| zz |") < text.index("| aa |")


def test_size_and_bits_per_weight_columns() -> None:
    cells = _rows(_render([ArmSpec("q", score(), size_bytes=GIB // 2)]), "q")[0]
    assert cells[1] == "0.50"
    assert cells[2] == "4.29"


@pytest.mark.parametrize(
    ("size_bytes", "params", "expected"),
    [(500_000_000, 1_000_000_000, 4.0), (2_000_000_000, 1_000_000_000, 16.0), (0, 5, 0.0)],
)
def test_bits_per_weight_is_eight_bits_per_byte_over_params(
    size_bytes: int, params: int, expected: float
) -> None:
    assert bits_per_weight(size_bytes, params) == expected


def test_calibration_overlap_lists_corpora_or_a_dash() -> None:
    overlap = ArmSpec("q-c", score(), calibration_overlap=(CorpusName.C4, CorpusName.PYTHON))
    text = _render([overlap, ArmSpec("q-n", score())])
    assert _rows(text, "q-c")[1][6] == "c4, python"
    assert _rows(text, "q-n")[1][6] == "-"


def test_caveats_section_lists_each_caveat_as_a_bullet() -> None:
    text = _render([ArmSpec("q", score())], caveats=("first caveat", "second caveat"))
    assert "## Caveats\n\n- first caveat\n- second caveat\n" in text


def test_no_caveats_section_when_there_are_none() -> None:
    assert "## Caveats" not in _render([ArmSpec("q", score())])


def test_caveats_come_after_the_tables_and_before_the_environment() -> None:
    text = _render([ArmSpec("q", score())], caveats=("c",))
    assert text.index("## wikitext2") < text.index("## Caveats") < text.index("## Environment")


def test_exact_section_absent_without_exact_checks() -> None:
    assert "## Exact KL check" not in _render([ArmSpec("q", score())])


def test_exact_section_prints_six_decimals_and_the_gap_in_scientific_notation() -> None:
    exact = ExactCheck(windows=4, full_kl=0.012345, topk_kl=0.0123)
    text = _render([ArmSpec("q", score(exact=exact))])
    assert "| q | wikitext2 | 4 | 0.012300 | 0.012345 | 4.50e-05 |" in text


def test_disclaimer_and_title_open_the_report() -> None:
    lines = _render([ArmSpec("q", score())]).splitlines()
    assert lines[0] == "# fake"
    assert lines[2].startswith("Quants are tuned for different goals")


def test_reference_line_pins_repo_and_full_revision() -> None:
    assert f"Reference: `org/ref@{'d' * 40}`" in _render([ArmSpec("q", score())])


def test_protocol_and_interval_lines_state_the_method() -> None:
    text = _render([ArmSpec("q", score())])
    assert "Protocol: context length 9, stride 9, 360 tokens, precision fp32" in text
    assert "Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 5" in text


def test_environment_line_prints_gpu_none_and_git_na_when_unknown() -> None:
    assert "python 3, torch 2, transformers 5, gpu none, git n/a" in _render(
        [ArmSpec("q", score())]
    )


def test_environment_line_prints_gpu_and_git_sha_when_known() -> None:
    env = ENV.model_copy(update={"gpu": "RTX 4090", "git_sha": "abc1234"})
    assert "gpu RTX 4090, git abc1234" in render_markdown(
        make_results([ArmSpec("q", score())], env=env), _PLOTS
    )


def test_each_corpus_gets_its_own_section_in_config_order_with_its_plot() -> None:
    corpora = (corpus_ref(CorpusName.C4), corpus_ref(CorpusName.WIKITEXT2))
    text = render_markdown(make_results([ArmSpec("q", score())], corpora=corpora), _PLOTS)
    assert text.index("## c4") < text.index("## wikitext2")
    assert "![mean KL](kl_c4.png)" in text
    assert "![mean KL](kl_wikitext2.png)" in text


def test_render_is_deterministic() -> None:
    results = make_results([ArmSpec("q", score())], caveats=("c",))
    assert render_markdown(results, _PLOTS) == render_markdown(results, _PLOTS)


def test_report_ends_with_the_environment_line_and_one_newline() -> None:
    assert _render([ArmSpec("q", score())]).endswith("git n/a\n")


def test_golden_report_for_a_two_quant_run() -> None:
    arms = [
        ArmSpec("q-a", score(0.0086, 0.0005, 8.2, -49.8), 2 * GIB),
        ArmSpec("q-b", score(0.00105, 0.0001, 1.0, 0.25), GIB // 2),
    ]
    text = _render(arms, floor=_FLOOR, caveats=("tiny probe",))
    assert text == _GOLDEN


_GOLDEN = (
    "# fake\n"
    "\n"
    "Quants are tuned for different goals (size, speed, calibration data); a lower KL does not make one better for your use. Values within the noise floor are not distinguishable.\n"
    "\n"
    "Reference: `org/ref@dddddddddddddddddddddddddddddddddddddddd`\n"
    "\n"
    "Protocol: context length 9, stride 9, 360 tokens, precision fp32\n"
    "Intervals: 95% BCa bootstrap, 10,000 resamples over windows, seed 5\n"
    "\n"
    "Noise floor (mean KL, reference vs itself), per corpus:\n"
    "\n"
    "- wikitext2: 0.001050 [0.000500, 0.001050]\n"
    "\n"
    "## wikitext2\n"
    "\n"
    "| quant | GiB | bits/weight | mean KL [95% CI] | x floor | vs floor | same top-1 [95% CI] |\n"
    "| --- | --- | --- | --- | --- | --- | --- |\n"
    "| q-a | 2.00 | 17.18 | 0.0086 [0.0081, 0.0091] | 8.2x | above noise | 0.900 [0.890, 0.910] |\n"
    "| q-b | 0.50 | 4.29 | 0.0010 [0.0009, 0.0011] | 1.0x | within noise | 0.900 [0.890, 0.910] |\n"
    "\n"
    "Tail of the KL distribution and perplexity:\n"
    "\n"
    "| quant | median KL | p99 KL | p99.9 KL | max KL | delta token PPL [95% CI] | calibrated on eval data |\n"
    "| --- | --- | --- | --- | --- | --- | --- |\n"
    "| q-a | 0.0043 | 0.0258 | 0.0430 | 0.0774 | -49.800 [-74.710, -24.890] | - |\n"
    "| q-b | 0.0005 | 0.0032 | 0.0052 | 0.0095 | 0.250 [0.115, 0.385] | - |\n"
    "\n"
    "![mean KL](kl_wikitext2.png)\n"
    "\n"
    "## Caveats\n"
    "\n"
    "- tiny probe\n"
    "\n"
    "## Environment\n"
    "\n"
    "python 3, torch 2, transformers 5, gpu none, git n/a\n"
)
