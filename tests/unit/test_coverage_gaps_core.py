"""One refusing and one accepting case for each guard the coverage report showed as never run."""

import math
import runpy
from typing import cast, override

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from llm_quantization_quality_eval.adapters.quantize.chunked_head import (
    CHUNK_POSITIONS,
    chunked_full_kl,
    final_hidden,
)
from llm_quantization_quality_eval.adapters.teacher.teacher_cache import topk_rkl
from llm_quantization_quality_eval.app.gpu_memory import release_gpu_memory
from llm_quantization_quality_eval.core.schema import Dtype, EvalProtocol
from llm_quantization_quality_eval.core.scoring.divergence import topk_of
from llm_quantization_quality_eval.core.scoring.judge_models import (
    Bucket,
    Category,
    CellRef,
    MetricId,
    RunSpec,
)

_VOCAB = 16


def _protocol(exact_windows: int) -> EvalProtocol:
    return EvalProtocol(
        ctx=8, stride=8, tokens=160, top_k=4, dtype=Dtype.FP32, seed=1, exact_windows=exact_windows
    )


def test_protocol_refuses_negative_exact_windows() -> None:
    with pytest.raises(ValueError, match="exact_windows must be >= 0"):
        _ = _protocol(-1)


def test_protocol_accepts_zero_exact_windows() -> None:
    assert _protocol(0).exact_windows == 0


@given(exact_windows=st.integers(min_value=-50, max_value=50))
def test_protocol_accepts_exactly_the_non_negative_exact_windows(exact_windows: int) -> None:
    if exact_windows < 0:
        with pytest.raises(ValueError, match="exact_windows"):
            _ = _protocol(exact_windows)
    else:
        assert _protocol(exact_windows).exact_windows == exact_windows


_CELL = CellRef(Category("c"), Bucket("b"), MetricId("m"))


def _run_spec(values: tuple[float, ...], cells: int = 1) -> RunSpec:
    return RunSpec("p", "s", "w", 1, "k", (_CELL,) * cells, values)


def test_run_spec_refuses_a_cell_value_count_mismatch() -> None:
    with pytest.raises(ValueError, match="2 cells for 1 values"):
        _ = _run_spec((0.1,), cells=2)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_run_spec_refuses_non_finite_values(bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite values for 1 cells"):
        _ = _run_spec((bad,))


def test_run_spec_accepts_finite_values() -> None:
    assert _run_spec((0.25,)).values == (0.25,)


def test_topk_rkl_refuses_a_position_count_mismatch() -> None:
    teacher = topk_of(torch.randn(3, _VOCAB).log_softmax(-1), 4)
    with pytest.raises(ValueError, match="teacher cache has"):
        _ = topk_rkl(teacher, torch.randn(2, _VOCAB).log_softmax(-1))


def test_topk_rkl_is_zero_for_an_identical_student() -> None:
    logprobs = torch.randn(3, _VOCAB).log_softmax(-1)
    rkl = topk_rkl(topk_of(logprobs, _VOCAB), logprobs)
    assert rkl.abs().max().item() < 1e-5


class _Head(torch.nn.Module):
    """A model with an output head only, enough for the head-side KL."""

    def __init__(self) -> None:
        super().__init__()
        self.head: torch.nn.Linear = torch.nn.Linear(4, _VOCAB, bias=False)

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.head


class _Decoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.table: torch.nn.Embedding = torch.nn.Embedding(8, 4)

    @override
    def forward(self, input_ids: torch.Tensor, return_dict: bool) -> tuple[torch.Tensor]:
        assert not return_dict
        return (cast(torch.Tensor, self.table(input_ids)),)


class _WithDecoder(_Head):
    def __init__(self) -> None:
        super().__init__()
        self.model: _Decoder = _Decoder()


def test_final_hidden_refuses_a_model_without_a_decoder() -> None:
    with pytest.raises(TypeError, match=r"has no `\.model` decoder"):
        _ = final_hidden(_Head(), torch.tensor([1, 2, 3]))


def test_final_hidden_drops_the_last_position() -> None:
    assert final_hidden(_WithDecoder(), torch.tensor([1, 2, 3])).shape == (2, 4)


def test_chunked_full_kl_refuses_mismatched_hidden_states() -> None:
    with pytest.raises(ValueError, match="hidden states differ in shape"):
        _ = chunked_full_kl(_Head(), torch.zeros(3, 4), torch.zeros(2, 4))


def test_chunked_full_kl_is_zero_for_equal_hidden_states_across_chunks() -> None:
    hidden = torch.randn(CHUNK_POSITIONS + 5, 4)
    kl = chunked_full_kl(_Head(), hidden, hidden.clone())
    assert kl.shape == (CHUNK_POSITIONS + 5,)
    assert kl.abs().max().item() < 1e-6


def test_release_gpu_memory_runs_without_a_gpu() -> None:
    release_gpu_memory()


def test_release_gpu_memory_empties_the_cache_when_cuda_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    release_gpu_memory()
    assert calls == ["empty"]


def test_release_gpu_memory_leaves_the_cache_alone_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    release_gpu_memory()
    assert calls == []


def test_module_entry_point_runs_the_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["qeval", "--help"])
    with pytest.raises(SystemExit) as stop:
        _ = runpy.run_module("llm_quantization_quality_eval", run_name="__main__")
    assert stop.value.code == 0
