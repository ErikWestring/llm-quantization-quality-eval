"""Refusing and accepting cases for the dense-state guard the layer swap reads builds through."""

from typing import cast, override

import pytest
import torch

from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import dense_layer_state


class _Packed(torch.nn.Module):
    """Stores its weight in an int8 buffer plus a hidden dense matrix, like a packed build."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.qweight: torch.Tensor = torch.nn.Buffer(torch.zeros(weight.shape, dtype=torch.int8))
        self._dense: torch.Tensor = weight

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self._dense.T


def test_dense_state_refuses_a_build_without_the_submodule() -> None:
    target = torch.nn.Sequential(torch.nn.Linear(4, 4))
    with pytest.raises(ValueError, match="the build has no submodule '0'"):
        _ = dense_layer_state(torch.nn.Sequential(), target)


def test_dense_state_copies_a_dense_build() -> None:
    target = torch.nn.Sequential(torch.nn.Linear(4, 4))
    donor = torch.nn.Sequential(torch.nn.Linear(4, 4))
    state = dense_layer_state(donor, target)
    assert state.keys() == {"0.weight", "0.bias"}
    assert torch.equal(state["0.weight"], cast(torch.nn.Linear, donor[0]).weight)


def test_dense_state_refuses_a_packed_build_missing_the_bias() -> None:
    target = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=True))
    donor = torch.nn.Sequential(_Packed(torch.eye(4)))
    with pytest.raises(ValueError, match="has no bias"):
        _ = dense_layer_state(donor, target)


def test_dense_state_reads_a_packed_weight_back_from_its_forward() -> None:
    weight = torch.randn(4, 4)
    target = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    state = dense_layer_state(torch.nn.Sequential(_Packed(weight)), target)
    assert torch.allclose(state["0.weight"], weight, atol=1e-6)
