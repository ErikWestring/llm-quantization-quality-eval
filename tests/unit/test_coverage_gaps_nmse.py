"""Refusing and accepting cases for the dense-state and per-layer NMSE guards."""

from pathlib import Path
from typing import cast, override

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from llm_quantization_quality_eval.adapters.quantize.prefix_layer_nmse import (
    layer_prompt_nmse,
    reference_layer_hiddens,
)
from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import dense_layer_state

_PROMPTS = [(1, 2, 3, 4), (5, 6, 7, 8, 9)]


def _model() -> LlamaForCausalLM:
    _ = torch.manual_seed(5)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return LlamaForCausalLM(config).eval()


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


def _references(tmp_path: Path) -> list[list[torch.Tensor]]:
    return reference_layer_hiddens(_model, _PROMPTS, tmp_path / "refs.safetensors")


def test_layer_hiddens_refuses_a_forward_that_skips_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = _model()
    monkeypatch.setattr(broken, "forward", lambda **_kw: None)
    with pytest.raises(RuntimeError, match="only 0 of 3 decoder layers ran"):
        _ = layer_prompt_nmse(broken, _PROMPTS, _references(tmp_path))


def test_reference_cache_with_a_missing_tensor_is_refused(tmp_path: Path) -> None:
    _ = _references(tmp_path)
    cache = tmp_path / "refs.safetensors"
    with safe_open(str(cache), framework="pt") as handle:
        header = handle.metadata()
    stored = load_file(str(cache))
    _ = stored.pop("0.0")
    save_file(stored, str(cache), metadata=header)
    with pytest.raises(ValueError, match="holds 5 tensors, header says 2 x 3"):
        _ = reference_layer_hiddens(_model, _PROMPTS, cache)


def test_layer_nmse_refuses_a_reference_with_fewer_layers(tmp_path: Path) -> None:
    refs = _references(tmp_path)
    with pytest.raises(ValueError, match="prompt 1: 3 layers vs 2 reference layers"):
        _ = layer_prompt_nmse(_model(), _PROMPTS, [refs[0], refs[1][:2]])


def test_layer_nmse_refuses_a_reference_of_another_shape(tmp_path: Path) -> None:
    refs = _references(tmp_path)
    refs[0][0] = refs[0][0][:1]
    with pytest.raises(ValueError, match="prompt 0 layer 0"):
        _ = layer_prompt_nmse(_model(), _PROMPTS, refs)
