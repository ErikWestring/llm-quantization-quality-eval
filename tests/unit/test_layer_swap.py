"""layer_swap_kl on a tiny two-layer language model: pins the changed layer, restores the reference."""

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import cast, override

import pytest
import torch

from llm_quantization_quality_eval.adapters.quantize.chunked_head import (
    CHUNK_POSITIONS,
    chunked_full_kl,
    final_hidden,
)
from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import dense_layer_state
from llm_quantization_quality_eval.app.layer_swap import layer_swap_kl
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import ModelRef
from llm_quantization_quality_eval.core.scoring.divergence import full_kl

_VOCAB, _DIM = 11, 6


class _Body(torch.nn.Module):
    """The HF `.model` decoder: embeddings and layers, returning a tuple of hidden states."""

    def __init__(self) -> None:
        super().__init__()
        self.embed: torch.nn.Embedding = torch.nn.Embedding(_VOCAB, _DIM)
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList(
            [torch.nn.Linear(_DIM, _DIM) for _ in range(2)]
        )

    @override
    def forward(self, input_ids: torch.Tensor, return_dict: bool = True) -> tuple[torch.Tensor]:
        assert not return_dict
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = hidden + torch.tanh(layer(hidden))
        return (hidden,)


class _Lm(torch.nn.Module):
    """A tiny `*ForCausalLM`: `.model` plus an output head."""

    def __init__(self) -> None:
        super().__init__()
        self.model: _Body = _Body()
        self.head: torch.nn.Linear = torch.nn.Linear(_DIM, _VOCAB)

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.head

    @property
    def layers(self) -> torch.nn.ModuleList:
        return self.model.layers


class _CappedLm(_Lm):
    """Gemma-style: the config asks for cap * tanh(logits / cap) before the softmax."""

    config: SimpleNamespace = SimpleNamespace(final_logit_softcapping=0.5)


def _loaded(module: torch.nn.Module) -> LoadedModel:
    ref = ModelRef(repo_id="org/x", revision="a" * 40)
    return LoadedModel(ref=ref, directory=Path("."), module=module, size_bytes=1, param_count=1)


@pytest.fixture
def pair() -> tuple[LoadedModel, LoadedModel]:
    _ = torch.manual_seed(0)
    reference = _Lm()
    build = copy.deepcopy(reference)
    with torch.no_grad():
        _ = cast(torch.nn.Linear, build.layers[1]).weight.add_(0.5 * torch.randn(_DIM, _DIM))
    return _loaded(reference), _loaded(build)


_WINDOWS = [torch.tensor([1, 4, 2, 9, 3, 0, 7, 5])]


def test_only_the_perturbed_layer_costs_kl(pair: tuple[LoadedModel, LoadedModel]) -> None:
    reference, build = pair
    got = layer_swap_kl(reference, build, _WINDOWS)
    assert got[0] == pytest.approx(0.0, abs=1e-12)
    assert got[1] > 1e-4


def test_the_chunked_kl_matches_the_whole_window_kl(pair: tuple[LoadedModel, LoadedModel]) -> None:
    reference, build = pair
    window = torch.arange(_VOCAB).repeat(CHUNK_POSITIONS // _VOCAB + 2)
    teacher = final_hidden(reference.module, window)
    student = final_hidden(build.module, window)
    head = cast(_Lm, reference.module).head
    with torch.no_grad():
        whole = full_kl(torch.log_softmax(head(teacher), -1), torch.log_softmax(head(student), -1))
    got = chunked_full_kl(reference.module, teacher, student)
    assert teacher.shape[0] > CHUNK_POSITIONS
    torch.testing.assert_close(got, whole, rtol=1e-5, atol=1e-7)


def test_the_final_logit_softcap_is_applied() -> None:
    _ = torch.manual_seed(4)
    lm = _CappedLm()
    hidden = 50 * torch.randn(3, _DIM)
    got = chunked_full_kl(lm, hidden, torch.zeros_like(hidden))
    with torch.no_grad():
        capped = torch.tanh(lm.head(hidden) / 0.5) * 0.5
        zero = torch.tanh(lm.head(torch.zeros_like(hidden)) / 0.5) * 0.5
        want = full_kl(torch.log_softmax(capped, -1), torch.log_softmax(zero, -1))
        uncapped = full_kl(
            torch.log_softmax(lm.head(hidden), -1),
            torch.log_softmax(lm.head(torch.zeros_like(hidden)), -1),
        )
    assert not torch.allclose(got, uncapped)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-7)


def test_an_identical_build_costs_nothing_anywhere() -> None:
    _ = torch.manual_seed(1)
    reference = _loaded(_Lm())
    twin = _loaded(copy.deepcopy(reference.module))
    got = layer_swap_kl(reference, twin, _WINDOWS)
    assert got == {0: pytest.approx(0.0, abs=1e-12), 1: pytest.approx(0.0, abs=1e-12)}


def test_the_reference_is_restored_after_scoring(pair: tuple[LoadedModel, LoadedModel]) -> None:
    reference, build = pair
    before = copy.deepcopy(reference.module.state_dict())
    _ = layer_swap_kl(reference, build, _WINDOWS)
    for name, value in reference.module.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_a_bitsandbytes_4bit_layer_is_dequantized_and_swapped_in() -> None:
    bnb = pytest.importorskip("bitsandbytes")
    _ = torch.manual_seed(2)
    reference = _loaded(_Lm())
    build = copy.deepcopy(reference.module)
    assert isinstance(build, _Lm)
    dense = cast(torch.nn.Linear, build.layers[1])
    packed = bnb.nn.Linear4bit(_DIM, _DIM, bias=True, quant_type="nf4")
    _ = packed.load_state_dict(dense.state_dict())
    build.layers[1] = packed.to("cpu")
    before = copy.deepcopy(reference.module.state_dict())
    got = layer_swap_kl(reference, _loaded(build), _WINDOWS)
    assert got[0] == pytest.approx(0.0, abs=1e-12)
    assert got[1] > 0.0
    for name, value in reference.module.state_dict().items():
        assert torch.equal(value, before[name]), name


class _Fp8Scaled(torch.nn.Module):
    """compressed-tensors FP8 storage: an fp8 weight plus a per-row scale, dequantized in forward."""

    def __init__(self, dense: torch.nn.Linear) -> None:
        super().__init__()
        scale = dense.weight.detach().abs().amax(dim=1, keepdim=True) / 448
        fp8 = (dense.weight.detach() / scale).to(torch.float8_e4m3fn)
        self.weight: torch.nn.Parameter = torch.nn.Parameter(fp8, requires_grad=False)
        self.weight_scale: torch.nn.Parameter = torch.nn.Parameter(scale, requires_grad=False)
        self.bias: torch.nn.Parameter = torch.nn.Parameter(dense.bias.detach(), requires_grad=False)

    def dequantized(self) -> torch.Tensor:
        return self.weight.float() * self.weight_scale

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.dequantized().T.to(x.dtype) + self.bias


class _Packed(torch.nn.Module):
    """AutoRound/GPTQ-like storage: no `weight` key at all, int codes plus a scale buffer."""

    def __init__(self, dense: torch.nn.Linear) -> None:
        super().__init__()
        scale = dense.weight.detach().abs().amax() / 7
        self.register_buffer("qweight", torch.round(dense.weight.detach() / scale).to(torch.int8))
        self.register_buffer("scales", scale.reshape(1))
        self.bias: torch.nn.Parameter = torch.nn.Parameter(dense.bias.detach(), requires_grad=False)

    def dequantized(self) -> torch.Tensor:
        return cast(torch.Tensor, self.qweight).float() * cast(torch.Tensor, self.scales)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.dequantized().T.to(x.dtype) + self.bias


@pytest.mark.parametrize("storage", [_Fp8Scaled, _Packed])
def test_a_packed_or_scaled_layer_is_read_back_as_its_dense_weight(
    storage: type[_Fp8Scaled] | type[_Packed],
) -> None:
    _ = torch.manual_seed(3)
    reference = _loaded(_Lm())
    build = copy.deepcopy(reference.module)
    assert isinstance(build, _Lm)
    quantized = storage(cast(torch.nn.Linear, build.layers[1]))
    build.layers[1] = quantized
    state = dense_layer_state(build.layers[1], cast(_Lm, reference.module).layers[1])
    assert set(state) == {"weight", "bias"}
    torch.testing.assert_close(state["weight"], quantized.dequantized(), rtol=0, atol=1e-6)
    got = layer_swap_kl(reference, _loaded(build), _WINDOWS)
    assert got[0] == pytest.approx(0.0, abs=1e-12)
    assert got[1] > 0.0


def test_a_mismatched_submodule_that_is_not_linear_is_refused() -> None:
    target = torch.nn.LayerNorm(_DIM)
    donor = torch.nn.LayerNorm(_DIM)
    donor.register_buffer("weight_scale", torch.ones(1))
    with pytest.raises(ValueError, match="is not linear"):
        _ = dense_layer_state(donor, target)


def test_a_build_with_another_layer_layout_is_refused_and_leaves_the_reference_intact() -> None:
    reference = _loaded(_Lm())
    other = _Lm()
    other.layers[0] = torch.nn.Linear(_DIM, _DIM + 1)
    before = copy.deepcopy(reference.module.state_dict())
    with pytest.raises(ValueError, match="layer 0 of the build does not fit"):
        _ = layer_swap_kl(reference, _loaded(other), _WINDOWS)
    for name, value in reference.module.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_a_build_with_fewer_decoder_layers_is_refused_and_leaves_the_reference_intact() -> None:
    reference = _loaded(_Lm())
    shorter = _Lm()
    shorter.model.layers = torch.nn.ModuleList(list(shorter.layers)[:1])
    before = copy.deepcopy(reference.module.state_dict())
    with pytest.raises(ValueError, match="layer 1 of the build does not fit"):
        _ = layer_swap_kl(reference, _loaded(shorter), _WINDOWS)
    for name, value in reference.module.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_no_windows_is_refused(pair: tuple[LoadedModel, LoadedModel]) -> None:
    with pytest.raises(ValueError, match="no probe windows"):
        _ = layer_swap_kl(*pair, [])
