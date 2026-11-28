# pyright: reportUnknownMemberType=false
# (torch.manual_seed ships untyped)
import copy
from collections.abc import Callable
from typing import cast, override

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from llm_quantization_quality_eval.adapters.analysis.layer_diff import (
    LOCAL,
    LOCAL_COS,
    PROPAGATED,
    PROPAGATED_COS,
    LayerDiff,
    _Err,
    check_fresh,
    measure_layer_diff,
    measure_linear_diff,
    top_modules,
)
from llm_quantization_quality_eval.core.platform.errors import StaleMeasurement

_WIDTH = 8
_PROMPTS = [(1, 2, 3, 4), (5, 6, 7)]


class _Attn(torch.nn.Module):
    """Called with hidden_states= and returns a tuple, like the HF attention blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.proj: torch.nn.Linear = torch.nn.Linear(_WIDTH, _WIDTH)

    @override
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.proj(hidden_states), None


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn: _Attn = _Attn()
        self.mlp: torch.nn.Linear = torch.nn.Linear(_WIDTH, _WIDTH)

    @override
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        attn = cast(tuple[torch.Tensor, None], self.self_attn(hidden_states=hidden))
        hidden = hidden + attn[0]
        return hidden + cast(torch.Tensor, self.mlp(hidden))


class _Toy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        _ = torch.manual_seed(0)
        self.embed: torch.nn.Embedding = torch.nn.Embedding(10, _WIDTH)
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList([_Layer(), _Layer()])

    @override
    def forward(
        self, input_ids: torch.Tensor, use_cache: bool, logits_to_keep: int
    ) -> torch.Tensor:
        assert not use_cache
        assert logits_to_keep == 1  # the block I/O needs no vocabulary-sized logits
        hidden = cast(torch.Tensor, self.embed(input_ids))
        for layer in self.layers:
            hidden = cast(torch.Tensor, layer(hidden))
        return hidden


def _perturbed(model: _Toy, block: str) -> _Toy:
    quantized = copy.deepcopy(model)
    with torch.no_grad():
        weight = quantized.get_submodule(block).get_parameter("weight")
        _ = weight.add_(0.05 * torch.randn_like(weight))
    return quantized


@settings(max_examples=25, deadline=None)
@given(scales=st.lists(st.floats(0.0, 1.0), min_size=2, max_size=4, unique=True))
def test_local_error_is_monotone_in_perturbation_scale(scales: list[float]) -> None:
    model = _Toy()
    _ = torch.manual_seed(1)
    noise = torch.randn_like(model.get_submodule("layers.0.mlp").get_parameter("weight"))
    errors: list[float] = []
    for scale in sorted(scales):
        quantized = copy.deepcopy(model)
        with torch.no_grad():
            _ = quantized.get_submodule("layers.0.mlp").get_parameter("weight").add_(scale * noise)
        errors.append(measure_layer_diff(model, quantized, _PROMPTS)["layers.0.mlp"][LOCAL])
    assert errors == sorted(errors)


def test_identity_build_has_zero_error_everywhere() -> None:
    model = _Toy()
    per_module = measure_layer_diff(model, copy.deepcopy(model), _PROMPTS)
    assert sorted(per_module) == [
        "layers.0.mlp",
        "layers.0.self_attn",
        "layers.1.mlp",
        "layers.1.self_attn",
    ]
    assert all(stats[LOCAL] == 0.0 and stats[PROPAGATED] == 0.0 for stats in per_module.values())


def test_local_error_stays_in_the_changed_block_and_propagates_downstream() -> None:
    model = _Toy()
    per_module = measure_layer_diff(model, _perturbed(model, "layers.0.mlp"), _PROMPTS)
    assert per_module["layers.0.mlp"][LOCAL] > 0.0
    assert per_module["layers.0.self_attn"][LOCAL] == 0.0
    assert per_module["layers.1.mlp"][LOCAL] == 0.0
    assert per_module["layers.1.mlp"][PROPAGATED] > 0.0
    assert top_modules(per_module, LOCAL, 1)[0][0] == "layers.0.mlp"


def test_identity_build_has_unit_cosine_everywhere() -> None:
    model = _Toy()
    per_module = measure_layer_diff(model, copy.deepcopy(model), _PROMPTS)
    for stats in per_module.values():
        assert stats[LOCAL_COS] == pytest.approx(1.0)
        assert stats[PROPAGATED_COS] == pytest.approx(1.0)


def test_linear_diff_pins_the_changed_linear_only() -> None:
    model = _Toy()
    per_linear = measure_linear_diff(model, _perturbed(model, "layers.1.self_attn.proj"), _PROMPTS)
    assert sorted(per_linear) == [
        "layers.0.mlp",
        "layers.0.self_attn.proj",
        "layers.1.mlp",
        "layers.1.self_attn.proj",
    ]
    assert per_linear["layers.1.self_attn.proj"][LOCAL] > 0.0
    assert per_linear["layers.1.self_attn.proj"][LOCAL_COS] < 1.0
    assert all(per_linear[n][LOCAL] == 0.0 for n in per_linear if n != "layers.1.self_attn.proj")


class _PackedLinear(torch.nn.Module):
    """A packed build's own Linear class: not an nn.Linear, same call signature."""

    def __init__(self, inner: torch.nn.Linear) -> None:
        super().__init__()
        self.inner: torch.nn.Linear = inner

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x)


def test_linear_diff_reaches_a_packed_linear_that_is_not_an_nn_linear() -> None:
    model = _Toy()
    packed = copy.deepcopy(model)
    attn = packed.get_submodule("layers.1.self_attn")
    attn.proj = _PackedLinear(cast(torch.nn.Linear, attn.proj))
    per_linear = measure_linear_diff(model, packed, _PROMPTS)
    assert per_linear["layers.1.self_attn.proj"][LOCAL] == 0.0


@pytest.mark.parametrize("measure", [measure_layer_diff, measure_linear_diff])
def test_vision_tower_blocks_are_not_measured(
    measure: Callable[[torch.nn.Module, torch.nn.Module, list[tuple[int, ...]]], object],
) -> None:
    model = _Toy()
    model.visual = torch.nn.Module()
    model.visual.blocks = torch.nn.ModuleList([_Layer()])
    per_module = cast(dict[str, object], measure(model, copy.deepcopy(model), _PROMPTS))
    assert not [name for name in per_module if name.startswith("visual.")]


def test_failed_hook_registration_leaves_no_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _Toy()

    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("hook refused")

    monkeypatch.setattr(model.layers[1].mlp, "register_forward_hook", _refuse)
    with pytest.raises(RuntimeError, match="hook refused"):
        _ = measure_layer_diff(model, copy.deepcopy(model), _PROMPTS)
    hooked = [m for m in model.modules() if m._forward_hooks or m._forward_pre_hooks]
    assert not hooked


@pytest.mark.parametrize("measure", [measure_layer_diff, measure_linear_diff])
def test_reference_module_missing_from_quantized_raises(
    measure: Callable[[torch.nn.Module, torch.nn.Module, list[tuple[int, ...]]], object],
) -> None:
    model = _Toy()
    deeper = copy.deepcopy(model)
    _ = deeper.layers.append(_Layer())
    with pytest.raises(ValueError, match="never reached reference modules"):
        _ = measure(deeper, model, _PROMPTS)


@pytest.mark.parametrize("measure", [measure_layer_diff, measure_linear_diff])
def test_a_model_with_no_decoder_modules_is_refused(
    measure: Callable[[torch.nn.Module, torch.nn.Module, list[tuple[int, ...]]], object],
) -> None:
    empty = _Toy()
    empty.layers = torch.nn.ModuleList()
    with pytest.raises(ValueError, match=r"no decoder (block|Linear) ran on the probe"):
        _ = measure(empty, copy.deepcopy(empty), _PROMPTS)


def test_a_build_whose_forward_skips_a_block_is_refused() -> None:
    model = _Toy()
    shallow = copy.deepcopy(model)
    shallow.forward = lambda input_ids, use_cache, logits_to_keep: shallow.layers[0](
        shallow.embed(input_ids)
    )
    with pytest.raises(ValueError, match="never reached reference modules"):
        _ = measure_layer_diff(model, shallow, _PROMPTS)


def test_a_build_that_runs_every_block_is_accepted() -> None:
    model = _Toy()
    assert set(measure_layer_diff(model, copy.deepcopy(model), _PROMPTS)) >= {"layers.1.mlp"}


def test_check_fresh_refuses_other_inputs() -> None:
    diff = LayerDiff("p", "s", "b", {}, {})
    check_fresh(diff, "p", "s", "b")
    with pytest.raises(StaleMeasurement):
        check_fresh(diff, "p", "s", "other-build")


def test_one_outlier_token_dominates_pooled_rel_l2_but_not_mean_cosine() -> None:
    target = torch.ones(100, 8)
    target[0] *= 1000.0  # a massive-activation token carries nearly all the energy
    got = target.clone()
    got[1:] += 0.5 * torch.randn(99, 8, generator=torch.Generator().manual_seed(0))
    err = _Err()
    err.add(target, got)
    assert err.rel_l2() < 0.01  # pooled L2 hides the damage on 99 ordinary tokens
    assert err.mean_cos() < 0.97  # the per-token cosine sees it
