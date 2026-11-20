from __future__ import annotations

from typing import cast

import torch

__all__ = ["decoder_layer_list", "dense_layer_state"]

_DENSE_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_MATRIX_DIMS = 2


def dense_layer_state(donor: torch.nn.Module, target: torch.nn.Module) -> dict[str, torch.Tensor]:
    """A state for `target` (an unquantized decoder layer) that holds `donor`'s effective weights.

    A submodule whose own tensors match the target's (keys, shapes, a dense float dtype) is copied.
    Any other one (packed, scaled or fp8 storage: bitsandbytes, compressed-tensors, AutoRound) gets
    its dense weight from its own forward pass on the identity matrix, so the result is the weight
    the build applies, whatever its storage. That is exact for weight-only quantization and for
    dynamic per-token activation scaling (each identity row holds one 1.0); with a bias it is exact
    up to one rounding of weight + bias. Raises ValueError when such a submodule is not linear."""
    state: dict[str, torch.Tensor] = {}
    for name, target_sub in cast(list[tuple[str, torch.nn.Module]], list(target.named_modules())):
        wanted = _own_state(target_sub)
        if not wanted:
            continue
        try:
            donor_sub = donor.get_submodule(name)
        except AttributeError as err:
            raise ValueError(f"the build has no submodule {name!r}") from err
        have = _own_state(donor_sub)
        dense = have if _is_dense_like(have, wanted) else _probed(donor_sub, have, wanted, name)
        prefix = f"{name}." if name else ""
        state.update({prefix + key: value for key, value in dense.items()})
    return state


def _own_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The module's own state entries, packing extras included, without its children's."""
    children = {name for name, _ in module.named_children()}
    state = cast(dict[str, torch.Tensor], module.state_dict())
    return {k: v for k, v in state.items() if k.split(".")[0] not in children}


def _is_dense_like(have: dict[str, torch.Tensor], wanted: dict[str, torch.Tensor]) -> bool:
    return have.keys() == wanted.keys() and all(
        have[k].shape == wanted[k].shape
        and (have[k].dtype == wanted[k].dtype or have[k].dtype in _DENSE_FLOATS)
        for k in wanted
    )


def _probed(
    module: torch.nn.Module,
    have: dict[str, torch.Tensor],
    wanted: dict[str, torch.Tensor],
    name: str,
) -> dict[str, torch.Tensor]:
    """`weight` (and `bias`) of a linear build submodule, read from its forward on the identity."""
    weight = wanted.get("weight")
    if (
        weight is None
        or weight.dim() != _MATRIX_DIMS
        or set(wanted) - {"weight", "bias"}
        or not have
    ):
        detail = f"{sorted(have)} vs {sorted(wanted)}"
        raise ValueError(f"submodule {name!r} of the build differs and is not linear: {detail}")
    device = next(iter(have.values())).device
    eye = torch.eye(weight.shape[1], dtype=weight.dtype, device=device).unsqueeze(0)
    with torch.no_grad():
        rows = cast(torch.Tensor, module(eye))[0]
    dense: dict[str, torch.Tensor] = {}
    if "bias" in wanted:
        if "bias" not in have:
            raise ValueError(f"submodule {name!r} of the build has no bias")
        dense["bias"] = have["bias"]
        rows = rows - have["bias"].to(rows.dtype)
    dense["weight"] = rows.T.contiguous()
    if dense["weight"].shape != weight.shape:
        shapes = f"{tuple(dense['weight'].shape)} vs {tuple(weight.shape)}"
        raise ValueError(f"submodule {name!r} of the build computes the wrong weight: {shapes}")
    return dense


def decoder_layer_list(model: torch.nn.Module) -> torch.nn.ModuleList:
    """The model's one decoder ModuleList named `layers`; raise if there is none or several.

    A multimodal model also has vision or audio `layers`; then the one under `language_model` wins.
    """
    named = [
        (name, module)
        for name, module in cast(list[tuple[str, torch.nn.Module]], list(model.named_modules()))
        if name.split(".")[-1] == "layers" and isinstance(module, torch.nn.ModuleList)
    ]
    found = [m for _, m in named]
    if len(found) > 1:
        text = [m for n, m in named if "language_model" in n.split(".")]
        found = text if len(text) == 1 else found
    if len(found) != 1:
        raise ValueError(f"expected one decoder `layers` ModuleList, found {len(found)}")
    return found[0]
