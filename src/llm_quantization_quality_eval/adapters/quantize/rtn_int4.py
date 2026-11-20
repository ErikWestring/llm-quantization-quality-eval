"""Round-to-nearest symmetric int4 fake quantization: the stand-in quant the CPU demo scores."""

import logging

import torch

__all__ = ["fake_quantize_int4"]

_QMAX = 7
_EPS = 1e-12
_DEFAULT_GROUP = 128
_SKIP = ("lm_head",)
_LOG = logging.getLogger(__name__)


def _round_weight(weight: torch.Tensor, group_size: int, name: str) -> torch.Tensor:
    out_features, in_features = weight.shape
    group = group_size if in_features % group_size == 0 else in_features
    if group != group_size:
        _LOG.warning(
            "%s: in_features %d is not a multiple of group size %d; one scale per row",
            name,
            in_features,
            group_size,
        )
    grouped = weight.float().reshape(out_features, in_features // group, group)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(_EPS) / _QMAX
    levels = torch.round(grouped / scale).clamp(-_QMAX - 1, _QMAX)
    return (levels * scale).reshape(out_features, in_features).to(weight.dtype)


def fake_quantize_int4(module: torch.nn.Module, group_size: int = _DEFAULT_GROUP) -> int:
    """Replace every Linear weight (except lm_head) by its int4 round trip; returns how many changed.

    Weights stay in their float dtype, so the model runs anywhere; only the values are 4-bit."""
    changed = 0
    with torch.no_grad():
        for name, child in module.named_modules():
            if isinstance(child, torch.nn.Linear) and not name.endswith(_SKIP):
                _ = child.weight.copy_(_round_weight(child.weight, group_size, name))
                changed += 1
    return changed
