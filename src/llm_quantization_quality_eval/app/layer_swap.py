"""layer_swap: how much KL one decoder layer of a build costs when it is the only layer swapped in."""

import copy
import logging

import torch

from llm_quantization_quality_eval.adapters.quantize.chunked_head import (
    chunked_full_kl,
    final_hidden,
)
from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import (
    decoder_layer_list,
    dense_layer_state,
)
from llm_quantization_quality_eval.app.gpu_memory import held_on_host, on_device
from llm_quantization_quality_eval.core.ports import LoadedModel

__all__ = ["LayoutMismatch", "layer_swap_kl"]

_LOG = logging.getLogger(__name__)


class LayoutMismatch(ValueError):
    """The build's decoder layer does not have the reference's tensors (a packed quantization)."""


def _swap_in(
    target: torch.nn.Module, donor: torch.nn.Module, index: int, device: torch.device
) -> None:
    """Copy decoder layer `index` of `donor` into `target`, packed or scaled weights read back as
    the dense weights the build applies; a layout mismatch raises. The donor layer is read on
    `device`, where its quantized kernels run."""
    try:
        layer = decoder_layer_list(target)[index]
        donor_layer = decoder_layer_list(donor)[index]
        with on_device(donor_layer, device):
            _ = layer.load_state_dict(dense_layer_state(donor_layer, layer), strict=True)
    except (RuntimeError, IndexError, ValueError) as err:
        raise LayoutMismatch(
            f"layer {index} of the build does not fit the reference: {err}"
        ) from err


def _swapped_kl(
    pair: tuple[LoadedModel, LoadedModel], index: int, window: torch.Tensor, teacher: torch.Tensor
) -> float:
    """Mean KL(teacher || reference with layer `index` from the build) on one window.

    The reference layer is restored after, also when scoring raises."""
    reference, build = pair
    layer = decoder_layer_list(reference.module)[index]
    original = copy.deepcopy(layer.state_dict())
    try:
        _swap_in(reference.module, build.module, index, teacher.device)
        student = final_hidden(reference.module, window)
        return float(chunked_full_kl(reference.module, teacher, student).mean())
    finally:
        _ = layer.load_state_dict(original, strict=True)


def layer_swap_kl(
    reference: LoadedModel, build: LoadedModel, windows: list[torch.Tensor]
) -> dict[int, float]:
    """Layer index -> mean full-vocabulary KL(reference || reference with that one layer from `build`).

    The reference is restored after every layer, also when scoring raises. The build must share the
    reference's layer layout; a packed or scaled linear submodule (bitsandbytes, compressed-tensors,
    AutoRound) is read back as its dense weight, any other mismatch is refused.

    The build is read one decoder layer at a time, so it waits in host memory and only the layer
    being read is on the card: the stage then holds the reference's resident parts and one layer."""
    if not windows:
        raise ValueError("no probe windows")
    count = len(decoder_layer_list(reference.module))
    totals = [0.0] * count
    # Windows outside: each window's teacher runs once, and only its hidden states [T, H] (MBs, on
    # the model's device) are kept; full-vocabulary log-probs exist one position chunk at a time.
    with held_on_host(build.module):
        for number, window in enumerate(windows, start=1):
            teacher = final_hidden(reference.module, window)
            for index in range(count):
                totals[index] += _swapped_kl((reference, build), index, window, teacher)
            del teacher
            _LOG.info("layer swap: window %d of %d done for %d layers", number, len(windows), count)
    return {index: total / len(windows) for index, total in enumerate(totals)}
