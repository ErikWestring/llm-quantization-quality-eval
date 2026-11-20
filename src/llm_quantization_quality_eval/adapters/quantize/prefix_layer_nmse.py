"""Per-layer prefix NMSE, grouped by layer type: GDN (`linear_attention`) vs `full_attention`.

NMSE_l = ||h_q,l - h_bf16,l||² / ||h_bf16,l||² of decoder layer l's output, one value per (layer, prompt). It is
cumulative: layer l sees the quantization error of layers 0..l-1 as well as its own, so the first layer of a type
is the clean read and later ones include propagation. The BF16 reference hiddens of every layer are cached as
safetensors keyed `<prompt>.<layer>`; arms are compared per layer type by the paired per-prompt difference.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from llm_quantization_quality_eval.adapters.analysis.layer_diff import block_output
from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import decoder_layer_list
from llm_quantization_quality_eval.core.scoring.judge_models import TokenIds

__all__ = ["kind_means", "layer_kinds", "layer_prompt_nmse", "reference_layer_hiddens"]

_LOG = logging.getLogger(__name__)


class _Reached(Exception):
    """Raised by the last layer's hook: the norm and lm_head are not needed."""


def layer_kinds(build: Path) -> list[str]:
    """The decoder's `layer_types` list of `build`'s config.json; raise if it has none."""
    config = cast(dict[str, object], json.loads((build / "config.json").read_text()))
    text = cast(dict[str, object], config.get("text_config", config))
    kinds = text.get("layer_types")
    if not isinstance(kinds, list) or not kinds:
        raise ValueError(f"{build}/config.json has no layer_types")
    return [str(kind) for kind in cast(list[object], kinds)]


def _layer_hiddens(model: torch.nn.Module, ids: TokenIds) -> list[torch.Tensor]:
    """Every decoder layer's output for one prompt, each shape (tokens, hidden), in layer order."""
    layers = decoder_layer_list(model)
    captured: list[torch.Tensor] = []
    last = len(layers) - 1

    def grab(index: int) -> Callable[[torch.nn.Module, tuple[object, ...], object], None]:
        def hook(_m: torch.nn.Module, _a: tuple[object, ...], out: object) -> None:
            captured.append(block_output(out)[0])
            if index == last:
                raise _Reached

        return hook

    handles = [layer.register_forward_hook(grab(i)) for i, layer in enumerate(layers)]
    device = next(model.parameters()).device
    try:
        with torch.inference_mode():
            _ = cast(object, model(input_ids=torch.tensor([ids], device=device), use_cache=False))
    except _Reached:
        pass
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != len(layers):
        raise RuntimeError(f"only {len(captured)} of {len(layers)} decoder layers ran")
    return captured


def reference_layer_hiddens(
    load: Callable[[], torch.nn.Module], prompts: list[TokenIds], cache: Path
) -> list[list[torch.Tensor]]:
    """BF16 per-layer hiddens per prompt (`[prompt][layer]`), from `cache` when present, else computed with the
    model `load` returns and written there. Stored in the model's own dtype so an untouched arm scores 0.
    The cache header pins the prompt tokens' sha256 and the layer count; a mismatch is refused."""
    if not prompts:
        raise ValueError("no probe prompts")
    digest = _prompts_sha256(prompts)
    if cache.is_file():
        return _read_reference(cache, digest, len(prompts))
    model = load()
    hiddens = [[h.to("cpu").contiguous() for h in _layer_hiddens(model, ids)] for ids in prompts]
    cache.parent.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(".partial")
    _LOG.info("write tensors %s", str(partial))
    save_file(
        {f"{p}.{n}": h for p, row in enumerate(hiddens) for n, h in enumerate(row)},
        str(partial),
        metadata={_PROMPTS_KEY: digest, _LAYERS_KEY: str(len(hiddens[0]))},
    )
    _ = partial.rename(cache)
    return hiddens


_PROMPTS_KEY = "prompts_sha256"
_LAYERS_KEY = "layers"


def _prompts_sha256(prompts: list[TokenIds]) -> str:
    return hashlib.sha256(json.dumps([list(ids) for ids in prompts]).encode()).hexdigest()


def _read_reference(cache: Path, digest: str, prompt_count: int) -> list[list[torch.Tensor]]:
    _LOG.info("read tensors %s", str(cache))
    with safe_open(str(cache), framework="pt") as handle:
        header = cast(dict[str, str] | None, handle.metadata())
    if header is None or header.get(_PROMPTS_KEY) != digest:
        raise ValueError(
            f"{cache} was written for other probe prompts (or has no header); remove it"
        )
    layer_count = int(header[_LAYERS_KEY])
    stored = load_file(str(cache))
    if len(stored) != prompt_count * layer_count:
        raise ValueError(
            f"{cache} holds {len(stored)} tensors, header says {prompt_count} x {layer_count}"
        )
    return [[stored[f"{p}.{n}"] for n in range(layer_count)] for p in range(prompt_count)]


def layer_prompt_nmse(
    model: torch.nn.Module, prompts: list[TokenIds], references: list[list[torch.Tensor]]
) -> NDArray[np.float64]:
    """NMSE of every layer's output against the BF16 reference, shape (layers, prompts)."""
    if not prompts or len(prompts) != len(references):
        raise ValueError(f"{len(prompts)} prompts but {len(references)} reference rows")
    values = np.empty((len(references[0]), len(prompts)), dtype=np.float64)
    for i, (ids, refs) in enumerate(zip(prompts, references, strict=True)):
        got = _layer_hiddens(model, ids)
        if len(got) != len(refs):
            raise ValueError(f"prompt {i}: {len(got)} layers vs {len(refs)} reference layers")
        for n, (g, r) in enumerate(zip(got, refs, strict=True)):
            gf, rf = g.float(), r.to(g.device).float()
            if gf.shape != rf.shape:
                raise ValueError(f"prompt {i} layer {n}: {tuple(gf.shape)} vs {tuple(rf.shape)}")
            ref_energy = rf.pow(2).sum()
            if not bool(ref_energy > 0):
                raise ValueError(f"prompt {i} layer {n}: zero-norm BF16 reference, NMSE undefined")
            values[n, i] = ((gf - rf).pow(2).sum() / ref_energy).item()
    return values


def kind_means(nmse: NDArray[np.float64], kinds: list[str]) -> dict[str, NDArray[np.float64]]:
    """Per-prompt NMSE averaged over the layers of each type: `{kind: (prompts,)}`."""
    if nmse.shape[0] != len(kinds):
        raise ValueError(f"{nmse.shape[0]} scored layers but {len(kinds)} layer types")
    return {
        kind: nmse[[n for n, k in enumerate(kinds) if k == kind]].mean(axis=0)
        for kind in dict.fromkeys(kinds)
    }
