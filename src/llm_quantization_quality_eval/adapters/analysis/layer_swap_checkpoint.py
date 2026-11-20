"""A BF16 27B checkpoint with ONE decoder layer replaced by another build's layer (stage B).

The result is a directory of symlinks to the BF16 shards plus one small safetensors file holding the swapped layer's
tensors, a merged `model.safetensors.index.json`, and a config whose `quantization_config` targets only that layer.
layer_stream reads such a build like any ModelOpt checkpoint, so the existing layer-stream scorer gives the
end-to-end KL of "this layer quantized, the rest BF16" without a 54 GB copy per layer.
"""

import json
from pathlib import Path
from typing import ClassVar, Final, cast

import torch
from pydantic import BaseModel, ConfigDict, ValidationError
from safetensors import safe_open
from safetensors.torch import save_file

__all__ = ["build_layer_swap"]

_INDEX: Final = "model.safetensors.index.json"
_SWAP_FILE: Final = "layer_swap.safetensors"
_LAYER_PREFIX: Final = "model.language_model.layers."
_KEEP_SUFFIXES: Final = (".json", ".jinja", ".txt")


class _WeightIndex(BaseModel):
    """`model.safetensors.index.json`: tensor name to shard file."""

    weight_map: dict[str, str]


class _QuantConfig(BaseModel):
    """A ModelOpt `quantization_config`; the keys the swap does not touch pass through unchanged."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow")

    quantized_layers: dict[str, object]


class _DonorConfig(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow")

    quantization_config: _QuantConfig


def _read_json(path: Path) -> str:
    try:
        return path.read_text()
    except OSError as err:
        raise ValueError(f"cannot read checkpoint file {path}: {err}") from err


def _weight_map(model_dir: Path) -> dict[str, str]:
    path = model_dir / _INDEX
    try:
        return _WeightIndex.model_validate_json(_read_json(path)).weight_map
    except ValidationError as err:
        raise ValueError(f"{path} is not a safetensors index: {err}") from err


def _layer_tensors(donor_dir: Path, prefix: str) -> dict[str, torch.Tensor]:
    wanted = {k: s for k, s in _weight_map(donor_dir).items() if k.startswith(prefix)}
    if not wanted:
        raise ValueError(f"donor {donor_dir} has no tensors under {prefix}")
    out: dict[str, torch.Tensor] = {}
    for shard in sorted(set(wanted.values())):
        with safe_open(donor_dir / shard, "pt") as handle:
            for name in (k for k, s in wanted.items() if s == shard):
                out[name] = handle.get_tensor(name)
    return out


def _swap_config(base_dir: Path, donor_dir: Path, prefix: str) -> dict[str, object]:
    config = cast(dict[str, object], json.loads(_read_json(base_dir / "config.json")))
    donor_path = donor_dir / "config.json"
    try:
        donor = _DonorConfig.model_validate_json(_read_json(donor_path))
    except ValidationError as err:
        raise ValueError(f"{donor_path} has no usable quantization_config: {err}") from err
    quant = donor.quantization_config
    quant.quantized_layers = {
        m: v for m, v in quant.quantized_layers.items() if m.startswith(prefix)
    }
    config["quantization_config"] = quant.model_dump()
    return config


def _link_base(base_dir: Path, out_dir: Path) -> None:
    for path in base_dir.iterdir():
        if path.name in (_INDEX, "config.json"):
            continue
        if path.suffix == ".safetensors" or path.suffix in _KEEP_SUFFIXES:
            (out_dir / path.name).symlink_to(path.resolve())


def build_layer_swap(base_dir: Path, donor_dir: Path, layer: int, out_dir: Path) -> None:
    """`out_dir` = `base_dir` with decoder layer `layer` taken from `donor_dir` (a ModelOpt build)."""
    prefix = f"{_LAYER_PREFIX}{layer}."
    tensors = _layer_tensors(donor_dir, prefix)
    out_dir.mkdir(parents=True, exist_ok=False)
    _link_base(base_dir, out_dir)
    save_file(tensors, out_dir / _SWAP_FILE, metadata={"format": "pt"})
    weight_map = {k: s for k, s in _weight_map(base_dir).items() if not k.startswith(prefix)}
    weight_map.update({name: _SWAP_FILE for name in tensors})
    _ = (out_dir / _INDEX).write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1)
    )
    _ = (out_dir / "config.json").write_text(
        json.dumps(_swap_config(base_dir, donor_dir, prefix), indent=1)
    )
