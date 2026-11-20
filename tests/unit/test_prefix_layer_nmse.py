"""per-layer prefix NMSE is 0 for an untouched arm, grows with noise, and groups by layer type."""

import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

from llm_quantization_quality_eval.adapters.quantize.prefix_layer_nmse import (
    kind_means,
    layer_kinds,
    layer_prompt_nmse,
    reference_layer_hiddens,
)

_PROMPTS = [tuple((7 * i + j) % 64 for j in range(5 + i % 4)) for i in range(8)]


def _model(noise_layer: int | None = None, scale: float = 0.0) -> LlamaForCausalLM:
    _ = torch.manual_seed(17734)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = LlamaForCausalLM(config).eval()
    if noise_layer is not None:
        with torch.no_grad():
            weight = model.get_parameter(f"model.layers.{noise_layer}.mlp.down_proj.weight")
            _ = weight.add_(scale * torch.randn_like(weight))
    return model


def _rows(nmse: object) -> list[list[float]]:
    return cast(list[list[float]], np.asarray(nmse, dtype=np.float64).tolist())


def test_untouched_is_zero_and_noise_starts_at_its_layer(tmp_path: Path) -> None:
    refs = reference_layer_hiddens(_model, _PROMPTS, tmp_path / "refs.safetensors")
    assert (tmp_path / "refs.safetensors").is_file()
    again = reference_layer_hiddens(_model, _PROMPTS, tmp_path / "refs.safetensors")
    assert len(again) == len(_PROMPTS)
    assert len(again[0]) == 3
    clean = _rows(layer_prompt_nmse(_model(), _PROMPTS, refs))
    assert len(clean) == 3
    assert all(v == 0.0 for row in clean for v in row)
    nmse = _rows(layer_prompt_nmse(_model(1, 0.1), _PROMPTS, refs))
    assert all(v == 0.0 for v in nmse[0])
    assert all(v > 0.0 for row in nmse[1:] for v in row)


def test_cache_for_other_prompts_or_without_header_is_refused(tmp_path: Path) -> None:
    """8 prompts x 3 layers once matched any prompt set with a factorizing tensor count."""
    cache = tmp_path / "refs.safetensors"
    _ = reference_layer_hiddens(_model, _PROMPTS, cache)
    other = [tuple(reversed(ids)) for ids in _PROMPTS]
    with pytest.raises(ValueError, match="other probe prompts"):
        _ = reference_layer_hiddens(_model, other, cache)
    save_file(load_file(str(cache)), str(cache))  # same tensors, no header
    with pytest.raises(ValueError, match="no header"):
        _ = reference_layer_hiddens(_model, _PROMPTS, cache)


def test_empty_prompts_and_zero_norm_reference_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no probe prompts"):
        _ = reference_layer_hiddens(_model, [], tmp_path / "r.safetensors")
    with pytest.raises(ValueError, match="0 prompts"):
        _ = layer_prompt_nmse(_model(), [], [])
    refs = reference_layer_hiddens(_model, _PROMPTS[:1], tmp_path / "one.safetensors")
    zeroed = [[torch.zeros_like(h) for h in refs[0]]]
    with pytest.raises(ValueError, match="zero-norm"):
        _ = layer_prompt_nmse(_model(), _PROMPTS[:1], zeroed)


def test_kind_means_groups_layers_by_type() -> None:
    nmse = np.array([[1.0, 3.0], [2.0, 4.0], [10.0, 20.0]])
    groups = kind_means(nmse, ["linear_attention", "linear_attention", "full_attention"])
    assert groups["linear_attention"].tolist() == [1.5, 3.5]
    assert groups["full_attention"].tolist() == [10.0, 20.0]
    with pytest.raises(ValueError, match="layer types"):
        _ = kind_means(nmse, ["full_attention"])


def test_layer_kinds_reads_text_config_and_raises_without(tmp_path: Path) -> None:
    _ = (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"layer_types": ["a", "b"]}})
    )
    assert layer_kinds(tmp_path) == ["a", "b"]
    _ = (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="layer_types"):
        _ = layer_kinds(tmp_path)
