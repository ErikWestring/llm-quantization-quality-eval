"""Unit tests for adapters.analysis.layer_swap_checkpoint on tiny real safetensors directories."""

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from llm_quantization_quality_eval.adapters.analysis.layer_swap_checkpoint import build_layer_swap

_P = "model.language_model.layers."


def _write_model(root: Path, fill: float, quantized: bool) -> None:
    """Two decoder layers in two shards, every tensor filled with `fill`."""
    root.mkdir()
    shard_a, shard_b = "model-00001.safetensors", "model-00002.safetensors"
    save_file({f"{_P}0.w": torch.full((2, 2), fill)}, root / shard_a, metadata={"format": "pt"})
    save_file({f"{_P}1.w": torch.full((2, 2), fill)}, root / shard_b, metadata={"format": "pt"})
    weight_map = {f"{_P}0.w": shard_a, f"{_P}1.w": shard_b}
    _ = (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    config: dict[str, object] = {"architectures": ["Tiny"]}
    if quantized:
        config["quantization_config"] = {
            "quantized_layers": {f"{_P}0.w": {"bits": 4}, f"{_P}1.w": {"bits": 4}}
        }
    _ = (root / "config.json").write_text(json.dumps(config))
    _ = (root / "tokenizer.json").write_text("{}")
    _ = (root / "notes.md").write_text("not carried over")


@pytest.fixture
def models(tmp_path: Path) -> tuple[Path, Path]:
    base, donor = tmp_path / "base", tmp_path / "donor"
    _write_model(base, 1.0, quantized=False)
    _write_model(donor, 7.0, quantized=True)
    return base, donor


def _tensor(directory: Path, filename: str, name: str) -> torch.Tensor:
    with safe_open(directory / filename, "pt") as handle:
        return handle.get_tensor(name)


def test_swapped_layer_comes_from_the_donor_and_the_rest_from_the_base(
    models: tuple[Path, Path], tmp_path: Path
) -> None:
    base, donor = models
    out = tmp_path / "swap"
    build_layer_swap(base, donor, 1, out)
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert index[f"{_P}1.w"] == "layer_swap.safetensors"
    assert index[f"{_P}0.w"] == "model-00001.safetensors"
    assert _tensor(out, index[f"{_P}1.w"], f"{_P}1.w").eq(7.0).all()
    assert _tensor(out, index[f"{_P}0.w"], f"{_P}0.w").eq(1.0).all()


def test_config_quantizes_only_the_swapped_layer(models: tuple[Path, Path], tmp_path: Path) -> None:
    base, donor = models
    out = tmp_path / "swap"
    build_layer_swap(base, donor, 0, out)
    config = json.loads((out / "config.json").read_text())
    assert config["architectures"] == ["Tiny"]
    assert list(config["quantization_config"]["quantized_layers"]) == [f"{_P}0.w"]


def test_malformed_weight_index_is_one_clear_error(
    models: tuple[Path, Path], tmp_path: Path
) -> None:
    base, donor = models
    _ = (donor / "model.safetensors.index.json").write_text(json.dumps({"weight_map": [1]}))
    with pytest.raises(ValueError, match="is not a safetensors index"):
        build_layer_swap(base, donor, 1, tmp_path / "swap")


def test_donor_without_quantization_config_is_refused(
    models: tuple[Path, Path], tmp_path: Path
) -> None:
    base, donor = models
    _ = (donor / "config.json").write_text(json.dumps({"architectures": ["Tiny"]}))
    with pytest.raises(ValueError, match="no usable quantization_config"):
        build_layer_swap(base, donor, 1, tmp_path / "swap")


def test_missing_index_names_the_file(models: tuple[Path, Path], tmp_path: Path) -> None:
    base, donor = models
    (donor / "model.safetensors.index.json").unlink()
    with pytest.raises(ValueError, match="cannot read checkpoint file"):
        build_layer_swap(base, donor, 1, tmp_path / "swap")


def test_base_shards_and_metadata_files_are_symlinked_but_other_files_are_not(
    models: tuple[Path, Path], tmp_path: Path
) -> None:
    base, donor = models
    out = tmp_path / "swap"
    build_layer_swap(base, donor, 0, out)
    assert (out / "model-00002.safetensors").is_symlink()
    assert (out / "tokenizer.json").is_symlink()
    assert not (out / "notes.md").exists()
    assert not (out / "config.json").is_symlink()


def test_a_layer_the_donor_lacks_is_refused_before_anything_is_written(
    models: tuple[Path, Path], tmp_path: Path
) -> None:
    base, donor = models
    out = tmp_path / "swap"
    with pytest.raises(ValueError, match="no tensors under"):
        build_layer_swap(base, donor, 9, out)
    assert not out.exists()


def test_an_existing_output_directory_is_refused(models: tuple[Path, Path], tmp_path: Path) -> None:
    base, donor = models
    out = tmp_path / "swap"
    out.mkdir()
    with pytest.raises(FileExistsError):
        build_layer_swap(base, donor, 0, out)
