"""Hugging Face model adapter: pin by commit SHA, refuse gated repos, load, score log-probs."""

import gc
import json
import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Protocol, cast

import torch
from httpx import HTTPError
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

from llm_quantization_quality_eval.core.platform.errors import (
    ConfigError,
    GatedModel,
    ModelFilesMissing,
)
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import Dtype, ModelRef

__all__ = ["HfModel", "check_gated", "resolve_revision"]

_LOG = logging.getLogger(__name__)
_LOGSOFTMAX_CHUNK_POSITIONS = 256
_TORCH_DTYPE: Final[Mapping[Dtype, torch.dtype]] = {
    Dtype.BF16: torch.bfloat16,
    Dtype.FP16: torch.float16,
    Dtype.FP32: torch.float32,
}


class _CausalLmOutput(Protocol):
    logits: torch.Tensor


def resolve_revision(repo_id: str, revision: str | None) -> str:
    """The full commit SHA a branch, tag or SHA names today (None means the default branch)."""
    sha = HfApi().model_info(repo_id, revision=revision).sha
    if sha is None:
        raise ConfigError(f"{repo_id}@{revision}: the Hub returned no commit SHA")
    return sha


def check_gated(repo_id: str) -> None:
    """Raise GatedModel for a repo that needs a licence acceptance or token.

    A repo that does not exist, is private, or cannot be reached raises ConfigError naming it."""
    try:
        gated = HfApi().model_info(repo_id).gated
    except GatedRepoError as error:
        raise GatedModel(f"{repo_id} is gated; accept its terms by hand, then rerun") from error
    except RepositoryNotFoundError as error:
        raise ConfigError(f"{repo_id}: no such repo, or it is private") from error
    except (HTTPError, OSError) as error:
        raise ConfigError(f"{repo_id}: the Hub could not be read ({error})") from error
    if gated:
        raise GatedModel(f"{repo_id} is gated ({gated}); accept its terms by hand, then rerun")


# Tensors of the vision and audio towers: qeval scores text, so they count in neither size nor weights.
_NON_TEXT_MARKERS: Final = (
    ".visual.",
    ".vision_tower.",
    ".audio_tower.",
    ".embed_vision.",
    ".embed_audio.",
)


def _text_tensors(directory: Path) -> list[tuple[int, int]]:
    """(weights, bytes) of every text tensor in the shard headers; no tensor is read."""
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise ModelFilesMissing(f"no .safetensors shards in {directory}")
    tensors: list[tuple[int, int]] = []
    for shard in shards:
        with shard.open("rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            header = cast(dict[str, object], json.loads(handle.read(header_len)))
        for name, entry in header.items():
            if name == "__metadata__" or any(m in f".{name}" for m in _NON_TEXT_MARKERS):
                continue
            tensor = cast(dict[str, list[int]], entry)
            start, end = tensor["data_offsets"]
            tensors.append((math.prod(tensor["shape"]), end - start))
    return tensors


def _size_bytes(directory: Path) -> int:
    """Bytes of the text weights on file (the vision and audio towers are left out)."""
    return sum(nbytes for _, nbytes in _text_tensors(directory))


def _param_count(directory: Path) -> int:
    """Text weights in a checkpoint (the vision and audio towers are left out)."""
    return sum(params for params, _ in _text_tensors(directory))


def _is_multimodal(directory: Path) -> bool:
    """True when the checkpoint is saved from a vision-language class.

    Such a checkpoint names its weights (and a quantization ignore list) with the multimodal
    prefix, so loading it with the text-only class leaves weights uninitialised.
    """
    config = cast(dict[str, list[str]], json.loads((directory / "config.json").read_text()))
    return any(
        name.endswith("ForConditionalGeneration") for name in config.get("architectures", [])
    )


_LOOKUP_TABLE_SUFFIX = "embed_tokens_per_layer.weight"


def _lookup_tables(directory: Path) -> list[str]:
    """Module names of per-layer embedding tables (Gemma E4B: 5 GiB of a 15 GiB checkpoint).

    They are indexed, never multiplied, so they stay on the CPU and the GPU keeps the compute."""
    names: list[str] = []
    for shard in sorted(directory.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as reader:
            tensor_names = list(reader.keys())
        names += [
            n.removesuffix(".weight") for n in tensor_names if n.endswith(_LOOKUP_TABLE_SUFFIX)
        ]
    return names


def _load_device(directory: Path, device: str) -> str:
    """bitsandbytes quantizes and keeps its state on the device it loads to, so it loads there;
    every other checkpoint loads on the CPU and `_place` moves it."""
    config = cast(dict[str, object], json.loads((directory / "config.json").read_text()))
    quantization = config.get("quantization_config")
    if isinstance(quantization, dict) and quantization.get("quant_method") == "bitsandbytes":
        return device
    return "cpu"


def _place(module: torch.nn.Module, table_names: list[str], device: str) -> None:
    """Put `module` on `device` except the lookup tables, which stay on the CPU.

    The module is loaded on the CPU, so the tables never touch the card (the peak is the module
    minus its tables, which is what lets the reference and a decompressed quant share 24 GiB). ids go
    into a table on the CPU and its rows come back on `device`. Raises if a name is not a
    submodule, so a renamed table fails loudly instead of silently moving to the card."""
    tables = [module.get_submodule(name) for name in table_names]
    for table in tables:
        _ = table.to("cpu")
        _ = table.register_forward_pre_hook(_ids_to_cpu)
        _ = table.register_forward_hook(_rows_to_device(device))
    parked = {id(m) for table in tables for m in table.modules()}
    for sub in module.modules():
        if id(sub) in parked:
            continue
        for param in sub._parameters.values():  # pyright: ignore[reportPrivateUsage]
            if param is not None:
                param.data = param.data.to(device)
        for key, buffer in sub._buffers.items():  # pyright: ignore[reportPrivateUsage]
            if buffer is not None:
                sub._buffers[key] = buffer.to(device)  # pyright: ignore[reportPrivateUsage]


def _ids_to_cpu(
    _module: torch.nn.Module, args: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    return tuple(a.to("cpu") for a in args)


def _rows_to_device(device: str) -> Callable[[torch.nn.Module, object, torch.Tensor], torch.Tensor]:
    def hook(_module: torch.nn.Module, _args: object, output: torch.Tensor) -> torch.Tensor:
        return output.to(device)

    return hook


_FINITE_CHUNK_ELEMENTS = 1 << 26


def _all_finite(param: torch.Tensor) -> bool:
    """Chunked, so a 5 GiB lookup table is not copied to float32 (10 GiB) on a full card."""
    flat = param.detach().reshape(-1)
    return all(
        bool(torch.isfinite(chunk.float()).all()) for chunk in flat.split(_FINITE_CHUNK_ELEMENTS)
    )


def _require_finite_weights(module: torch.nn.Module, ref: ModelRef) -> None:
    for name, param in module.named_parameters():
        if not _all_finite(param):
            raise ConfigError(
                f"{ref.repo_id}@{ref.revision}: weight {name} is NaN or inf after load,"
                + " the checkpoint did not load into this model class"
            )


class HfModel:
    """ModelPort over transformers: loads the checkpoint at an exact commit, on one device."""

    def __init__(self, dtype: Dtype, device: str) -> None:
        self._dtype: torch.dtype = _TORCH_DTYPE[dtype]
        self._device: str = device

    def prefetch(self, refs: Sequence[ModelRef]) -> threading.Thread:
        """Download every snapshot in a background thread, so a later `load` finds it on disk.

        A failed download only logs a warning: `load` repeats it and raises the real error."""

        def fetch() -> None:
            for ref in refs:
                try:
                    _ = snapshot_download(ref.repo_id, revision=ref.revision)
                except (HfHubHTTPError, OSError) as err:
                    _LOG.warning("prefetch of %s@%s failed: %s", ref.repo_id, ref.revision, err)

        thread = threading.Thread(target=fetch, name="qeval-prefetch", daemon=True)
        thread.start()
        return thread

    def load(self, ref: ModelRef) -> LoadedModel:
        check_gated(ref.repo_id)
        directory = Path(snapshot_download(ref.repo_id, revision=ref.revision))
        size_bytes = _size_bytes(directory)
        _LOG.info(
            "load %s@%s (%d bytes) on %s", ref.repo_id, ref.revision, size_bytes, self._device
        )
        # the previous model is only unreachable, not yet freed: module graphs hold reference cycles
        _ = gc.collect()
        if self._device != "cpu":
            torch.cuda.empty_cache()
        loader = AutoModelForImageTextToText if _is_multimodal(directory) else AutoModelForCausalLM
        loaded = cast(
            torch.nn.Module,
            loader.from_pretrained(
                directory, dtype=self._dtype, device_map={"": _load_device(directory, self._device)}
            ),
        )
        _require_finite_weights(loaded, ref)
        module = loaded.eval().requires_grad_(False)
        _place(module, _lookup_tables(directory), self._device)
        if self._device != "cpu":
            torch.cuda.empty_cache()
        return LoadedModel(
            ref=ref,
            directory=directory,
            module=module,
            size_bytes=size_bytes,
            param_count=_param_count(directory),
        )

    def forward_logprobs(
        self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        ids = window.to(self._device).unsqueeze(0).repeat(batch_size, 1)
        with torch.no_grad():
            output = cast(_CausalLmOutput, model.module(input_ids=ids))
        # On the CPU, whatever the model's device: the teacher cache and the KL maths live there.
        # In position chunks: a float32 copy of the whole [window, vocab] logits is GBs on a shared GPU.
        logits = output.logits[0, :-1]
        chunks = logits.split(_LOGSOFTMAX_CHUNK_POSITIONS)
        return torch.cat([torch.log_softmax(c.float(), dim=-1).cpu() for c in chunks])
