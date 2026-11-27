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
_HIDDEN_DIMS = 3  # [batch, seq, hidden], what a causal LM hands its head
_TORCH_DTYPE: Final[Mapping[Dtype, torch.dtype]] = {
    Dtype.BF16: torch.bfloat16,
    Dtype.FP16: torch.float16,
    Dtype.FP32: torch.float32,
}


class _TextConfig(Protocol):
    def get_text_config(self) -> object: ...


class _CausalLm(Protocol):
    config: _TextConfig

    def get_output_embeddings(self) -> torch.nn.Module: ...


class _HeadInput:
    """Forward pre-hook on the LM head: keeps the hidden states the model's own forward hands the
    head, and lets the head project one position only, so no [batch, window, vocab] logits exist."""

    def __init__(self) -> None:
        self.hidden: torch.Tensor | None = None

    def __call__(
        self, _head: torch.nn.Module, args: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        self.hidden = args[0]
        return (args[0][:, :1], *args[1:])


def _softcap(config: _TextConfig) -> float | None:
    """Gemma's final logit soft-capping, applied after the head; None for models without it."""
    cap = cast(object, getattr(config.get_text_config(), "final_logit_softcapping", None))
    if cap is None or isinstance(cap, float | int):
        return cap
    raise ConfigError(f"final_logit_softcapping is {cap!r}, expected a number")


def _chunk_logprobs(head: torch.nn.Module, hidden: torch.Tensor, cap: float | None) -> torch.Tensor:
    """The head, soft-capping as transformers does it (same ops, same dtype), then float32
    log-softmax, for one chunk of positions."""
    logits = cast(torch.Tensor, head(hidden))
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return torch.log_softmax(logits.float(), dim=-1).cpu()


def resolve_revision(repo_id: str, revision: str | None) -> str:
    """The full commit SHA a branch, tag or SHA names today (None means the default branch)."""
    sha = HfApi().model_info(repo_id, revision=revision).sha
    if sha is None:
        raise ConfigError(f"{repo_id}@{revision}: the Hub returned no commit SHA")
    return sha


def _gated_refusal(repo_id: str, flag: object) -> str:
    """Accepting the licence does not help: the Hub flag is what is checked, not this user's access."""
    return (
        f"{repo_id} is gated on the Hub ({flag}, licence page https://huggingface.co/{repo_id}):"
        + " qeval scores only ungated repos, so anyone can rerun a result without a token"
    )


def check_gated(repo_id: str) -> None:
    """Raise GatedModel for a repo the Hub marks as gated, whether or not this user has access.

    A repo that does not exist, is private, or cannot be reached raises ConfigError naming it."""
    try:
        gated = HfApi().model_info(repo_id).gated
    except GatedRepoError as error:
        raise GatedModel(_gated_refusal(repo_id, "access refused")) from error
    except RepositoryNotFoundError as error:
        raise ConfigError(f"{repo_id}: no such repo, or it is private") from error
    except (HTTPError, OSError) as error:
        raise ConfigError(f"{repo_id}: the Hub could not be read ({error})") from error
    if gated:
        raise GatedModel(_gated_refusal(repo_id, gated))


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
        """Row 0's next-token log-probs, on the CPU (the teacher cache and the KL maths live there).

        The head runs per chunk of positions on row 0 only: the full [batch, window, vocab] logits
        are GBs on the card for a 262k vocabulary. The other rows still shape the decoder's
        kernels, which is what the A/A pair at batch size 2 measures."""
        causal_lm = cast(_CausalLm, cast(object, model.module))
        head = causal_lm.get_output_embeddings()
        capture = _HeadInput()
        handle = head.register_forward_pre_hook(capture)
        ids = window.to(self._device).unsqueeze(0).repeat(batch_size, 1)
        try:
            with torch.no_grad():
                _ = cast(object, model.module(input_ids=ids))
        finally:
            handle.remove()
        if capture.hidden is None or capture.hidden.dim() != _HIDDEN_DIMS:
            raise RuntimeError(f"{model.ref.repo_id}: the LM head never saw [batch, seq, hidden]")
        cap = _softcap(causal_lm.config)
        chunks = capture.hidden[0, :-1].split(_LOGSOFTMAX_CHUNK_POSITIONS)
        with torch.no_grad():
            return torch.cat([_chunk_logprobs(head, chunk, cap) for chunk in chunks])
