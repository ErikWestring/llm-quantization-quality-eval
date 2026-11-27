"""Give GPU memory back between models, and measure what each stage of a run holds on the card.

The stage meter reports this process only, never the whole card (other jobs share it): the
allocator's peak (tensors, then tensors plus cached blocks) from PyTorch's own counters, and the
process's driver-side total from NVML, which adds the CUDA context and kernel workspaces."""

import gc
import logging
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager

import pynvml
import torch

from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import decoder_layer_list

__all__ = ["parked_on_host", "release_gpu_memory", "stream_decoder_layers", "vram_stage"]

_LOG = logging.getLogger(__name__)
_GIB = 1024**3


def _to_device(device: torch.device) -> Callable[[torch.nn.Module, object], None]:
    def hook(layer: torch.nn.Module, _args: object) -> None:
        _ = layer.to(device)

    return hook


def _to_cpu(layer: torch.nn.Module, _args: object, _output: object) -> None:
    _ = layer.to("cpu")


def stream_decoder_layers(module: torch.nn.Module) -> None:
    """Keep `module`'s decoder layers in host memory and move each to the GPU only while it runs.

    For a model that must stay loaded beside another (the reference during the layer views): its
    card footprint drops to the parts outside the layers (head, norms) plus one layer. The layers
    keep their Parameter objects, so a state_dict load between forwards (the layer swap) still
    lands in them. Permanent for the module's life; no-op for a model already on the CPU."""
    if all(param.device.type == "cpu" for param in module.parameters()):
        return
    layers = decoder_layer_list(module)
    device = next(layers[0].parameters()).device
    for layer in layers:
        _ = layer.to("cpu")
        _ = layer.register_forward_pre_hook(_to_device(device))
        _ = layer.register_forward_hook(_to_cpu)
    release_gpu_memory()


@contextmanager
def parked_on_host(module: torch.nn.Module) -> Generator[None]:
    """Hold a streamed `module`'s resident parts (head, embeddings, norms) in host memory for the
    block, then put every tensor back on the device it came from.

    For the reference while a quant is scored: the layer views need it later, the scoring never.
    The decoder layers are left alone (`stream_decoder_layers` already keeps them on the host).
    No-op for a model already on the CPU."""
    on_card = [t for t in _tensors(module) if t.device.type != "cpu"]
    in_layers = (
        {id(t) for layer in decoder_layer_list(module) for t in _tensors(layer)}
        if on_card
        else set()
    )
    resident = [t for t in on_card if id(t) not in in_layers]
    homes = [t.device for t in resident]
    for tensor in resident:
        tensor.data = tensor.data.to("cpu")
    release_gpu_memory()
    try:
        yield
    finally:
        for tensor, home in zip(resident, homes, strict=True):
            tensor.data = tensor.data.to(home)


def _tensors(module: torch.nn.Module) -> list[torch.Tensor]:
    return [*module.parameters(), *module.buffers()]


def _process_bytes() -> int | None:
    """This process's memory on the current CUDA device per the driver, or None if NVML cannot say
    (no NVML library, or a driver that hides per-process usage, as some containers do)."""
    uuid = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
    except pynvml.NVMLError as err:
        _LOG.warning("per-process GPU memory unavailable: %s", err)
        return None
    mine = [p.usedGpuMemory for p in processes if p.pid == os.getpid()]
    return int(mine[0]) if mine and mine[0] is not None else None


@contextmanager
def vram_stage(stage: str) -> Generator[None]:
    """Log this process's peak GPU memory over the block as one `vram` event (run.jsonl keeps it).

    Process peak = allocator peak reserved + the driver-side overhead NVML shows above the
    allocator at the end of the stage (the CUDA context does not shrink). Blocks must not nest:
    each resets PyTorch's peak counters. Never creates a CUDA context itself, and logs nothing for a
    stage that put nothing on the card (a CPU run on a machine with a GPU). `resident at start` is
    what earlier stages left allocated (a model kept loaded), so peak minus it is this stage's own."""
    start = 0
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
    yield
    if not torch.cuda.is_initialized():
        return
    torch.cuda.synchronize()
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if reserved == 0:
        return
    process = _process_bytes()
    overhead = None if process is None else process - torch.cuda.memory_reserved()
    peak = "n/a" if overhead is None else f"{(reserved + overhead) / _GIB:.2f}"
    _LOG.info(
        "vram %s: resident at start %.2f GiB, peak allocated %.2f GiB, peak reserved %.2f GiB,"
        + " process peak %s GiB",
        stage,
        start / _GIB,
        allocated / _GIB,
        reserved / _GIB,
        peak,
    )


def release_gpu_memory() -> None:
    """Collect dead models, then hand the allocator's cached blocks back to the driver."""
    _ = gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
