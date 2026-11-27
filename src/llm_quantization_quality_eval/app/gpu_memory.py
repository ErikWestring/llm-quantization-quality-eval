"""Give GPU memory back between models, and measure what each stage of a run holds on the card.

The stage meter reports this process only, never the whole card (other jobs share it): the
allocator's peak (tensors, then tensors plus cached blocks) from PyTorch's own counters, and the
process's driver-side total from NVML, which adds the CUDA context and kernel workspaces."""

import gc
import logging
import os
import resource
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pynvml
import torch

from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import decoder_layer_list

__all__ = [
    "held_on_host",
    "on_device",
    "parked_on_host",
    "release_gpu_memory",
    "stream_decoder_layers",
    "vram_stage",
]

_LOG = logging.getLogger(__name__)
_GIB = 1024**3


class _HostMaster:
    """One layer's tensors held in pinned host memory; a device copy exists only during its forward.

    The forward never changes the weights, so nothing is copied back: the device copy is dropped
    and each tensor points at its host master again. Pinned memory lets the upload run at full
    PCIe speed, asynchronously on the current stream. The masters are views into one pinned
    buffer per layer: PyTorch rounds every pinned allocation up to a power of two, which cost a
    third more host RAM when each tensor was pinned on its own."""

    def __init__(self, layer: torch.nn.Module, device: torch.device) -> None:
        self._device: torch.device = device
        self._tensors: list[torch.Tensor] = _tensors(layer)
        self._masters: list[torch.Tensor] = _pinned_copies(self._tensors)
        self.to_host(layer, (), None)

    def to_device(self, _layer: torch.nn.Module, _args: object) -> None:
        for tensor, master in zip(self._tensors, self._masters, strict=True):
            tensor.data = master.to(self._device, non_blocking=True)

    def to_host(self, _layer: torch.nn.Module, _args: object, _output: object) -> None:
        for tensor, master in zip(self._tensors, self._masters, strict=True):
            tensor.data = master


_PIN_ALIGN_BYTES = 64


def _pinned_copies(tensors: list[torch.Tensor], pin: bool = True) -> list[torch.Tensor]:
    """Contiguous host copies of `tensors`, each a view into one shared (pinned) buffer."""
    offsets: list[int] = []
    total = 0
    for tensor in tensors:
        offsets.append(total)
        nbytes = tensor.numel() * tensor.element_size()
        total += -(-nbytes // _PIN_ALIGN_BYTES) * _PIN_ALIGN_BYTES
    buffer = torch.empty(total, dtype=torch.uint8, pin_memory=pin)
    copies: list[torch.Tensor] = []
    for tensor, offset in zip(tensors, offsets, strict=True):
        nbytes = tensor.numel() * tensor.element_size()
        view = buffer[offset : offset + nbytes].view(tensor.dtype).view(tensor.shape)
        _ = view.copy_(tensor.data)
        copies.append(view)
    return copies


def stream_decoder_layers(module: torch.nn.Module) -> None:
    """Keep `module`'s decoder layers in host memory and upload each to the GPU only while it runs.

    For a model that must stay loaded beside another (the reference during the layer views): its
    card footprint drops to the parts outside the layers (head, norms) plus one layer. The layers
    keep their Parameter objects, and between forwards those hold the host masters, so a
    state_dict load there (the layer swap) lands in what the next forward uploads. Permanent for
    the module's life; no-op for a model already on the CPU."""
    if all(param.device.type == "cpu" for param in module.parameters()):
        return
    layers = decoder_layer_list(module)
    device = next(layers[0].parameters()).device
    for layer in layers:
        master = _HostMaster(layer, device)
        _ = layer.register_forward_pre_hook(master.to_device)
        _ = layer.register_forward_hook(master.to_host)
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
    with _moved(resident, torch.device("cpu")):
        release_gpu_memory()
        yield


@contextmanager
def held_on_host(module: torch.nn.Module) -> Generator[None]:
    """Hold every tensor of `module` on the card in host memory for the block, then put each back.

    For a build that is only read one decoder layer at a time (the layer swap): `on_device` brings
    that one layer up while it is read. No-op for a model already on the CPU."""
    with _moved([t for t in _tensors(module) if t.device.type != "cpu"], torch.device("cpu")):
        release_gpu_memory()
        yield


@contextmanager
def on_device(module: torch.nn.Module, device: torch.device) -> Generator[None]:
    """`module`'s tensors on `device` for the block, each back where it was after."""
    with _moved([t for t in _tensors(module) if t.device != device], device):
        yield


@contextmanager
def _moved(tensors: list[torch.Tensor], device: torch.device) -> Generator[None]:
    homes = [t.device for t in tensors]
    for tensor in tensors:
        tensor.data = tensor.data.to(device)
    try:
        yield
    finally:
        for tensor, home in zip(tensors, homes, strict=True):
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
        + " process peak %s GiB, host RSS peak so far %.2f GiB, host now %s",
        stage,
        start / _GIB,
        allocated / _GIB,
        reserved / _GIB,
        peak,
        _host_peak_bytes() / _GIB,
        _host_split(),
    )


_PROC_STATUS = Path("/proc/self/status")
_RSS_PARTS = {"RssAnon": "anon", "RssFile": "file", "RssShmem": "shmem"}


def _host_split() -> str:
    """This process's resident host memory now, split the way the kernel counts it: anon (heap,
    tensors), file (mmapped checkpoints, reclaimable) and shmem (pinned CUDA host buffers)."""
    kib: dict[str, int] = {}
    for line in _PROC_STATUS.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(":")
        if key in _RSS_PARTS:
            kib[_RSS_PARTS[key]] = int(value.split()[0])
    if len(kib) != len(_RSS_PARTS):
        raise RuntimeError(f"{_PROC_STATUS} lacks {sorted(set(_RSS_PARTS) - set(kib))}")
    return (
        ", ".join(f"{part} {kib[part] * 1024 / _GIB:.2f}" for part in _RSS_PARTS.values()) + " GiB"
    )


def _host_peak_bytes() -> int:
    """This process's peak resident host memory since it started (Linux reports it in KiB).

    Monotonic over the run, so the stage that raised it is the first whose value is the highest."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def release_gpu_memory() -> None:
    """Collect dead models, then hand the allocator's cached blocks back to the driver."""
    _ = gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
