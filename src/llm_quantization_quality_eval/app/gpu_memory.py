"""Give GPU memory back between models, and measure what each stage of a run holds on the card.

The stage meter reports this process only, never the whole card (other jobs share it): the
allocator's peak (tensors, then tensors plus cached blocks) from PyTorch's own counters, and the
process's driver-side total from NVML, which adds the CUDA context and kernel workspaces."""

import gc
import logging
import os
from collections.abc import Generator
from contextlib import contextmanager

import pynvml
import torch

__all__ = ["release_gpu_memory", "vram_stage"]

_LOG = logging.getLogger(__name__)
_GIB = 1024**3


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
    stage that put nothing on the card (a CPU run on a machine with a GPU)."""
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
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
        "vram %s: peak allocated %.2f GiB, peak reserved %.2f GiB, process peak %s GiB",
        stage,
        allocated / _GIB,
        reserved / _GIB,
        peak,
    )


def release_gpu_memory() -> None:
    """Collect dead models, then hand the allocator's cached blocks back to the driver."""
    _ = gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
