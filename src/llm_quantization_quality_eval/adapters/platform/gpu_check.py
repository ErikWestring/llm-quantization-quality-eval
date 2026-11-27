"""Can this machine run a recipe on its GPU? Asked once, before any model is downloaded.

The locked torch is built for CUDA 13. That needs NVIDIA driver R580 or newer and a GPU of compute
capability 7.5 or newer, the oldest architecture the wheel ships kernels for. No quant format a
shipped recipe loads raises that floor: transformers expands FP8-dynamic and GPTQ checkpoints to
dense weights, AutoRound falls back to its plain-torch kernel, and bitsandbytes 4-bit runs on any
GPU the wheel supports. Below capability 8.0, bf16 is emulated, which is slower and need not match
the committed numbers bit for bit, so that is reported but not refused."""

import os
from dataclasses import dataclass

import pynvml
import torch

from llm_quantization_quality_eval.core.platform.errors import GpuUnusable

__all__ = ["MIN_CAPABILITY", "MIN_DRIVER_MAJOR", "GpuReport", "check_gpu", "driver_major"]

MIN_DRIVER_MAJOR = 580
MIN_CAPABILITY = (7, 5)
_CUDA_MAJOR = "13"
_NATIVE_BF16_MAJOR = 8
_PROBE_SIZE = 8
_UNKNOWN_DRIVER = "unknown"
_NO_DRIVER_ERRORS = (pynvml.NVML_ERROR_LIBRARY_NOT_FOUND, pynvml.NVML_ERROR_DRIVER_NOT_LOADED)
_REINSTALL = "run `uv sync --locked` to reinstall the locked torch"
_CPU_WAY_OUT = "or run the CPU demo, `qeval demo`"


@dataclass(frozen=True)
class GpuReport:
    """The GPU a run will use, after every check passed."""

    name: str
    capability: tuple[int, int]
    driver: str
    cuda: str

    @property
    def native_bf16(self) -> bool:
        return self.capability[0] >= _NATIVE_BF16_MAJOR

    def line(self) -> str:
        major, minor = self.capability
        bf16 = "native" if self.native_bf16 else "emulated (slower; numbers may differ)"
        return (
            f"gpu: {self.name}, compute capability {major}.{minor}, driver {self.driver},"
            + f" CUDA {self.cuda}, bf16 {bf16}"
        )


def driver_major(version: str) -> int:
    """580 from '580.65.06'; refuses a string that does not start with a number."""
    head = version.strip().split(".", 1)[0]
    if not head.isdigit():
        raise GpuUnusable(f"cannot read the NVIDIA driver version {version!r}")
    return int(head)


def _nvidia_driver() -> str:
    """The driver version; "unknown" when NVML finds no driver (none installed, or a container
    without the NVML library) or no GPU. Any other NVML failure raises GpuUnusable."""
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as error:
        if error.value in _NO_DRIVER_ERRORS:
            return _UNKNOWN_DRIVER
        raise GpuUnusable(
            f"NVML could not start ({error}): check that `nvidia-smi` works"
        ) from error
    try:
        if pynvml.nvmlDeviceGetCount() == 0:
            return _UNKNOWN_DRIVER
        return pynvml.nvmlSystemGetDriverVersion()
    except pynvml.NVMLError as error:
        raise GpuUnusable(f"NVML could not read the GPU ({error}): check `nvidia-smi`") from error
    finally:
        pynvml.nvmlShutdown()


def _gpus_hidden() -> bool:
    """CUDA_VISIBLE_DEVICES set to empty or to -1 hides every GPU: a CPU run by the user's choice.

    NVML ignores the variable and still reports the driver, so this is asked first."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible is not None and (visible.strip() == "" or visible.strip().startswith("-"))


def _check_driver(driver: str) -> None:
    if driver == _UNKNOWN_DRIVER or driver_major(driver) >= MIN_DRIVER_MAJOR:
        return
    raise GpuUnusable(
        f"NVIDIA driver {driver} found; the locked torch needs CUDA 13, which needs driver"
        + f" R{MIN_DRIVER_MAJOR} or newer: upgrade the driver, {_CPU_WAY_OUT}"
    )


def _check_torch(driver: str) -> str:
    """The CUDA version torch was built for, once it is 13.x and torch can reach the GPU."""
    cuda = torch.version.cuda
    if cuda is None or not cuda.startswith(f"{_CUDA_MAJOR}."):
        built = "no CUDA (a CPU-only build)" if cuda is None else f"CUDA {cuda}"
        raise GpuUnusable(f"this torch is built for {built}, not CUDA 13: {_REINSTALL}")
    if not torch.cuda.is_available():
        raise GpuUnusable(
            f"an NVIDIA GPU and driver {driver} are present but torch cannot use them: check"
            + f" that `nvidia-smi` works, then {_REINSTALL}"
        )
    return cuda


def _check_capability(name: str, capability: tuple[int, int]) -> None:
    if capability >= MIN_CAPABILITY:
        return
    need = ".".join(map(str, MIN_CAPABILITY))
    have = ".".join(map(str, capability))
    raise GpuUnusable(
        f"{name} has compute capability {have}; CUDA 13 needs {need} or newer (Turing onwards):"
        + f" use a newer GPU, {_CPU_WAY_OUT}"
    )


def _probe() -> None:
    """One real kernel launch: a GPU that passed every check can still fail its first allocation."""
    try:
        total = torch.ones(_PROBE_SIZE, device="cuda").sum().item()
    except RuntimeError as error:
        raise GpuUnusable(f"the GPU failed a one-tensor test ({error}): {_REINSTALL}") from error
    if total != _PROBE_SIZE:
        raise GpuUnusable(f"the GPU summed {_PROBE_SIZE} ones to {total}: the install is broken")


def check_gpu() -> GpuReport | None:
    """The GPU this run will use, or None on a machine with no NVIDIA GPU (the run uses the CPU).

    Raises GpuUnusable, naming the fix, when a GPU is present but a run could not use it."""
    if _gpus_hidden():
        return None
    driver = _nvidia_driver()
    if driver == _UNKNOWN_DRIVER and not torch.cuda.is_available():
        return None
    _check_driver(driver)
    cuda = _check_torch(driver)
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    _check_capability(name, capability)
    _probe()
    return GpuReport(name=name, capability=capability, driver=driver, cuda=cuda)
