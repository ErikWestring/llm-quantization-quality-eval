"""Unit tests for adapters.platform.gpu_check: driver, torch build, capability, probe; all faked."""

from dataclasses import dataclass

import pynvml
import pytest
import torch

from llm_quantization_quality_eval.adapters.platform import gpu_check
from llm_quantization_quality_eval.adapters.platform.gpu_check import check_gpu, driver_major
from llm_quantization_quality_eval.core.platform.errors import GpuUnusable

_REAL_ONES = torch.ones


@dataclass
class _Machine:
    """What NVML and torch report; None for `driver` means NVML finds no NVIDIA driver."""

    driver: str | None = "595.58.03"
    gpus: int = 1
    cuda_build: str | None = "13.0"
    cuda_usable: bool = True
    capability: tuple[int, int] = (8, 9)
    probe_error: str | None = None


def _install(monkeypatch: pytest.MonkeyPatch, machine: _Machine) -> None:
    def _init() -> None:
        if machine.driver is None:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND)

    def _ones(size: int, device: str) -> torch.Tensor:
        assert device == "cuda"
        if machine.probe_error is not None:
            raise RuntimeError(machine.probe_error)
        return _REAL_ONES(size)

    monkeypatch.setattr(gpu_check.pynvml, "nvmlInit", _init)
    monkeypatch.setattr(gpu_check.pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(gpu_check.pynvml, "nvmlDeviceGetCount", lambda: machine.gpus)
    monkeypatch.setattr(gpu_check.pynvml, "nvmlSystemGetDriverVersion", lambda: machine.driver)
    monkeypatch.setattr(gpu_check.torch.version, "cuda", machine.cuda_build)
    monkeypatch.setattr(gpu_check.torch.cuda, "is_available", lambda: machine.cuda_usable)
    monkeypatch.setattr(gpu_check.torch.cuda, "get_device_name", lambda _i: "Test GPU")
    monkeypatch.setattr(
        gpu_check.torch.cuda, "get_device_capability", lambda _i: machine.capability
    )
    monkeypatch.setattr(gpu_check.torch, "ones", _ones)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


@pytest.mark.parametrize("visible", ["", " ", "-1", "-1,0"])
def test_hiding_every_gpu_means_the_cpu_by_choice(
    monkeypatch: pytest.MonkeyPatch, visible: str
) -> None:
    _install(monkeypatch, _Machine(cuda_usable=False))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert check_gpu() is None


def test_naming_a_gpu_still_checks_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Machine(cuda_usable=False))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(GpuUnusable, match="present but torch cannot use them"):
        _ = check_gpu()


@pytest.mark.parametrize("driver", ["580.65.06", "595.58.03"])
def test_a_supported_driver_and_gpu_pass(monkeypatch: pytest.MonkeyPatch, driver: str) -> None:
    _install(monkeypatch, _Machine(driver=driver))
    gpu = check_gpu()
    assert gpu is not None
    assert gpu.native_bf16
    assert gpu.line() == (
        f"gpu: Test GPU, compute capability 8.9, driver {driver}, CUDA 13.0, bf16 native"
    )


def test_a_driver_older_than_r580_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Machine(driver="575.51.03"))
    with pytest.raises(GpuUnusable, match=r"driver 575\.51\.03 found.*R580 or newer.*qeval demo"):
        _ = check_gpu()


@pytest.mark.parametrize(
    "machine", [_Machine(driver=None, cuda_usable=False), _Machine(gpus=0, cuda_usable=False)]
)
def test_no_nvidia_gpu_means_the_cpu(monkeypatch: pytest.MonkeyPatch, machine: _Machine) -> None:
    _install(monkeypatch, machine)
    assert check_gpu() is None


def test_a_gpu_torch_sees_without_nvml_skips_only_the_driver_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _Machine(driver=None))
    gpu = check_gpu()
    assert gpu is not None
    assert gpu.driver == "unknown"


@pytest.mark.parametrize("version", ["", "abc", "R580"])
def test_an_unreadable_driver_version_is_refused(version: str) -> None:
    with pytest.raises(GpuUnusable, match="cannot read the NVIDIA driver version"):
        _ = driver_major(version)


@pytest.mark.parametrize(
    ("build", "named"), [(None, "no CUDA \\(a CPU-only build\\)"), ("12.8", "CUDA 12.8")]
)
def test_a_torch_not_built_for_cuda_13_is_refused(
    monkeypatch: pytest.MonkeyPatch, build: str | None, named: str
) -> None:
    _install(monkeypatch, _Machine(cuda_build=build))
    with pytest.raises(GpuUnusable, match=f"built for {named}, not CUDA 13.*uv sync --locked"):
        _ = check_gpu()


def test_a_driver_torch_cannot_use_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Machine(cuda_usable=False))
    with pytest.raises(GpuUnusable, match="present but torch cannot use them"):
        _ = check_gpu()


def test_a_gpu_older_than_turing_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Machine(capability=(7, 0)))
    with pytest.raises(GpuUnusable, match=r"Test GPU has compute capability 7\.0.*needs 7\.5"):
        _ = check_gpu()


def test_turing_passes_with_bf16_emulated(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Machine(capability=(7, 5)))
    gpu = check_gpu()
    assert gpu is not None
    assert not gpu.native_bf16
    assert gpu.line().endswith("bf16 emulated (slower; numbers may differ)")


def test_a_gpu_that_fails_its_first_kernel_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Machine(probe_error="CUDA error: no kernel image is available"))
    with pytest.raises(GpuUnusable, match=r"failed a one-tensor test.*no kernel image"):
        _ = check_gpu()


def test_a_probe_with_a_wrong_sum_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Machine())
    monkeypatch.setattr(gpu_check.torch, "ones", lambda size, device: torch.zeros(size))
    with pytest.raises(GpuUnusable, match="summed 8 ones to 0"):
        _ = check_gpu()


def test_an_nvml_error_after_init_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Machine(cuda_usable=False))

    def _count() -> int:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_UNKNOWN)

    monkeypatch.setattr(gpu_check.pynvml, "nvmlDeviceGetCount", _count)
    with pytest.raises(GpuUnusable, match="NVML could not read the GPU"):
        _ = check_gpu()


def test_an_nvml_start_failure_other_than_no_driver_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _Machine())

    def _init() -> None:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_NO_PERMISSION)

    monkeypatch.setattr(gpu_check.pynvml, "nvmlInit", _init)
    with pytest.raises(GpuUnusable, match="NVML could not start"):
        _ = check_gpu()


@pytest.mark.gpu
def test_this_machines_gpu_passes() -> None:
    gpu = check_gpu()
    assert gpu is not None
    assert gpu.line().startswith("gpu: ")
