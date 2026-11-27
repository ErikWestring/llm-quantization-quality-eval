"""The stage meter reports this process's GPU memory, never another process's or the card's."""

import logging
from types import SimpleNamespace

import pynvml
import pytest

from llm_quantization_quality_eval.app import gpu_memory
from llm_quantization_quality_eval.app.gpu_memory import vram_stage

_GIB = 1024**3


def _fake_cuda(monkeypatch: pytest.MonkeyPatch, processes: list[SimpleNamespace]) -> None:
    cuda = gpu_memory.torch.cuda
    monkeypatch.setattr(cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(cuda, "max_memory_allocated", lambda: 3 * _GIB)
    monkeypatch.setattr(cuda, "max_memory_reserved", lambda: 4 * _GIB)
    monkeypatch.setattr(cuda, "memory_reserved", lambda: 2 * _GIB)
    monkeypatch.setattr(cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cuda, "get_device_properties", lambda _i: SimpleNamespace(uuid="abc"))
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByUUID", lambda uuid: uuid)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetComputeRunningProcesses", lambda _h: processes)


def test_the_process_peak_adds_only_this_process_driver_overhead(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    mine = SimpleNamespace(pid=gpu_memory.os.getpid(), usedGpuMemory=2 * _GIB + _GIB // 2)
    other = SimpleNamespace(pid=-1, usedGpuMemory=20 * _GIB)
    _fake_cuda(monkeypatch, [other, mine])
    with caplog.at_level(logging.INFO), vram_stage("reference"):
        pass
    # peak reserved 4 GiB + (2.5 GiB process - 2 GiB reserved now) = 4.5 GiB; the other 20 GiB ignored
    assert (
        "vram reference: peak allocated 3.00 GiB, peak reserved 4.00 GiB, process peak 4.50 GiB"
        in caplog.text
    )


def test_hidden_per_process_usage_reports_n_a_and_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _fake_cuda(monkeypatch, [SimpleNamespace(pid=gpu_memory.os.getpid(), usedGpuMemory=None)])
    with caplog.at_level(logging.INFO), vram_stage("quant q4"):
        pass
    assert "process peak n/a GiB" in caplog.text


def test_an_nvml_failure_degrades_to_n_a(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _fake_cuda(monkeypatch, [])

    def broken() -> None:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND)

    monkeypatch.setattr(pynvml, "nvmlInit", broken)
    with caplog.at_level(logging.INFO), vram_stage("layers q4"):
        pass
    assert "per-process GPU memory unavailable" in caplog.text
    assert "process peak n/a GiB" in caplog.text


def test_a_stage_without_cuda_never_creates_a_context(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def no_context() -> None:
        raise AssertionError("must not initialise CUDA")

    monkeypatch.setattr(gpu_memory.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(gpu_memory.torch.cuda, "synchronize", no_context)
    with caplog.at_level(logging.INFO), vram_stage("reference"):
        pass
    assert "vram" not in caplog.text


def test_a_stage_that_held_nothing_on_the_card_logs_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _fake_cuda(monkeypatch, [])
    monkeypatch.setattr(gpu_memory.torch.cuda, "max_memory_reserved", lambda: 0)
    with caplog.at_level(logging.INFO), vram_stage("quant q4"):
        pass
    assert "vram" not in caplog.text
