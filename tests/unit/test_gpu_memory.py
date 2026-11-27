"""The stage meter reports this process's GPU memory, never another process's or the card's; a
streamed model keeps its decoder layers in host memory and computes exactly what it did before."""

import logging
from pathlib import Path
from types import SimpleNamespace

import pynvml
import pytest
import torch
from fakes import SHA, TinyLlamaModels

from llm_quantization_quality_eval.adapters.quantize.prefix_nmse import decoder_layer_list
from llm_quantization_quality_eval.app import gpu_memory
from llm_quantization_quality_eval.app.gpu_memory import (
    held_on_host,
    on_device,
    parked_on_host,
    stream_decoder_layers,
    vram_stage,
)
from llm_quantization_quality_eval.core.schema import ModelRef

_GIB = 1024**3
_REF = ModelRef(repo_id="org/ref", revision=SHA)
_IDS = torch.tensor([[1, 5, 7, 2, 9, 3]])


def _logits(module: torch.nn.Module) -> torch.Tensor:
    with torch.no_grad():
        return module(input_ids=_IDS.to("cuda")).logits.cpu()


def test_streaming_a_cpu_model_changes_nothing() -> None:
    module = TinyLlamaModels().load(_REF).module
    stream_decoder_layers(module)
    assert all(not layer._forward_pre_hooks for layer in decoder_layer_list(module))


@pytest.mark.gpu
def test_a_streamed_model_parks_its_layers_and_computes_the_same_logits() -> None:
    module = TinyLlamaModels().load(_REF).module.to("cuda")
    before = _logits(module)
    stream_decoder_layers(module)
    layers = decoder_layer_list(module)
    assert all(p.device.type == "cpu" for p in layers.parameters())
    assert next(module.get_submodule("lm_head").parameters()).device.type == "cuda"
    assert torch.equal(_logits(module), before)
    assert all(p.device.type == "cpu" for p in layers.parameters())
    # a state_dict load between forwards (the layer swap) lands in the parked layer
    mlp = layers[0].get_submodule("mlp")
    _ = mlp.load_state_dict({k: torch.zeros_like(v) for k, v in mlp.state_dict().items()})
    assert not torch.equal(_logits(module), before)


@pytest.mark.gpu
def test_a_streamed_buffer_stays_loadable_after_an_inference_mode_forward() -> None:
    # Gemma's decoder layers carry a buffer (layer_scalar); the layer swap loads a state_dict into
    # it after the layer views ran forwards under inference_mode.
    module = TinyLlamaModels().load(_REF).module.to("cuda")
    layer = decoder_layer_list(module)[0]
    layer.register_buffer("layer_scalar", torch.ones(1, device="cuda"))
    stream_decoder_layers(module)
    with torch.inference_mode():
        _ = module(input_ids=_IDS.to("cuda"))
    state = {k: v.clone() for k, v in layer.state_dict().items()}
    _ = layer.load_state_dict(state)
    assert layer.get_buffer("layer_scalar").device.type == "cpu"


def test_parking_a_cpu_model_moves_nothing() -> None:
    module = TinyLlamaModels().load(_REF).module
    before = [t.data_ptr() for t in module.parameters()]
    with parked_on_host(module):
        assert [t.data_ptr() for t in module.parameters()] == before
    assert [t.data_ptr() for t in module.parameters()] == before


@pytest.mark.gpu
def test_parked_parts_go_home_and_a_host_table_stays_on_the_host() -> None:
    module = TinyLlamaModels().load(_REF).module.to("cuda")
    before = _logits(module)
    stream_decoder_layers(module)
    table = module.get_submodule("model.embed_tokens")
    _ = table.to("cpu")  # stands in for Gemma's per-layer lookup tables, kept on the host
    _ = table.register_forward_pre_hook(lambda _m, args: tuple(a.to("cpu") for a in args))
    _ = table.register_forward_hook(lambda _m, _a, out: out.to("cuda"))
    with parked_on_host(module):
        assert all(t.device.type == "cpu" for t in module.parameters())
        assert all(t.device.type == "cpu" for t in module.buffers())
    assert next(module.get_submodule("lm_head").parameters()).device.type == "cuda"
    assert next(table.parameters()).device.type == "cpu"
    assert torch.equal(_logits(module), before)


@pytest.mark.gpu
def test_a_held_model_waits_on_the_host_and_one_layer_visits_the_card() -> None:
    module = TinyLlamaModels().load(_REF).module.to("cuda")
    before = _logits(module)
    layer = decoder_layer_list(module)[1]
    with held_on_host(module):
        assert all(t.device.type == "cpu" for t in [*module.parameters(), *module.buffers()])
        with on_device(layer, torch.device("cuda", 0)):
            assert all(p.device.type == "cuda" for p in layer.parameters())
        assert all(p.device.type == "cpu" for p in layer.parameters())
    assert all(t.device.type == "cuda" for t in [*module.parameters(), *module.buffers()])
    assert torch.equal(_logits(module), before)


def test_host_copies_share_one_buffer_and_keep_every_value() -> None:
    tensors = [
        torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
        torch.arange(5, dtype=torch.float32),
        torch.arange(12, dtype=torch.int64).reshape(3, 4).t(),  # non-contiguous
        torch.ones(1, dtype=torch.uint8),
    ]
    copies = gpu_memory._pinned_copies(tensors, pin=False)
    storage = {c.untyped_storage().data_ptr() for c in copies}
    assert len(storage) == 1
    for tensor, copy in zip(tensors, copies, strict=True):
        assert copy.dtype == tensor.dtype
        assert copy.is_contiguous()
        assert torch.equal(copy, tensor)
        assert copy.data_ptr() % 64 == 0


def _fake_cuda(monkeypatch: pytest.MonkeyPatch, processes: list[SimpleNamespace]) -> None:
    cuda = gpu_memory.torch.cuda
    monkeypatch.setattr(cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(cuda, "max_memory_allocated", lambda: 3 * _GIB)
    monkeypatch.setattr(cuda, "max_memory_reserved", lambda: 4 * _GIB)
    monkeypatch.setattr(cuda, "memory_reserved", lambda: 2 * _GIB)
    monkeypatch.setattr(cuda, "memory_allocated", lambda: _GIB)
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
        "vram reference: resident at start 1.00 GiB, peak allocated 3.00 GiB,"
        + " peak reserved 4.00 GiB, process peak 4.50 GiB"
        in caplog.text
    )


def test_the_stage_line_carries_the_host_peak_and_split(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    _fake_cuda(monkeypatch, [])
    usage = SimpleNamespace(ru_maxrss=3 * 1024 * 1024)  # KiB, as Linux reports it
    monkeypatch.setattr(gpu_memory.resource, "getrusage", lambda _who: usage)
    status = tmp_path / "status"
    _ = status.write_text(
        "VmHWM:\t3145728 kB\nRssAnon:\t1048576 kB\nRssFile:\t524288 kB\nRssShmem:\t2097152 kB\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(gpu_memory, "_PROC_STATUS", status)
    with caplog.at_level(logging.INFO), vram_stage("quant q"):
        pass
    assert caplog.text.rstrip().endswith(
        "host RSS peak so far 3.00 GiB, host now anon 1.00, file 0.50, shmem 2.00 GiB"
    )


def test_a_status_file_without_the_rss_split_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_cuda(monkeypatch, [])
    status = tmp_path / "status"
    _ = status.write_text("VmHWM:\t1024 kB\nRssAnon:\t1024 kB\n", encoding="utf-8")
    monkeypatch.setattr(gpu_memory, "_PROC_STATUS", status)
    with pytest.raises(RuntimeError, match="RssFile"), vram_stage("quant q"):
        pass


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
