"""The resource preflight: disk for the downloads, GPU memory and RAM against a recipe's measured peaks."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import httpx
import pytest
from fakes import SHA, make_config
from huggingface_hub.errors import HfHubHTTPError

from llm_quantization_quality_eval.adapters.platform import resources
from llm_quantization_quality_eval.adapters.platform.resources import (
    GIB,
    RoomLine,
    available_ram_bytes,
    check_room,
    download_bytes,
)
from llm_quantization_quality_eval.app import wiring
from llm_quantization_quality_eval.core.platform.errors import ResourceShortfall
from llm_quantization_quality_eval.core.schema import (
    DEMO_INT4_REPO,
    HardwareNeed,
    ModelRef,
    QuantSpec,
)

_REF = ModelRef(repo_id="org/model", revision="a" * 40)
_NEED = HardwareNeed(vram_gib=12.0, ram_gib=20.0)


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


@dataclass(frozen=True)
class _Sibling:
    rfilename: str
    size: int | None


@dataclass(frozen=True)
class _Info:
    siblings: list[_Sibling]


def _fake_hub(monkeypatch: pytest.MonkeyPatch, siblings: list[_Sibling], cached: set[str]) -> None:
    class _Api:
        def model_info(self, repo_id: str, *, revision: str, files_metadata: bool) -> _Info:
            assert (repo_id, revision, files_metadata) == (_REF.repo_id, _REF.revision, True)
            return _Info(siblings)

    def from_cache(repo_id: str, filename: str, revision: str) -> str | None:
        return f"/hub/{filename}" if filename in cached else None

    monkeypatch.setattr(resources, "HfApi", _Api)
    monkeypatch.setattr(resources, "try_to_load_from_cache", from_cache)
    monkeypatch.setattr(resources.constants, "HF_HUB_OFFLINE", False)


def _machine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    disk_free: float = 500 * GIB,
    vram: tuple[float, float] = (24 * GIB, 24 * GIB),
    ram: float = 64 * GIB,
    download: int = 0,
) -> None:
    monkeypatch.setattr(resources, "download_bytes", lambda _refs: download)
    monkeypatch.setattr(resources.shutil, "disk_usage", lambda _p: _Usage(0, 0, int(disk_free)))
    monkeypatch.setattr(resources.torch.cuda, "mem_get_info", lambda: (int(vram[0]), int(vram[1])))
    monkeypatch.setattr(resources, "available_ram_bytes", lambda: int(ram))


def test_ram_is_mem_available_in_bytes(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    _ = meminfo.write_text("MemTotal: 100 kB\nMemAvailable:   2048 kB\n", encoding="utf-8")
    assert available_ram_bytes(meminfo) == 2048 * 1024


def test_ram_without_mem_available_or_file_raises(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    _ = meminfo.write_text("MemTotal: 100 kB\n", encoding="utf-8")
    with pytest.raises(ResourceShortfall, match="no MemAvailable"):
        _ = available_ram_bytes(meminfo)
    with pytest.raises(ResourceShortfall, match="cannot read free RAM"):
        _ = available_ram_bytes(tmp_path / "absent")


def test_download_counts_only_files_missing_from_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_hub(monkeypatch, [_Sibling("a.safetensors", 300), _Sibling("b.json", 7)], {"b.json"})
    assert download_bytes([_REF, _REF]) == 600


def test_offline_downloads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_hub(monkeypatch, [_Sibling("a.safetensors", 300)], set())
    monkeypatch.setattr(resources.constants, "HF_HUB_OFFLINE", True)
    assert download_bytes([_REF]) == 0


def test_download_without_sizes_or_hub_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_hub(monkeypatch, [_Sibling("a.safetensors", None)], set())
    with pytest.raises(ResourceShortfall, match=r"no size for org/model/a\.safetensors"):
        _ = download_bytes([_REF])

    class _Down:
        def model_info(self, repo_id: str, *, revision: str, files_metadata: bool) -> _Info:
            request = httpx.Request("GET", "https://huggingface.co")
            raise HfHubHTTPError("503", response=httpx.Response(503, request=request))

    monkeypatch.setattr(resources, "HfApi", _Down)
    with pytest.raises(ResourceShortfall, match="cannot read the file sizes of org/model"):
        _ = download_bytes([_REF])


def test_download_with_the_network_down_raises_a_shortfall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Offline:
        def model_info(self, repo_id: str, *, revision: str, files_metadata: bool) -> _Info:
            raise httpx.ConnectError("name resolution failed")

    monkeypatch.setattr(resources, "HfApi", _Offline)
    with pytest.raises(ResourceShortfall, match="cannot read the file sizes of org/model"):
        _ = download_bytes([_REF])


def test_room_enough_gives_three_plain_lines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _machine(monkeypatch, download=8 * GIB)
    lines = check_room(_NEED, [_REF], "cuda", tmp_path / "not-yet" / "hub")
    assert [line.text.split(":")[0] for line in lines] == ["disk", "vram", "ram"]
    assert not any(line.short for line in lines)
    assert "8.0 GiB to download" in lines[0].text


def test_no_declared_need_checks_only_the_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _machine(monkeypatch)
    assert [line.text.split(":")[0] for line in check_room(None, [_REF], "cpu", tmp_path)] == [
        "disk"
    ]


def test_disk_shortfall_refuses_and_names_the_gap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _machine(monkeypatch, disk_free=5 * GIB, download=8 * GIB)
    with pytest.raises(ResourceShortfall, match=r"3\.0 GiB short.*HF_HUB_CACHE"):
        _ = check_room(None, [_REF], "cpu", tmp_path)


def test_small_card_refuses_and_names_the_gap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _machine(monkeypatch, vram=(8 * GIB, 8 * GIB))
    with pytest.raises(ResourceShortfall, match=r"8\.0 GiB in total.*4\.0 GiB short"):
        _ = check_room(_NEED, [_REF], "cuda", tmp_path)


def test_dry_run_reports_every_fatal_shortfall_instead_of_refusing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _machine(monkeypatch, disk_free=5 * GIB, download=8 * GIB, vram=(8 * GIB, 8 * GIB))
    disk, vram, _ = check_room(_NEED, [_REF], "cuda", tmp_path, refuse=False)
    assert disk.fatal
    assert "3.0 GiB short" in disk.text
    assert vram.fatal
    assert "4.0 GiB short" in vram.text
    with pytest.raises(ResourceShortfall, match=r"disk: .*; vram: "):
        _ = check_room(_NEED, [_REF], "cuda", tmp_path)


def test_busy_card_and_low_ram_only_warn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _machine(monkeypatch, vram=(2 * GIB, 24 * GIB), ram=15 * GIB)
    _, vram, ram = check_room(_NEED, [_REF], "cuda", tmp_path)
    assert vram.short
    assert "10.0 GiB short now" in vram.text
    assert ram.short
    assert "5.0 GiB short" in ram.text


def test_cpu_run_reports_the_gpu_need_without_asking_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _machine(monkeypatch)
    monkeypatch.setattr(resources.torch.cuda, "mem_get_info", lambda: pytest.fail("asked CUDA"))
    _, vram, _ = check_room(_NEED, [_REF], "cpu", tmp_path)
    assert "this run uses the CPU" in vram.text


def test_wiring_logs_the_short_lines_and_returns_every_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = make_config(("q-small",)).model_copy(update={"hardware": _NEED})
    seen: list[tuple[HardwareNeed | None, int, str, bool]] = []

    def room(
        need: HardwareNeed | None, refs: list[ModelRef], device: str, *, refuse: bool
    ) -> list[RoomLine]:
        seen.append((need, len(refs), device, refuse))
        return [
            RoomLine("disk: full", fatal=True),
            RoomLine("vram: ok"),
            RoomLine("ram: tight", short=True),
        ]

    monkeypatch.setattr(wiring, "check_gpu", lambda: None)
    monkeypatch.setattr(wiring, "check_room", room)
    with caplog.at_level(logging.WARNING):
        assert wiring.check_resources(config, dry_run=True) == [
            "disk: full",
            "vram: ok",
            "ram: tight",
        ]
    _ = wiring.check_resources(config)
    assert seen == [(_NEED, 2, "cpu", False), (_NEED, 2, "cpu", True)]
    assert [r.getMessage() for r in caplog.records][:2] == [
        f"{config.name}: disk: full",
        f"{config.name}: ram: tight",
    ]


def test_the_demo_quant_is_not_sized_on_the_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    demo = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    config = make_config(("q-small",)).model_copy(update={"quants": (demo,)})
    sized: list[list[str]] = []

    def room(
        _need: HardwareNeed | None, refs: list[ModelRef], _device: str, *, refuse: bool
    ) -> list[RoomLine]:
        sized.append([ref.repo_id for ref in refs])
        return []

    monkeypatch.setattr(wiring, "check_gpu", lambda: None)
    monkeypatch.setattr(wiring, "check_room", room)
    _ = wiring.check_resources(config, dry_run=True)
    assert sized == [[config.reference.repo_id]]
