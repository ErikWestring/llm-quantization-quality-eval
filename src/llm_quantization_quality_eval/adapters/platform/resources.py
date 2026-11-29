"""Does this machine have the room a recipe measured? Asked once, before any model is downloaded.

A recipe's `[hardware]` table holds the peak GPU memory and host RAM of a real run. Two shortfalls
refuse the run (a dry run only reports them), because it could never finish: a card whose total
memory is below the need, and a disk without room for the snapshots still to download. Two only warn: free GPU memory below the need
(a shared card frees up as other jobs end, and the run waits for it on out-of-memory) and available
RAM below the measured peak (part of that peak is page cache the kernel can reclaim)."""

import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import torch
from huggingface_hub import HfApi, constants, try_to_load_from_cache
from huggingface_hub.errors import HfHubHTTPError

from llm_quantization_quality_eval.core.platform.errors import ResourceShortfall
from llm_quantization_quality_eval.core.schema import HardwareNeed, ModelRef

__all__ = ["GIB", "RoomLine", "available_ram_bytes", "check_room", "download_bytes"]

GIB = 1024**3
_MEMINFO = Path("/proc/meminfo")
_CPU_WAY_OUT = "or run the CPU demo, `qeval demo`"


@dataclass(frozen=True)
class RoomLine:
    """One resource as a dry run prints it: `short` marks a shortfall that only warns, `fatal` one
    that stops a real run."""

    text: str
    short: bool = False
    fatal: bool = False


def _gib(n_bytes: float) -> str:
    return f"{n_bytes / GIB:.1f} GiB"


def available_ram_bytes(meminfo: Path = _MEMINFO) -> int:
    """MemAvailable from /proc/meminfo: free RAM plus the cache the kernel can hand back."""
    try:
        text = meminfo.read_text(encoding="utf-8")
    except OSError as error:
        raise ResourceShortfall(f"cannot read free RAM from {meminfo} ({error})") from error
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key == "MemAvailable":
            return int(rest.split()[0]) * 1024
    raise ResourceShortfall(f"{meminfo} has no MemAvailable line: cannot check free RAM")


def _missing_bytes(ref: ModelRef) -> int:
    try:
        info = HfApi().model_info(ref.repo_id, revision=ref.revision, files_metadata=True)
    except (HfHubHTTPError, httpx.HTTPError) as error:
        raise ResourceShortfall(
            f"cannot read the file sizes of {ref.repo_id}@{ref.revision} from the Hub ({error})"
        ) from error
    missing = 0
    for sibling in info.siblings or []:
        if sibling.size is None:
            raise ResourceShortfall(f"the Hub lists no size for {ref.repo_id}/{sibling.rfilename}")
        cached = try_to_load_from_cache(ref.repo_id, sibling.rfilename, revision=ref.revision)
        if not isinstance(cached, str):
            missing += sibling.size
    return missing


def download_bytes(refs: Sequence[ModelRef]) -> int:
    """Bytes the run still downloads into the Hub cache: every file of a snapshot not yet cached.

    Offline (HF_HUB_OFFLINE) nothing is downloaded, so nothing is asked of the Hub."""
    if constants.HF_HUB_OFFLINE:
        return 0
    return sum(_missing_bytes(ref) for ref in refs)


def _existing(path: Path) -> Path:
    """The nearest existing folder: disk_usage needs one, and the cache may not exist yet."""
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    raise ResourceShortfall(f"no folder of {path} exists: cannot check its free disk")


def _check_disk(download: int, hub_cache: Path) -> RoomLine:
    free = shutil.disk_usage(_existing(hub_cache)).free
    if free < download:
        return RoomLine(
            f"disk: the Hub cache {hub_cache} has {_gib(free)} free; this run downloads"
            + f" {_gib(download)}, {_gib(download - free)} short: free disk there, or point"
            + " HF_HUB_CACHE at a disk with room",
            fatal=True,
        )
    return RoomLine(f"disk: {_gib(download)} to download into {hub_cache}, {_gib(free)} free")


def _check_vram(need_gib: float, device: str) -> RoomLine:
    if device != "cuda":
        return RoomLine(
            f"vram: the recipe measured {need_gib:.1f} GiB on a GPU; this run uses the CPU"
        )
    free, total = torch.cuda.mem_get_info()
    need = need_gib * GIB
    if total < need:
        return RoomLine(
            f"vram: the GPU has {_gib(total)} in total; this recipe peaked at {need_gib:.1f} GiB,"
            + f" {_gib(need - total)} short: use a GPU with more memory, {_CPU_WAY_OUT}",
            fatal=True,
        )
    line = f"vram: {_gib(free)} free of {_gib(total)}, the recipe peaked at {need_gib:.1f} GiB"
    if free >= need:
        return RoomLine(line)
    return RoomLine(
        f"{line}; {_gib(need - free)} short now: other processes hold the card, and the run"
        + " waits for them when it runs out of memory",
        short=True,
    )


def _check_ram(need_gib: float, available: int) -> RoomLine:
    need = need_gib * GIB
    line = f"ram: {_gib(available)} available, the recipe peaked at {need_gib:.1f} GiB"
    if available >= need:
        return RoomLine(line)
    return RoomLine(
        f"{line}; {_gib(need - available)} short: close other programs, or the run may swap or"
        + " be killed",
        short=True,
    )


def check_room(
    need: HardwareNeed | None,
    refs: Sequence[ModelRef],
    device: str,
    hub_cache: Path | None = None,
    refuse: bool = True,
) -> list[RoomLine]:
    """Disk always; GPU memory and RAM against the recipe's measured need when it declares one.

    With `refuse`, a shortfall the run cannot outwait raises ResourceShortfall; without it (a dry
    run) that shortfall comes back as a `fatal` line next to the others."""
    if hub_cache is None:
        hub_cache = Path(constants.HF_HUB_CACHE)
    lines = [_check_disk(download_bytes(refs), hub_cache)]
    if need is not None:
        lines += [
            _check_vram(need.vram_gib, device),
            _check_ram(need.ram_gib, available_ram_bytes()),
        ]
    fatal = [line.text for line in lines if line.fatal]
    if refuse and fatal:
        raise ResourceShortfall("; ".join(fatal))
    return lines
