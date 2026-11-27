"""Environment capture: code revision, library versions, GPU and driver of one run."""

import logging
import platform
import shutil
import subprocess  # nosec B404 - fixed argv, no shell
from importlib.metadata import version
from pathlib import Path

import torch

from llm_quantization_quality_eval.core.schema import EnvInfo

__all__ = ["capture_env"]

_LOG = logging.getLogger(__name__)
_PROBE_TIMEOUT_S = 30


def _run(argv: list[str], cwd: Path | None = None) -> str | None:
    """stdout of a fixed-argv tool, or None when it is missing or exits non-zero."""
    if shutil.which(argv[0]) is None:
        return None
    try:
        done = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, check=False, timeout=_PROBE_TIMEOUT_S
        )
    except (subprocess.TimeoutExpired, OSError) as err:
        _LOG.warning("%s could not be probed: %s", argv[0], err)
        return None
    if done.returncode != 0:
        _LOG.info("%s exited %d: %s", argv[0], done.returncode, done.stderr.strip())
        return None
    return done.stdout.strip()


def _qeval_checkout() -> Path | None:
    """The git checkout this package runs from, or None for an install outside one.

    A wheel inside some other project's venv sits in that project's tree, so the checkout only
    counts when the package is its own `src/<package>` directory."""
    package = Path(__file__).resolve().parents[1]
    top = _run(["git", "rev-parse", "--show-toplevel"], cwd=package)
    if top is None or Path(top).resolve() / "src" / package.name != package:
        return None
    return Path(top)


def _git_state(repo: Path | None) -> tuple[str | None, bool | None]:
    if repo is None:
        return None, None
    sha = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    if sha is None:
        return None, None
    # untracked files (results/, logs) are not the code; only edits to tracked files make it dirty
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo)
    return sha, bool(status)


def _gpu() -> tuple[str | None, str | None]:
    if not torch.cuda.is_available():
        return None, None
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return torch.cuda.get_device_name(0), (driver.splitlines()[0] if driver else None)


def capture_env(repo: Path | None = None) -> EnvInfo:
    """Probe the checkout at `repo` (default: qeval's own checkout), libraries, GPU, driver."""
    git_sha, git_dirty = _git_state(_qeval_checkout() if repo is None else repo)
    gpu, driver = _gpu()
    return EnvInfo(
        git_sha=git_sha,
        git_dirty=git_dirty,
        python=platform.python_version(),
        torch=version("torch"),
        transformers=version("transformers"),
        cuda=torch.version.cuda,
        gpu=gpu,
        driver=driver,
    )
