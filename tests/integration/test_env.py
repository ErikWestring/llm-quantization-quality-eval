"""capture_env records the checkout and the libraries; absent probes come back as None."""

import subprocess
from pathlib import Path

import torch

from llm_quantization_quality_eval.adapters.env import capture_env


def _git(repo: Path, *args: str) -> None:
    _ = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_clean_then_dirty_checkout(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _ = (tmp_path / "a.txt").write_text("1")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    clean = capture_env(tmp_path)
    assert clean.git_sha is not None
    assert len(clean.git_sha) == 40
    assert clean.git_dirty is False
    _ = (tmp_path / "a.txt").write_text("2")
    assert capture_env(tmp_path).git_dirty is True


def test_not_a_checkout_gives_none(tmp_path: Path) -> None:
    info = capture_env(tmp_path)
    assert info.git_sha is None
    assert info.git_dirty is None


def test_library_versions_and_gpu_follow_the_machine(tmp_path: Path) -> None:
    info = capture_env(tmp_path)
    assert info.torch.split("+")[0] == torch.__version__.split("+")[0]
    assert info.transformers
    assert (info.gpu is not None) == torch.cuda.is_available()
