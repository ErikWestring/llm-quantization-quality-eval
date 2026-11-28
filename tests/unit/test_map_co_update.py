"""scripts/check_map_co_update.py: a new src module needs the architecture page and module view updated."""

import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_map_co_update.py"


def _git(repo: Path, *args: str) -> None:
    _ = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@users.noreply.github.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    for name in ("src/a.py", "docs/architecture.md", "docs/arch_module_view.txt"):
        _ = (tmp_path / name).write_text("x\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path


def _run(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=repo, capture_output=True, text=True, check=False
    )


def test_a_new_module_without_the_map_fails(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _ = (repo / "src" / "b.py").write_text("y\n", encoding="utf-8")
    result = _run(repo)
    assert result.returncode == 1
    assert "docs/architecture.md" in result.stderr


def test_a_new_module_with_the_map_updated_passes(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _ = (repo / "src" / "b.py").write_text("y\n", encoding="utf-8")
    _ = (repo / "docs" / "architecture.md").write_text("changed\n", encoding="utf-8")
    _ = (repo / "docs" / "arch_module_view.txt").write_text("changed\n", encoding="utf-8")
    assert _run(repo).returncode == 0


def test_an_edit_inside_an_existing_module_passes(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    _ = (repo / "src" / "a.py").write_text("changed\n", encoding="utf-8")
    assert _run(repo).returncode == 0
