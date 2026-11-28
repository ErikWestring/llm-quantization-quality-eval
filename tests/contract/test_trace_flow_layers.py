"""Import contracts: the real tree lints clean, a planted violation fails."""

import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LINT_IMPORTS = shutil.which("lint-imports")
_PLANT_CONFIG = """[importlinter]
root_package = plantpkg

[importlinter:contract:layers]
name = layers
type = layers
layers =
    plantpkg.adapters
    plantpkg.core
"""


def _env(cwd: Path) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": os.pathsep.join([str(cwd / "src"), str(cwd)])}


def _lint(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    assert LINT_IMPORTS is not None, "lint-imports is not installed"
    return subprocess.run(
        [LINT_IMPORTS, *args],
        cwd=cwd,
        env=_env(cwd),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def test_real_tree_passes_lint_imports() -> None:
    done = _lint(REPO_ROOT)
    assert done.returncode == 0, done.stdout[-2000:]
    assert "layers: core <- adapters <- app <- cli KEPT" in done.stdout
    assert "adapters are independent KEPT" in done.stdout


def test_planted_core_imports_adapter_fails(tmp_path: Path) -> None:
    pkg = tmp_path / "plantpkg"
    (pkg / "core").mkdir(parents=True)
    (pkg / "adapters").mkdir()
    for init in (
        pkg / "__init__.py",
        pkg / "core" / "__init__.py",
        pkg / "adapters" / "__init__.py",
    ):
        _ = init.write_text("")
    _ = (pkg / "adapters" / "port_impl.py").write_text("VALUE = 1\n")
    _ = (pkg / "core" / "bad.py").write_text("from plantpkg.adapters import port_impl\n")
    _ = (tmp_path / ".importlinter").write_text(_PLANT_CONFIG)
    done = _lint(tmp_path, "--config", str(tmp_path / ".importlinter"))
    assert done.returncode != 0
    assert "BROKEN" in done.stdout
