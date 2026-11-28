"""actionlint and zizmor findings surface as publish-check hits; absent tools are said, not failed."""

import shutil
import subprocess
from pathlib import Path

import pytest
from publish_check_rules.allow import Allow
from publish_check_rules.context import Context
from publish_check_rules.external import scan_actionlint, scan_zizmor

_BROKEN = "on: push\njobs:\n  a:\n    runs_on: ubuntu-latest\n    steps:\n      - run: echo hi\n"
_UNPINNED = (
    "on: push\npermissions: {}\njobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n"
    "      - uses: actions/checkout@v4\n"
)
_CLEAN = "on: push\npermissions: {}\njobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo hi\n"


def _repo(root: Path, workflow: str, *, external: bool = True) -> Context:
    _ = subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".github" / "workflows").mkdir(parents=True)
    _ = (root / ".github" / "workflows" / "ci.yml").write_text(workflow, encoding="utf-8")
    _ = subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    return Context(root, Allow(), external=external)


@pytest.mark.skipif(shutil.which("actionlint") is None, reason="actionlint not installed")
def test_actionlint_reports_a_broken_workflow(tmp_path: Path) -> None:
    scan = scan_actionlint(_repo(tmp_path, _BROKEN))
    assert scan.hits
    assert {h.rule for h in scan.hits} == {"CFG-ACTIONLINT"}


@pytest.mark.skipif(shutil.which("actionlint") is None, reason="actionlint not installed")
def test_actionlint_accepts_a_clean_workflow(tmp_path: Path) -> None:
    assert scan_actionlint(_repo(tmp_path, _CLEAN)).hits == ()


@pytest.mark.skipif(shutil.which("zizmor") is None, reason="zizmor not installed")
def test_zizmor_reports_an_unpinned_action(tmp_path: Path) -> None:
    scan = scan_zizmor(_repo(tmp_path, _UNPINNED))
    assert {h.rule for h in scan.hits} == {"CFG-ZIZMOR"}


@pytest.mark.skipif(shutil.which("zizmor") is None, reason="zizmor not installed")
def test_zizmor_accepts_a_clean_workflow(tmp_path: Path) -> None:
    assert scan_zizmor(_repo(tmp_path, _CLEAN)).hits == ()


def test_scanners_are_skipped_when_external_tools_are_disabled(tmp_path: Path) -> None:
    ctx = _repo(tmp_path, _BROKEN, external=False)
    assert scan_actionlint(ctx).files == 0
    assert scan_zizmor(ctx).files == 0
