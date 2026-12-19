"""The quality report must match the sources it measures."""

from pathlib import Path

import pytest
from publish_check_rules.allow import Allow
from publish_check_rules.context import Context
from publish_check_rules.quality import GENERATOR, QUALITY_DOC, scan_quality_fresh, source_digest


def _repo(root: Path) -> Context:
    (root / "scripts").mkdir()
    _ = (root / GENERATOR).write_text("", encoding="utf-8")
    (root / "src").mkdir()
    _ = (root / "src" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (root / "docs").mkdir()
    return Context(root, Allow())


def _record(root: Path) -> None:
    _ = (root / QUALITY_DOC).write_text(f"<!-- source-digest: {source_digest(root)} -->\n", "utf-8")


def _rules(ctx: Context) -> list[str]:
    return [hit.rule for hit in scan_quality_fresh(ctx).hits]


def test_repo_without_a_generator_is_not_checked(tmp_path: Path) -> None:
    assert scan_quality_fresh(Context(tmp_path, Allow())).files == 0


def test_missing_report_is_reported(tmp_path: Path) -> None:
    assert _rules(_repo(tmp_path)) == ["QUALITY-MISSING"]


def test_report_without_a_digest_is_reported(tmp_path: Path) -> None:
    ctx = _repo(tmp_path)
    _ = (tmp_path / QUALITY_DOC).write_text("# Quality\n", encoding="utf-8")
    assert _rules(ctx) == ["QUALITY-DIGEST"]


def test_matching_digest_is_clean(tmp_path: Path) -> None:
    ctx = _repo(tmp_path)
    _record(tmp_path)
    assert _rules(ctx) == []


def test_changed_source_makes_the_report_stale(tmp_path: Path) -> None:
    ctx = _repo(tmp_path)
    _record(tmp_path)
    _ = (tmp_path / "src" / "mod.py").write_text("X = 2\n", encoding="utf-8")
    assert _rules(ctx) == ["QUALITY-STALE"]


@pytest.mark.parametrize(
    ("after", "expected"),
    [('  "ruff==2.0",\n', []), ('  "ruff==1.0",\n  "rich==1.0",\n', ["QUALITY-STALE"])],
    ids=["version-bump", "added-dependency"],
)
def test_only_a_changed_dependency_set_makes_pyproject_stale(
    tmp_path: Path, after: str, expected: list[str]
) -> None:
    ctx = _repo(tmp_path)
    project = tmp_path / "pyproject.toml"
    _ = project.write_text('dev = [\n  "ruff==1.0",\n]\n', encoding="utf-8")
    _record(tmp_path)
    _ = project.write_text(f"dev = [\n{after}]\n", encoding="utf-8")
    assert _rules(ctx) == expected
