"""Every test a test strategy cites by `path::name` must exist, so a rename cannot leave a stale row."""

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_TESTS = _ROOT / "tests"
_STRATEGIES = sorted((_ROOT / "docs" / "tests").glob("TS-*.md"))
_CITE = re.compile(r"\b((?:unit|integration|e2e|parity|property)/[\w/.]+\.py)::(\w+)")


def _citations(path: Path) -> list[tuple[str, str]]:
    return _CITE.findall(path.read_text(encoding="utf-8"))


def test_the_test_strategies_are_found() -> None:
    assert len(_STRATEGIES) == 5
    assert sum(len(_citations(p)) for p in _STRATEGIES) > 100


@pytest.mark.parametrize("strategy", _STRATEGIES, ids=[p.name for p in _STRATEGIES])
def test_every_cited_test_exists(strategy: Path) -> None:
    missing: list[str] = []
    for file_name, test_name in _citations(strategy):
        target = _TESTS / file_name
        if not target.is_file() or f"def {test_name}(" not in target.read_text(encoding="utf-8"):
            missing.append(f"{file_name}::{test_name}")
    assert missing == []
