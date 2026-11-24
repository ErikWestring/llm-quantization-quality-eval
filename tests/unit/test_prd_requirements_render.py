"""The requirements table in each PRD is generated from its spec and must not drift from it."""

from pathlib import Path

import pytest
from render_prd_requirements import main, render, updated_text

_PRD_DIR = Path(__file__).resolve().parents[2] / "docs" / "prd"
_PRDS = sorted(_PRD_DIR.glob("PRD-*.md"))


@pytest.mark.parametrize("md_path", _PRDS, ids=[p.name for p in _PRDS])
def test_the_prd_block_matches_its_spec(md_path: Path) -> None:
    assert updated_text(md_path) == md_path.read_text(encoding="utf-8")


def test_check_mode_passes_on_the_committed_docs() -> None:
    assert main(["--check"]) == 0


def test_render_escapes_pipes_and_keeps_one_row_per_requirement() -> None:
    spec = {
        "functional_requirements": [{"id": "FR-1", "priority": "MUST", "text": "a | b\nc"}],
        "acceptance_criteria": [
            {"id": "AC-1.1", "parent_fr": "FR-1", "given": "g", "when": "w", "then": "t"}
        ],
    }
    block = render(spec)
    assert "| FR-1 | MUST | a \\| b c |" in block
    assert "| AC-1.1 | FR-1 | given g, when w, then t |" in block


def test_a_missing_block_is_appended_once(tmp_path: Path) -> None:
    md = tmp_path / "requirements-x.md"
    _ = md.write_text("# X\n", encoding="utf-8")
    _ = md.with_suffix(".spec.yaml").write_text(
        "functional_requirements:\n  - {id: FR-1, priority: MUST, text: t}\n", encoding="utf-8"
    )
    first = updated_text(md)
    _ = md.write_text(first, encoding="utf-8")
    assert updated_text(md) == first
    assert first.count("requirements:start") == 1
