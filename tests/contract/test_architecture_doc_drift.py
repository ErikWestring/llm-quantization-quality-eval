"""docs/architecture.md names only paths that exist, covers every layer and keeps its sections."""

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_DOC = (_ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
_PACKAGE = _ROOT / "src" / "llm_quantization_quality_eval"
_SECTIONS = ("Layers", "Where new code goes", "Enforced contracts (import-linter)")


def test_the_page_keeps_its_structural_sections() -> None:
    headings = set(re.findall(r"^## (.+)$", _DOC, flags=re.MULTILINE))
    missing = [s for s in _SECTIONS if s not in headings]
    assert not missing, f"sections missing from docs/architecture.md: {missing}"


def test_every_layer_package_is_named_on_the_page() -> None:
    layers = [p.name for p in _PACKAGE.iterdir() if p.is_dir() and (p / "__init__.py").exists()]
    assert layers
    missing = [name for name in layers if f"`{name}`" not in _DOC]
    assert not missing, f"layers missing from docs/architecture.md: {missing}"


def test_every_path_the_page_names_exists() -> None:
    names = re.findall(r"`((?:core|adapters|app|cli)/[\w/.]+)`", _DOC)
    assert names
    missing = [n for n in names if not (_PACKAGE / n).exists()]
    assert not missing, f"docs/architecture.md names paths that do not exist: {missing}"
