"""ARCHITECT.md keeps its seven sections, names only paths that exist and covers every layer."""

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_MAP = (_ROOT / "ARCHITECT.md").read_text(encoding="utf-8")
_PACKAGE = _ROOT / "src" / "llm_quantization_quality_eval"
_FRONTMATTER = ("title:", "status:", "owner:", "last_reviewed:", "generated_from:")
_SECTIONS = (
    "1. System context",
    "2. Modules",
    "3. Components",
    "4. Key flows",
    "5. Import rules",
    "6. Where X goes",
    "7. Kept true",
)


def test_the_map_has_its_frontmatter_and_seven_sections() -> None:
    head = _MAP.split("---")[1]
    assert all(key in head for key in _FRONTMATTER)
    headings = re.findall(r"^## (.+)$", _MAP, flags=re.MULTILINE)
    assert tuple(headings) == _SECTIONS


def test_every_layer_package_is_named_in_the_map() -> None:
    layers = [p.name for p in _PACKAGE.iterdir() if p.is_dir() and (p / "__init__.py").exists()]
    assert layers
    missing = [name for name in layers if f"`{name}`" not in _MAP]
    assert not missing, f"layers missing from ARCHITECT.md: {missing}"


def test_every_path_the_map_names_exists() -> None:
    names = re.findall(r"`((?:core|adapters|app|cli)/[\w/.]+)`", _MAP)
    assert names
    missing = [n for n in names if not (_PACKAGE / n).exists()]
    assert not missing, f"ARCHITECT.md names paths that do not exist: {missing}"
