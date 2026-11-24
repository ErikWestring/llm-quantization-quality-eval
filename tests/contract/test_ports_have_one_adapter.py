"""Every Protocol in core/ports.py has exactly one implementing class under adapters/ (AST, no imports)."""

import ast
from pathlib import Path

import pytest

_PACKAGE = Path(__file__).resolve().parents[2] / "src" / "llm_quantization_quality_eval"


def _classes(path: Path) -> list[ast.ClassDef]:
    return [
        n
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(n, ast.ClassDef)
    ]


def _methods(cls: ast.ClassDef) -> set[str]:
    return {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}


def _is_protocol(cls: ast.ClassDef) -> bool:
    return any(isinstance(b, ast.Name) and b.id == "Protocol" for b in cls.bases)


def _ports() -> dict[str, set[str]]:
    return {
        c.name: _methods(c) for c in _classes(_PACKAGE / "core" / "ports.py") if _is_protocol(c)
    }


def _implementers(methods: set[str]) -> list[str]:
    found: list[str] = []
    for path in sorted((_PACKAGE / "adapters").rglob("*.py")):
        found += [
            f"{path.relative_to(_PACKAGE)}::{c.name}"
            for c in _classes(path)
            if not _is_protocol(c) and methods <= _methods(c)
        ]
    return found


def test_there_are_ports_to_check() -> None:
    assert set(_ports()) == {"ModelPort", "CorpusPort"}


@pytest.mark.parametrize("port", sorted(_ports()))
def test_each_port_has_exactly_one_adapter(port: str) -> None:
    found = _implementers(_ports()[port])
    assert len(found) == 1, f"{port} is implemented by {found}"
