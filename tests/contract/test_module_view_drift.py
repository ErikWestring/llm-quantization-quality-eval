"""docs/arch_module_view.txt is exactly what scripts/gen_module_view.py makes of the code."""

import importlib.util
from pathlib import Path
from types import ModuleType

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "gen_module_view.py"


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_module_view", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_module_view_matches_the_code() -> None:
    gen = _generator()
    assert gen.VIEW.read_text(encoding="utf-8") == gen.render(), (
        "docs/arch_module_view.txt is stale: run `python scripts/gen_module_view.py`"
    )


def test_the_view_lists_every_layer_and_its_imports() -> None:
    text = _generator().render()
    assert "\ncore.results:" in text
    assert "\n  -> core.schema" in text
    assert "\ncli." in text
