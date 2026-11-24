"""docs/api_surface.txt is exactly what scripts/gen_api_surface.py makes of the code (griffe diff)."""

import importlib.util
from pathlib import Path
from types import ModuleType

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "gen_api_surface.py"


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_api_surface", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_api_surface_matches_the_code() -> None:
    gen = _generator()
    assert gen.SURFACE.read_text(encoding="utf-8") == gen.render(), (
        "docs/api_surface.txt is stale: run `python scripts/gen_api_surface.py`"
    )


def test_the_surface_lists_a_function_and_a_class_with_signatures() -> None:
    text = _generator().render()
    assert ".def nmse_db(rel_l2: np.ndarray) -> np.ndarray" in text
    assert ".class RunConfig" in text
