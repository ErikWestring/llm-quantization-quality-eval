"""Coupling budget from the import graph: stable core, unstable cli, and a cap on any module's fan-out."""

import grimp
import pytest

_PACKAGE = "llm_quantization_quality_eval"
_LAYERS = ("core", "adapters", "app", "cli")  # inner to outer
_MAX_FAN_OUT = 15  # internal modules one module may import; the widest today is app.run_eval (15)


def _layer(module: str) -> str | None:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[1] in _LAYERS else None


def _layer_edges() -> dict[str, tuple[int, int]]:
    """Per layer: (outgoing, incoming) import edges that cross into another layer."""
    graph = grimp.build_graph(_PACKAGE)
    counts = {layer: [0, 0] for layer in _LAYERS}
    for module in graph.modules:
        source = _layer(module)
        for target_module in graph.find_modules_directly_imported_by(module):
            target = _layer(target_module)
            if source is None or target is None or source == target:
                continue
            counts[source][0] += 1
            counts[target][1] += 1
    return {layer: (out, inc) for layer, (out, inc) in counts.items()}


def _instability(layer: str) -> float:
    out, inc = _layer_edges()[layer]
    return out / (out + inc) if out + inc else 0.0


def test_instability_rises_from_core_to_cli() -> None:
    values = [_instability(layer) for layer in _LAYERS]
    assert values[0] == 0.0, "core must import nothing outward"
    assert values[-1] == 1.0, "nothing may import cli"
    assert values == sorted(values), (
        f"instability by layer {dict(zip(_LAYERS, values, strict=True))} is not rising outward"
    )


@pytest.mark.parametrize("layer", _LAYERS)
def test_no_module_imports_too_many_others(layer: str) -> None:
    graph = grimp.build_graph(_PACKAGE)
    fat = {
        m: n
        for m in graph.modules
        if _layer(m) == layer
        and (n := len(graph.find_modules_directly_imported_by(m))) > _MAX_FAN_OUT
    }
    assert not fat, f"modules over the fan-out budget of {_MAX_FAN_OUT}: {fat}"
