"""the module import graph of llm_quantization_quality_eval has no cycle (layers + exhaustive do not forbid one)."""

import graphlib
from typing import cast

import grimp


def _import_graph() -> dict[str, set[str]]:
    graph = grimp.build_graph("llm_quantization_quality_eval")
    return {m: set(graph.find_modules_directly_imported_by(m)) for m in graph.modules}


def test_no_import_cycle_between_modules() -> None:
    try:
        _ = tuple(graphlib.TopologicalSorter(_import_graph()).static_order())
    except graphlib.CycleError as err:
        cycle = " -> ".join(map(str, cast(list[str], err.args[1])))
        raise AssertionError(f"import cycle: {cycle}") from err


def test_cycle_detector_sees_a_planted_cycle() -> None:
    sorter = graphlib.TopologicalSorter({"a": {"b"}, "b": {"a"}})
    try:
        _ = tuple(sorter.static_order())
    except graphlib.CycleError:
        return
    raise AssertionError("TopologicalSorter missed a planted cycle")
