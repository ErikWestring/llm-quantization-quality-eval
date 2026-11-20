from pathlib import Path

import numpy as np

from llm_quantization_quality_eval.adapters.report_plots import layer_line_chart

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_the_layer_line_chart_is_written_even_with_gaps_in_a_layer(tmp_path: Path) -> None:
    grid = np.array([[0.1, 0.3], [np.nan, 0.2], [0.4, 0.5]])
    path = tmp_path / "layers.png"
    layer_line_chart({"q4": (["a", "b"], grid)}, "local", path)
    assert path.read_bytes().startswith(_PNG_MAGIC)
