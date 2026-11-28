"""Read a stored results.json back into the validated result schema."""

from pathlib import Path

from pydantic import ValidationError

from llm_quantization_quality_eval.core.platform.errors import SchemaMismatch
from llm_quantization_quality_eval.core.results import Results

__all__ = ["load_results"]


def load_results(path: Path) -> Results:
    """Read and validate a results.json; any failure is a SchemaMismatch naming the file."""
    try:
        return Results.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError) as err:
        raise SchemaMismatch(f"{path}: {err}") from err
