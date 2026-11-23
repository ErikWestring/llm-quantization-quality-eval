"""RunContext: the ports and locations every run needs, passed as one value."""

from dataclasses import dataclass
from pathlib import Path

from llm_quantization_quality_eval.core.ports import CorpusPort, ModelPort
from llm_quantization_quality_eval.core.schema import EnvInfo

__all__ = ["RunContext"]


@dataclass(frozen=True)
class RunContext:
    models: ModelPort
    corpora: CorpusPort
    cache_root: Path
    env: EnvInfo
    # Also measure per-layer error (loads the reference next to each quant); off for fake ports.
    layer_views: bool = False
