"""Ports the run pipeline depends on; adapters implement them (core imports nothing outward)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch

from llm_quantization_quality_eval.core.schema import CorpusRef, EvalProtocol, ModelRef

__all__ = ["CorpusPort", "LoadedModel", "ModelPort"]


@dataclass(frozen=True)
class LoadedModel:
    """A model resident in memory, tagged with the commit it was resolved to."""

    ref: ModelRef
    directory: Path
    module: torch.nn.Module
    size_bytes: int | None  # text weights on file; None when no checkpoint exists (the CPU demo)
    param_count: int  # weights in the checkpoint as the unquantized model counts them


class ModelPort(Protocol):
    def load(self, ref: ModelRef) -> LoadedModel: ...

    def forward_logprobs(
        self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        """Log-probabilities (float32, on the CPU, [ctx - 1, vocab]) for each next-token position of one window.

        `batch_size` > 1 runs the window as that many identical rows and returns the first: the same
        maths through different kernels, which is what the A/A noise floor measures.

        The teacher side feeds this to `divergence.topk_of`, the student side to `topk_kl`."""
        ...


class CorpusPort(Protocol):
    def windows(
        self, corpus: CorpusRef, tokenizer: ModelRef, protocol: EvalProtocol
    ) -> torch.Tensor:
        """Token windows, int64 [n_windows, ctx], cut at `protocol.ctx` / `protocol.stride`.

        `tokenizer` is the reference's pinned repo and commit, so a rerun tokenizes identically."""
        ...
