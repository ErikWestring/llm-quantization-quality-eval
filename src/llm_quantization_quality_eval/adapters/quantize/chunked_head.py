"""Full-vocabulary KL in position chunks, so a window never holds [T, V] logits.

At 2k positions and a 262k vocabulary one window's fp32 log-probs are 2 GB. The decoder runs once
per window and model and its post-norm hidden states [T, H] (MBs) are kept instead; the lm_head,
the final-logit softcap and log_softmax then run per chunk of positions on the model's device. That
is exact: each acts on every position independently."""

from collections.abc import Callable
from typing import cast

import torch

from llm_quantization_quality_eval.core.scoring.divergence import full_kl

__all__ = ["CHUNK_POSITIONS", "chunked_full_kl", "final_hidden"]

# 128 x 262k vocab: bf16 logits + fp32 + log_softmax are ~0.4 GB per side, which fits beside a 4B
# reference and a build on a 24 GB card (512 ran out of memory); the result is chunk-size independent.
CHUNK_POSITIONS = 128


def final_hidden(model: torch.nn.Module, window: torch.Tensor) -> torch.Tensor:
    """Post-norm hidden states [T - 1, H] of a `*ForCausalLM` / `*ForConditionalGeneration` model
    for one window [T]: every position that predicts a next token."""
    body = cast(object, getattr(model, "model", None))
    if not isinstance(body, torch.nn.Module):
        raise TypeError(f"{type(model).__name__} has no `.model` decoder to run without its head")
    device = next(model.parameters()).device
    with torch.inference_mode():
        outputs = cast(
            tuple[torch.Tensor, ...],
            body(input_ids=window.to(device).unsqueeze(0), return_dict=False),
        )
    return outputs[0][0, :-1]


def _logprobs(model: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    head = cast(Callable[[], torch.nn.Module], model.get_output_embeddings)()
    logits = cast(torch.Tensor, head(hidden)).float()
    config = cast(object, getattr(model, "config", None))
    get_text = cast(object, getattr(config, "get_text_config", None))
    text = cast(Callable[[], object], get_text)() if callable(get_text) else config
    # Gemma squashes its logits through cap * tanh(logits / cap) before the softmax
    cap = cast(float | None, getattr(text, "final_logit_softcapping", None))
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return logits.log_softmax(-1)


def chunked_full_kl(
    model: torch.nn.Module, teacher: torch.Tensor, student: torch.Tensor
) -> torch.Tensor:
    """Per-position KL(teacher || student) [T] from two hidden-state runs through `model`'s head."""
    if teacher.shape != student.shape:
        raise ValueError(f"hidden states differ in shape: {teacher.shape} vs {student.shape}")
    parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, teacher.shape[0], CHUNK_POSITIONS):
            stop = start + CHUNK_POSITIONS
            t = _logprobs(model, teacher[start:stop])
            s = _logprobs(model, student[start:stop])
            parts.append(full_kl(t, s))
    return torch.cat(parts)
