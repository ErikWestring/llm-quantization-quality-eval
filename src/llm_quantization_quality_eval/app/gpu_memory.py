"""Give GPU memory back between models, so the next one loads into a card another job also uses."""

import gc

import torch

__all__ = ["release_gpu_memory"]


def release_gpu_memory() -> None:
    """Collect dead models, then hand the allocator's cached blocks back to the driver."""
    _ = gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
