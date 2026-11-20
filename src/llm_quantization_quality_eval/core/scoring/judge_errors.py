"""Errors of the judging path."""

from llm_quantization_quality_eval.core.platform.errors import PipelineError

__all__ = ["CacheMismatch", "HostStorageInsufficient", "NoTeacherCache"]


class HostStorageInsufficient(PipelineError):
    """The teacher cache does not fit the free host storage, or the free storage cannot be read."""


class NoTeacherCache(PipelineError):
    """Stage 2 cannot run: no teacher cache for the model."""


class CacheMismatch(PipelineError):
    """The cache key differs from the run's; the cache is rebuilt, never reused."""
