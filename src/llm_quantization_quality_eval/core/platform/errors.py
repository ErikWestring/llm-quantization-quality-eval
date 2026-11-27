__all__ = [
    "ConfigError",
    "EmptyLayerDiff",
    "GatedModel",
    "GpuUnusable",
    "ModelFilesMissing",
    "OutputMissing",
    "PipelineError",
    "SchemaMismatch",
    "SmokeFailed",
    "StaleMeasurement",
    "SuiteFailed",
]


class PipelineError(Exception):
    """Base of every error a pipeline port raises."""


class EmptyLayerDiff(PipelineError):
    """A layer diff with no decoder blocks cannot clear the numeric gate."""


class StaleMeasurement(PipelineError):
    """A stored measurement was taken on another probe, source or build than the one asked about."""


class SchemaMismatch(PipelineError):
    """A stored record carries a schema_version this code does not read."""


class ConfigError(PipelineError):
    """A run config is malformed, names an unknown corpus, or leaves a revision unpinned."""


class ModelFilesMissing(PipelineError):
    """A model directory holds no .safetensors shards, or a download came back empty."""


class GatedModel(PipelineError):
    """A Hugging Face repo needs a licence acceptance or token; a run never downloads it."""


class GpuUnusable(PipelineError):
    """An NVIDIA GPU is present but a run could not use it: old driver, wrong torch build, old GPU."""


class ResourceShortfall(PipelineError):
    """The machine lacks the GPU memory or disk a recipe needs, or that room cannot be measured."""


class OutputMissing(PipelineError):
    """A run finished but an expected output file is absent or empty."""


class SmokeFailed(PipelineError):
    """The CPU self-test found the pipeline giving a wrong answer; the message names the check."""


class SuiteFailed(PipelineError):
    """One or more configs of a suite failed; the others finished and are in the index."""
