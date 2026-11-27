"""Shared fixtures: tiny model, short token stream, synthetic logits.

Every test that is not marked `gpu` sees a machine without a GPU, so the gate never touches a card
(tests of the GPU check itself call `gpu_check.check_gpu` directly, with NVML and torch faked)."""

import pytest

from llm_quantization_quality_eval.adapters.platform import resources
from llm_quantization_quality_eval.app import wiring


@pytest.fixture(autouse=True)
def _no_gpu_outside_gpu_tests(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("gpu") is None:
        monkeypatch.setattr(wiring, "check_gpu", lambda: None)


@pytest.fixture(autouse=True)
def _no_hub_sizes_outside_slow_tests(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fake repos have no Hub metadata: the disk preflight sees nothing to download.

    tests/unit/test_resources.py tests download_bytes itself through its own import."""
    if request.node.get_closest_marker("slow") is None:
        monkeypatch.setattr(resources, "download_bytes", lambda _refs: 0)
