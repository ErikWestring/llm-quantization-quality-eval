"""Shared fixtures: tiny model, short token stream, synthetic logits.

Every test that is not marked `gpu` sees a machine without a GPU, so the gate never touches a card
(tests of the GPU check itself call `gpu_check.check_gpu` directly, with NVML and torch faked)."""

import pytest

from llm_quantization_quality_eval.app import wiring


@pytest.fixture(autouse=True)
def _no_gpu_outside_gpu_tests(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    if request.node.get_closest_marker("gpu") is None:
        monkeypatch.setattr(wiring, "check_gpu", lambda: None)
