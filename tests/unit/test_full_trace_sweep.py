"""A killed run's full traces are freed by the next run; a live run's are never touched."""

import os
from pathlib import Path

from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore, host_stamp

_DEAD_PID = 2**30  # above any pid_max


def _leftover(root: Path, pid: int, host: str | None = None) -> Path:
    run = root / "full" / f"run-{pid}-abc123-{host or host_stamp()}"
    run.mkdir(parents=True)
    (run / "key").mkdir()
    _ = (run / "key" / "w-0.safetensors").write_bytes(b"x")
    return run


def test_require_space_sweeps_the_traces_of_dead_runs_only(tmp_path: Path) -> None:
    dead = _leftover(tmp_path, _DEAD_PID)
    alive = _leftover(tmp_path, os.getpid())
    FullTraceStore(tmp_path).require_space(windows=1, positions=1, vocab_size=1)
    assert not dead.exists()
    assert alive.exists()


def test_a_run_stamped_with_another_host_is_never_swept(tmp_path: Path) -> None:
    foreign = _leftover(tmp_path, _DEAD_PID, host="0badc0de")
    FullTraceStore(tmp_path).require_space(windows=1, positions=1, vocab_size=1)
    assert foreign.exists()  # its pid belongs to another machine or container
