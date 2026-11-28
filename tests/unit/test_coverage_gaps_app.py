"""Refusing and accepting cases for the app and cache guards the coverage report showed unrun."""

from pathlib import Path

import pytest
import torch
from fakes import CTX, ENV, VOCAB, FakeCorpus, FakeModels, make_config

from llm_quantization_quality_eval.adapters.teacher import teacher_cache
from llm_quantization_quality_eval.adapters.teacher.teacher_cache import (
    chunked_prompt_scores,
    gdn_kernel_path,
    load_shard,
)
from llm_quantization_quality_eval.app import eval_stages, layer_views, run_eval
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.layer_swap import LayoutMismatch
from llm_quantization_quality_eval.app.score_quant import TopkTeacher, score_windows
from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import CorpusName, EvalProtocol
from llm_quantization_quality_eval.core.scoring.divergence import topk_of
from llm_quantization_quality_eval.core.scoring.judge_errors import NoTeacherCache
from llm_quantization_quality_eval.core.scoring.judge_models import (
    CacheKey,
    ShardId,
    TeacherCache,
)

_PROMPT = (1, 2, 3, 4, 5)
_CONFIG = make_config(("q-small",))
_CTX = RunContext(FakeModels(), FakeCorpus(), Path("."), ENV)


def _teacher(positions: int = 4):
    return topk_of(torch.randn(positions, VOCAB).log_softmax(-1), 8)


def test_chunked_scores_refuse_chunks_that_do_not_cover_the_prompt() -> None:
    teacher = _teacher()
    short = [torch.randn(3, VOCAB).log_softmax(-1)]
    with pytest.raises(ValueError, match="student chunks 3"):
        _ = chunked_prompt_scores(teacher, _PROMPT, short)


def test_chunked_scores_accept_chunks_that_cover_the_prompt() -> None:
    teacher = _teacher()
    logprobs = torch.randn(4, VOCAB).log_softmax(-1)
    scores = chunked_prompt_scores(teacher, _PROMPT[:4], [logprobs[:2], logprobs[2:]])
    assert scores.kl.shape == (4,)


def test_missing_shard_is_refused(tmp_path: Path) -> None:
    cache = TeacherCache(CacheKey("k"), tmp_path, 4)
    with pytest.raises(NoTeacherCache, match="no shard s0"):
        _ = load_shard(cache, ShardId("s0"), [_PROMPT])


def test_gdn_kernel_path_falls_back_to_torch_when_the_kernels_do_not_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr(teacher_cache.importlib, "import_module", _missing)
    assert gdn_kernel_path.__wrapped__() == "gdn=torch,conv=torch"


def test_gdn_kernel_path_names_the_kernels_that_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(teacher_cache.importlib, "import_module", lambda name: object())
    assert gdn_kernel_path.__wrapped__() == "gdn=fla,conv=causal_conv1d"


def test_score_windows_refuses_a_teacher_with_the_wrong_prompt_count() -> None:
    windows = torch.randint(0, VOCAB, (3, CTX))
    loaded = FakeModels().load(make_config(("q-small",)).reference)
    with pytest.raises(ValueError, match="the teacher covers 2 windows, got 3"):
        _ = score_windows(FakeModels(), loaded, windows, TopkTeacher([_teacher(), _teacher()]))


def test_reference_cache_must_exist_before_a_quant_is_scored() -> None:
    with pytest.raises(RuntimeError, match="reference cache must exist"):
        _ = eval_stages.no_forward(torch.zeros(1))


def _protocol(ctx: int, stride: int, tokens: int) -> EvalProtocol:
    return make_config(("q-small",)).protocol.model_copy(
        update={"ctx": ctx, "stride": stride, "tokens": tokens}
    )


def _caveats(ctx: int, stride: int, tokens: int, available: int) -> str:
    config = make_config(("q-small",)).model_copy(
        update={"protocol": _protocol(ctx, stride, tokens)}
    )
    rows = (available - ctx) // stride + 1
    windows = {CorpusName.WIKITEXT2: torch.zeros(rows, ctx)}
    return " ".join(run_eval._caveats(config, windows))


def test_caveats_name_the_short_corpus_with_overlapping_windows() -> None:
    # 17 windows of 8 every 4 hold 72 distinct tokens, not 136: the old sum flagged nothing
    assert "available on: wikitext2" in _caveats(8, 4, 100, 72)


def test_caveats_flag_overlapping_windows() -> None:
    assert "Windows overlap by 4 tokens" in _caveats(8, 4, 16, 16)


def test_caveats_flag_a_corpus_shorter_than_asked() -> None:
    assert "Fewer tokens than the protocol asked for" in _caveats(8, 8, 100, 16)


def test_caveats_are_quiet_for_disjoint_windows_with_enough_tokens() -> None:
    text = _caveats(8, 8, 16, 16)
    assert "overlap" not in text
    assert "Fewer tokens" not in text


def _loaded() -> LoadedModel:
    return FakeModels().load(make_config(("q-small",)).reference)


@pytest.mark.parametrize("error", [LayoutMismatch("layout"), torch.OutOfMemoryError("oom")])
def test_swap_kl_that_cannot_run_is_skipped_not_fatal(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def _refuse(*_args: object) -> dict[int, float]:
        raise error

    monkeypatch.setattr(layer_views, "layer_swap_kl", _refuse)
    assert layer_views._swap_kl(_loaded(), _loaded(), [_PROMPT]) == {}


def test_swap_kl_returns_the_measured_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layer_views, "layer_swap_kl", lambda *_a: {0: 0.5})
    assert layer_views._swap_kl(_loaded(), _loaded(), [_PROMPT]) == {0: 0.5}


def test_oom_is_retried_then_the_run_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[int] = []

    def _flaky(*_args: object) -> str:
        attempts.append(1)
        if len(attempts) < 3:
            raise torch.OutOfMemoryError("oom")
        return "done"

    monkeypatch.setattr(layer_views, "run_eval_detailed", _flaky)
    monkeypatch.setattr(layer_views.time, "sleep", lambda _s: None)
    assert layer_views._run_eval_surviving_oom(_CONFIG, _CTX, None) == ("done", [])
    assert len(attempts) == 3


def test_oom_that_never_clears_raises_after_the_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    def _always(*_args: object) -> str:
        raise torch.OutOfMemoryError("oom")

    monkeypatch.setattr(layer_views, "run_eval_detailed", _always)
    monkeypatch.setattr(layer_views.time, "sleep", lambda _s: None)
    monkeypatch.setattr(layer_views, "OOM_RETRIES", 3)
    with pytest.raises(torch.OutOfMemoryError):
        _ = layer_views._run_eval_surviving_oom(_CONFIG, _CTX, None)
