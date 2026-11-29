"""HfCorpus: pins are enforced, windows are cut at ctx/stride, the stream stops at the budget."""

from collections.abc import Iterator

import pytest
import torch

from llm_quantization_quality_eval.adapters import corpus
from llm_quantization_quality_eval.adapters.corpus import PINNED_CORPORA, HfCorpus, cut_windows
from llm_quantization_quality_eval.adapters.prompt_corpus import PROMPT_CORPORA
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import CorpusName, Dtype, EvalProtocol, ModelRef

_PROTOCOL = EvalProtocol(ctx=8, stride=8, tokens=40, top_k=4, dtype=Dtype.FP32, seed=1)


def test_every_corpus_is_pinned_to_a_full_sha() -> None:
    assert set(PINNED_CORPORA) == set(CorpusName) - PROMPT_CORPORA  # prompt sets are user-pinned
    assert all(len(ref.revision) == 40 for ref in PINNED_CORPORA.values())


def test_cut_windows_overlap_and_budget() -> None:
    windows = cut_windows(list(range(100)), ctx=8, stride=4, tokens=20)
    assert windows.dtype == torch.int64
    assert windows.tolist() == [list(range(s, s + 8)) for s in (0, 4, 8, 12)]


def test_too_short_corpus_raises() -> None:
    with pytest.raises(ConfigError, match="fewer than one window"):
        _ = cut_windows(list(range(5)), ctx=8, stride=4, tokens=40)


def test_stream_stops_at_the_character_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[int] = []

    def _rows() -> Iterator[dict[str, str]]:
        for i in range(10_000):
            read.append(i)
            yield {"text": "x" * 50}

    def _load(*args: object, **kwargs: object) -> Iterator[dict[str, str]]:
        return _rows()

    monkeypatch.setattr(corpus, "load_dataset", _load)
    ref = PINNED_CORPORA[CorpusName.WIKITEXT2]
    text = corpus._stream_text(ref, "text", 500)
    assert 500 <= len(text) < 700
    assert len(read) < 20


def test_unpinned_slice_is_refused() -> None:
    other = PINNED_CORPORA[CorpusName.C4].model_copy(update={"revision": "c" * 40})
    with pytest.raises(ConfigError, match="not the pinned slice"):
        _ = HfCorpus().windows(other, ModelRef(repo_id="org/ref", revision="e" * 40), _PROTOCOL)
