"""Unit tests for adapters.corpus: window cutting, the pinned-slice guard, and the streaming budget."""

from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
import torch
from datasets.exceptions import DatasetNotFoundError
from transformers import PreTrainedTokenizerBase

from llm_quantization_quality_eval.adapters import corpus
from llm_quantization_quality_eval.adapters.corpus import PINNED_CORPORA, HfCorpus, cut_windows
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    Dtype,
    EvalProtocol,
    ModelRef,
)

_PROTOCOL = EvalProtocol(ctx=8, stride=8, tokens=8 * 40, top_k=4, dtype=Dtype.FP32, seed=1)
_TOKENIZER = ModelRef(repo_id="org/ref", revision="e" * 40)


def _as_tokenizer(fake: object) -> PreTrainedTokenizerBase:
    return cast(PreTrainedTokenizerBase, fake)


def test_cut_windows_steps_by_stride_and_drops_the_partial_tail() -> None:
    got = cut_windows(list(range(20)), ctx=8, stride=4, tokens=20)
    assert got.shape == (4, 8)
    assert got[1].tolist() == list(range(4, 12))
    assert got.dtype == torch.int64


def test_cut_windows_reads_only_the_first_tokens() -> None:
    got = cut_windows(list(range(100)), ctx=4, stride=4, tokens=10)
    assert got.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_cut_windows_refuses_fewer_tokens_than_one_window() -> None:
    with pytest.raises(ConfigError, match="fewer than one window of 8"):
        _ = cut_windows([1, 2, 3], ctx=8, stride=8, tokens=100)


class _Tokenizer:
    def __call__(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        assert add_special_tokens is False
        return {"input_ids": [len(word) for word in text.split()]}


def _patch_sources(
    monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, str]], seen: dict[str, object]
) -> None:
    def fake_load(repo: str, config: str | None, **kwargs: object) -> Iterator[dict[str, str]]:
        seen.update(repo=repo, config=config, **kwargs)
        return iter(rows)

    monkeypatch.setattr(corpus, "load_dataset", fake_load)

    def fake_tokenizer(repo: str, revision: str) -> _Tokenizer:
        seen.update(tokenizer_repo=repo, tokenizer_revision=revision)
        return _Tokenizer()

    monkeypatch.setattr(corpus.AutoTokenizer, "from_pretrained", staticmethod(fake_tokenizer))


def test_windows_streams_the_pinned_slice_and_cuts_token_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}
    _patch_sources(monkeypatch, [{"text": "aa bb cc dd " * 100}] * 10, seen)
    got = HfCorpus().windows(PINNED_CORPORA[CorpusName.WIKITEXT2], _TOKENIZER, _PROTOCOL)
    assert got.shape == (40, 8)
    assert seen["repo"] == "Salesforce/wikitext"
    assert seen["streaming"] is True
    assert seen["tokenizer_repo"] == _TOKENIZER.repo_id
    assert seen["tokenizer_revision"] == _TOKENIZER.revision
    assert seen["revision"] == PINNED_CORPORA[CorpusName.WIKITEXT2].revision
    assert "data_files" not in seen


def test_c4_reads_only_the_first_validation_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    _patch_sources(monkeypatch, [{"text": "aa bb cc dd " * 100}] * 10, seen)
    _ = HfCorpus().windows(PINNED_CORPORA[CorpusName.C4], _TOKENIZER, _PROTOCOL)
    assert seen["data_files"] == {"validation": "en/c4-validation.00000-of-00008.json.gz"}


def test_python_corpus_reads_the_content_column(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    _patch_sources(monkeypatch, [{"content": "aa bb cc dd " * 100}] * 10, seen)
    got = HfCorpus().windows(PINNED_CORPORA[CorpusName.PYTHON], _TOKENIZER, _PROTOCOL)
    assert got.shape[1] == 8


def test_streaming_stops_at_the_character_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    consumed: list[int] = []

    def rows() -> Iterator[dict[str, str]]:
        for i in range(10_000):
            consumed.append(i)
            yield {"text": "x" * 1000}

    monkeypatch.setattr(corpus, "load_dataset", lambda *_a, **_k: rows())
    text = corpus._stream_text(PINNED_CORPORA[CorpusName.WIKITEXT2], "text", max_chars=5000)
    assert len(consumed) < 10
    assert len(text) >= 5000


def test_an_unreachable_hub_mid_stream_is_one_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rows() -> Iterator[dict[str, str]]:
        yield {"text": "first row"}
        raise ConnectionError("Couldn't reach 'Salesforce/wikitext' (OfflineModeIsEnabled)")

    monkeypatch.setattr(corpus, "load_dataset", lambda *_a, **_k: rows())
    with pytest.raises(ConfigError, match=r"^Salesforce/wikitext: the Hub could not be read \("):
        _ = corpus._stream_text(PINNED_CORPORA[CorpusName.WIKITEXT2], "text", max_chars=5000)


def test_offline_mode_with_an_uncached_corpus_is_one_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def not_cached(*_a: object, **_k: object) -> None:
        raise DatasetNotFoundError("Dataset 'Salesforce/wikitext' is not cached (offline mode)")

    monkeypatch.setattr(corpus, "load_dataset", not_cached)
    with pytest.raises(ConfigError, match=r"^Salesforce/wikitext: not on the Hub and not in the"):
        _ = corpus._stream_text(PINNED_CORPORA[CorpusName.WIKITEXT2], "text", max_chars=5000)


def test_an_unpinned_revision_is_refused_before_any_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_download(*_a: object, **_k: object) -> None:
        raise AssertionError("must not stream")

    monkeypatch.setattr(corpus, "load_dataset", no_download)
    pinned = PINNED_CORPORA[CorpusName.WIKITEXT2]
    other = CorpusRef(
        name=pinned.name,
        repo_id=pinned.repo_id,
        revision="f" * 40,
        config=pinned.config,
        split="test",
    )
    with pytest.raises(ConfigError, match="not the pinned slice"):
        _ = HfCorpus().windows(other, _TOKENIZER, _PROTOCOL)


def test_a_corpus_that_is_too_short_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _patch_sources(monkeypatch, [{"text": "aa bb"}], {})
    with pytest.raises(ConfigError, match="fewer than one window"):
        _ = HfCorpus().windows(PINNED_CORPORA[CorpusName.WIKITEXT2], _TOKENIZER, _PROTOCOL)


class _NoTemplateTokenizer:
    chat_template: str | None = None


class _TemplatedTokenizer:
    chat_template: str | None = "fake"

    def apply_chat_template(self, turns: list[dict[str, str]], tokenize: bool) -> str:
        assert tokenize is False
        return "|".join(t["content"] for t in turns)


_TURNS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]


def test_a_tokenizer_without_a_chat_template_renders_plain_role_lines() -> None:
    render = corpus._chat_template(_as_tokenizer(_NoTemplateTokenizer()))
    assert render(_TURNS) == "user: hi\nassistant: yo"


def test_a_tokenizer_with_a_chat_template_renders_through_it() -> None:
    render = corpus._chat_template(_as_tokenizer(_TemplatedTokenizer()))
    assert render(_TURNS) == "hi|yo"
