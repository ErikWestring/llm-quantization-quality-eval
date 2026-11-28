"""The same first queries give the same model input whichever way they enter.

A built-in corpus, a Hub prompt set, a private file, and a chat in OpenAI or ShareGPT shape all end
as one int64 window tensor, and that tensor is all the scoring stages ever receive. Identical
tensors therefore mean identical model calls."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
import torch

from llm_quantization_quality_eval.adapters import corpus, prompt_corpus
from llm_quantization_quality_eval.adapters.corpus import PINNED_CORPORA, HfCorpus
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    Dtype,
    EvalProtocol,
    ModelRef,
)

_PROTOCOL = EvalProtocol(ctx=16, stride=16, tokens=160, top_k=4, dtype=Dtype.FP32, seed=1)
_TOKENIZER = ModelRef(repo_id="org/ref", revision="e" * 40)
_SHA = "a" * 40
_QUERIES = [f"first query number {i}: what is {i} plus {i}?" for i in range(40)]
_ANSWERS = [f"it is {2 * i}" for i in range(40)]

Rows = list[dict[str, object]]


class _CharTokenizer:
    """One id per character; a chat renders as `<role>content` per turn, the same for every source."""

    chat_template: str = "fake"

    def __call__(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        assert add_special_tokens is False
        return {"input_ids": [ord(c) % 256 for c in text]}

    def apply_chat_template(self, turns: list[dict[str, str]], tokenize: bool) -> str:
        assert tokenize is False
        return "".join(f"<{t['role']}>{t['content']}" for t in turns)


@pytest.fixture(autouse=True)
def char_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus.AutoTokenizer, "from_pretrained", lambda *_a, **_k: _CharTokenizer())


def _serve(monkeypatch: pytest.MonkeyPatch, rows: Rows) -> None:
    """Both Hub paths (built-in and prompt set) read their rows from `rows`, as `datasets` would."""

    def load(*_a: object, **_k: object) -> Iterable[Mapping[str, object]]:
        return iter(rows)

    monkeypatch.setattr(corpus, "load_dataset", load)
    monkeypatch.setattr(prompt_corpus, "load_dataset", load)


def _hub_ref(column: str | None = None) -> CorpusRef:
    return CorpusRef(
        name=CorpusName.PROMPTS, repo_id="org/p", revision=_SHA, split="train", column=column
    )


def _private_ref(tmp_path: Path, rows: Rows, suffix: str = ".jsonl") -> CorpusRef:
    path = tmp_path / f"private{suffix}"
    _ = path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    sha = hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest()
    return CorpusRef(
        name=CorpusName.PRIVATE_PROMPTS, repo_id=str(path), revision=sha, split="train"
    )


def _windows(ref: CorpusRef) -> torch.Tensor:
    return HfCorpus().windows(ref, _TOKENIZER, _PROTOCOL)


def _text_rows() -> Rows:
    return [{"text": q} for q in _QUERIES]


def _openai_rows() -> Rows:
    return [
        {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
        for q, a in zip(_QUERIES, _ANSWERS, strict=True)
    ]


def _sharegpt_rows() -> Rows:
    return [
        {"conversations": [{"from": "human", "value": q}, {"from": "gpt", "value": a}]}
        for q, a in zip(_QUERIES, _ANSWERS, strict=True)
    ]


def test_a_private_file_and_a_hub_prompt_set_give_identical_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _text_rows())
    hub = _windows(_hub_ref())
    private = _windows(_private_ref(tmp_path, _text_rows()))
    assert torch.equal(hub, private)


def test_a_prompt_set_gives_the_windows_a_built_in_corpus_gives_for_the_same_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, _text_rows())
    built_in = _windows(PINNED_CORPORA[CorpusName.WIKITEXT2])
    prompts = _windows(_hub_ref())
    assert torch.equal(built_in, prompts)


def test_openai_and_sharegpt_chats_give_identical_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _openai_rows())
    openai_hub = _windows(_hub_ref())
    _serve(monkeypatch, _sharegpt_rows())
    sharegpt_hub = _windows(_hub_ref())
    openai_private = _windows(_private_ref(tmp_path, _openai_rows()))
    assert torch.equal(openai_hub, sharegpt_hub)
    assert torch.equal(openai_hub, openai_private)


@pytest.mark.parametrize("suffix", [".jsonl", ".json"])
def test_the_private_file_type_does_not_change_the_windows(tmp_path: Path, suffix: str) -> None:
    jsonl = _windows(_private_ref(tmp_path, _openai_rows()))
    other = _windows(_private_ref(tmp_path, _openai_rows(), suffix))
    assert torch.equal(jsonl, other)


def test_every_source_gives_windows_of_the_run_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _text_rows())
    refs = [PINNED_CORPORA[CorpusName.C4], _hub_ref(), _private_ref(tmp_path, _text_rows())]
    for ref in refs:
        windows = _windows(ref)
        assert windows.dtype == torch.int64, ref.name
        assert windows.shape == (_PROTOCOL.n_windows, _PROTOCOL.ctx), ref.name


def test_the_first_window_starts_with_the_first_query_for_every_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _text_rows())
    expected = [ord(c) % 256 for c in _QUERIES[0][: _PROTOCOL.ctx]]
    for ref in (
        PINNED_CORPORA[CorpusName.WIKITEXT2],
        _hub_ref(),
        _private_ref(tmp_path, _text_rows()),
    ):
        assert _windows(ref)[0].tolist() == expected, ref.name


def test_the_private_path_never_changes_the_model_input(tmp_path: Path) -> None:
    here = _windows(_private_ref(tmp_path, _openai_rows()))
    elsewhere = tmp_path / "deeper" / "dir"
    elsewhere.mkdir(parents=True)
    assert torch.equal(here, _windows(_private_ref(elsewhere, _openai_rows())))
