"""E2E: the first N prompts give the same KL through a built-in corpus, a Hub prompt set and a private file.

Each variant runs the whole pipeline (windows, real tiny Llama on CPU, its int4 round trip, bootstrap,
report) over identical first queries. Set QEVAL_E2E_PROMPTS=3,10 (comma list, default 3) to run more
prompts, for example `QEVAL_E2E_PROMPTS=10 make test-full`."""

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
from fakes import CTX, ENV, SHA, VOCAB, TinyLlamaModels, make_config

from llm_quantization_quality_eval.adapters import corpus, prompt_corpus
from llm_quantization_quality_eval.adapters.corpus import PINNED_CORPORA, HfCorpus
from llm_quantization_quality_eval.adapters.results_store import load_results
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.demo import with_demo_quant
from llm_quantization_quality_eval.app.wiring import run_and_write
from llm_quantization_quality_eval.core.results import Results
from llm_quantization_quality_eval.core.schema import (
    DEMO_INT4_REPO,
    CorpusName,
    CorpusRef,
    EvalProtocol,
    ModelRef,
    QuantSpec,
)

_PROMPT_COUNTS = [int(n) for n in os.environ.get("QEVAL_E2E_PROMPTS", "3").split(",")]
_WINDOWS_PER_PROMPT = 14  # a prompt is 140 characters, one id per character, ctx 9
Rows = list[dict[str, object]]


class _CharTokenizer:
    """One id per character, folded into the tiny model's vocabulary."""

    chat_template: str = "fake"

    def __call__(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        assert add_special_tokens is False
        return {"input_ids": [ord(c) % VOCAB for c in text]}

    def apply_chat_template(self, turns: list[dict[str, str]], tokenize: bool) -> str:
        assert tokenize is False
        return "".join(f"<{t['role']}>{t['content']}" for t in turns)


def _prompt(i: int) -> str:
    return f"Query {i:02d}: " + ("explain how a transformer scores one token " * 4)[:128]


def _rows(n_prompts: int, chat: bool) -> Rows:
    if chat:
        return [{"messages": [{"role": "user", "content": _prompt(i)}]} for i in range(n_prompts)]
    return [{"text": _prompt(i)} for i in range(n_prompts)]


def _serve(monkeypatch: pytest.MonkeyPatch, rows: Rows) -> None:
    def load(*_a: object, **_k: object) -> Iterable[Mapping[str, object]]:
        return iter(rows)

    monkeypatch.setattr(corpus, "load_dataset", load)
    monkeypatch.setattr(prompt_corpus, "load_dataset", load)


def _private_ref(tmp_path: Path, rows: Rows) -> CorpusRef:
    path = tmp_path / "private.jsonl"
    _ = path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    sha = hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest()
    return CorpusRef(
        name=CorpusName.PRIVATE_PROMPTS, repo_id=str(path), revision=sha, split="train"
    )


def _hub_ref() -> CorpusRef:
    return CorpusRef(name=CorpusName.PROMPTS, repo_id="org/p", revision=SHA, split="train")


def _score(ref: CorpusRef, n_prompts: int, tmp_path: Path) -> Results:
    """One whole run of the demo quant over `ref`, in its own output and cache directory."""
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    base = make_config(("x",))
    protocol = EvalProtocol(
        ctx=CTX,
        stride=CTX,
        tokens=CTX * _WINDOWS_PER_PROMPT * n_prompts,
        top_k=8,
        dtype=base.protocol.dtype,
        seed=5,
    )
    config = base.model_copy(update={"quants": (quant,), "corpora": (ref,), "protocol": protocol})
    ctx = RunContext(TinyLlamaModels(), HfCorpus(), tmp_path / "cache", ENV)
    report = run_and_write(config, with_demo_quant(config, ctx), tmp_path / "out")
    return load_results(report.parent / "results.json")


@pytest.fixture(autouse=True)
def char_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus.AutoTokenizer, "from_pretrained", lambda *_a, **_k: _CharTokenizer())


@pytest.mark.e2e
@pytest.mark.parametrize("n_prompts", _PROMPT_COUNTS)
def test_the_first_prompts_give_the_same_kl_through_every_source(
    n_prompts: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, _rows(n_prompts, chat=False))
    built_in = _score(PINNED_CORPORA[CorpusName.WIKITEXT2], n_prompts, tmp_path / "built-in")
    hub = _score(_hub_ref(), n_prompts, tmp_path / "hub")
    private = _score(
        _private_ref(tmp_path, _rows(n_prompts, chat=False)), n_prompts, tmp_path / "private"
    )
    kl = {
        "built-in": built_in.quants[0].scores[CorpusName.WIKITEXT2].mean_kl.estimate,
        "hub": hub.quants[0].scores[CorpusName.PROMPTS].mean_kl.estimate,
        "private": private.quants[0].scores[CorpusName.PRIVATE_PROMPTS].mean_kl.estimate,
    }
    assert kl["built-in"] > 0
    assert kl["hub"] == kl["built-in"]
    assert kl["private"] == kl["built-in"]


@pytest.mark.e2e
@pytest.mark.parametrize("n_prompts", _PROMPT_COUNTS)
def test_a_private_chat_file_matches_the_same_chats_from_the_hub(
    n_prompts: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chats = _rows(n_prompts, chat=True)
    _serve(monkeypatch, chats)
    hub = _score(_hub_ref(), n_prompts, tmp_path / "hub")
    private = _score(_private_ref(tmp_path, chats), n_prompts, tmp_path / "private")
    hub_score = hub.quants[0].scores[CorpusName.PROMPTS]
    private_score = private.quants[0].scores[CorpusName.PRIVATE_PROMPTS]
    assert hub_score.mean_kl.estimate > 0
    assert private_score.mean_kl.estimate == hub_score.mean_kl.estimate
    assert private_score.times_floor == hub_score.times_floor


@pytest.mark.e2e
def test_a_private_run_leaves_no_prompt_text_in_its_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = _private_ref(tmp_path, _rows(3, chat=True))
    _ = _score(ref, 3, tmp_path / "run")
    secret = "explain how a transformer"
    for path in sorted((tmp_path / "run").rglob("*")):
        if path.is_file() and path.suffix in {".json", ".md", ".jsonl", ".toml", ".txt"}:
            assert secret not in path.read_text(encoding="utf-8", errors="ignore"), path.name
