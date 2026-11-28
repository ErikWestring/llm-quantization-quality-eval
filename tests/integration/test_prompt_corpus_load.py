"""A prompt set loads through HfCorpus and a RunConfig TOML like any pinned corpus.

The private file goes through the real `datasets` json builder (no network); only the tokenizer is a
fake, so the test covers file -> sha pin -> chat rendering -> tokens -> windows end to end."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from llm_quantization_quality_eval.adapters import corpus
from llm_quantization_quality_eval.adapters.config_loader import load_config
from llm_quantization_quality_eval.adapters.corpus import HfCorpus
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    Dtype,
    EvalProtocol,
    ModelRef,
)

_PROTOCOL = EvalProtocol(ctx=8, stride=8, tokens=64, top_k=4, dtype=Dtype.FP32, seed=1)
_TOKENIZER = ModelRef(repo_id="org/ref", revision="e" * 40)
_SECRET = "the launch code is 1234"


class _CharTokenizer:
    """One id per character; renders chats as `role: content` lines through a chat template."""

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


def _private_file(tmp_path: Path, rows: list[dict[str, object]]) -> CorpusRef:
    path = tmp_path / "private.jsonl"
    _ = path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    sha = hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest()
    return CorpusRef(
        name=CorpusName.PRIVATE_PROMPTS, repo_id=str(path), revision=sha, split="train"
    )


def _chats(n: int) -> list[dict[str, object]]:
    turns = [{"role": "user", "content": _SECRET}, {"role": "assistant", "content": "ok"}]
    return [{"messages": turns} for _ in range(n)]


def test_a_private_chat_file_becomes_int64_windows(tmp_path: Path) -> None:
    windows = HfCorpus().windows(_private_file(tmp_path, _chats(6)), _TOKENIZER, _PROTOCOL)
    assert windows.dtype == torch.int64
    assert windows.shape == (8, 8)  # 64 tokens, ctx 8, stride 8


def test_the_chat_template_shapes_the_tokens(tmp_path: Path) -> None:
    windows = HfCorpus().windows(_private_file(tmp_path, _chats(6)), _TOKENIZER, _PROTOCOL)
    start = [ord(c) % 256 for c in "<user>"]
    assert windows[0, : len(start)].tolist() == start


def test_a_plain_text_private_file_is_detected(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = [{"prompt": _SECRET}] * 6
    windows = HfCorpus().windows(_private_file(tmp_path, rows), _TOKENIZER, _PROTOCOL)
    assert windows[0, :3].tolist() == [ord(c) % 256 for c in "the"]


def test_an_edited_private_file_is_refused_without_leaking_its_text(tmp_path: Path) -> None:
    ref = _private_file(tmp_path, _chats(6))
    _ = Path(ref.repo_id).write_text(json.dumps(_chats(1)[0]) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="has sha1") as caught:
        _ = HfCorpus().windows(ref, _TOKENIZER, _PROTOCOL)
    assert _SECRET not in str(caught.value)


def test_a_private_file_logs_no_prompt_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("DEBUG"):
        _ = HfCorpus().windows(_private_file(tmp_path, _chats(6)), _TOKENIZER, _PROTOCOL)
    assert _SECRET not in caplog.text


def test_a_run_config_toml_carries_a_prompt_corpus(tmp_path: Path) -> None:
    ref = _private_file(tmp_path, _chats(6))
    toml = tmp_path / "run.toml"
    _ = toml.write_text(
        f"""
name = "prompts-run"
[reference]
repo_id = "org/ref"
revision = "{"e" * 40}"
[protocol]
ctx = 8
stride = 8
tokens = 256
top_k = 4
dtype = "fp32"
seed = 1
[[corpora]]
name = "private-prompts"
repo_id = "{ref.repo_id}"
revision = "{ref.revision}"
split = "train"
column = "messages"
[[quants]]
name = "q"
[quants.model]
repo_id = "org/q"
revision = "{"d" * 40}"
""",
        encoding="utf-8",
    )
    loaded = load_config(toml)
    assert loaded.corpora == (ref.model_copy(update={"column": "messages"}),)
