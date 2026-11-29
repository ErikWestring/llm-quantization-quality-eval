"""Prompt-set corpora: a Hub dataset of prompts or chats, or a private local file, as one text.

Rows may be plain text (`text`, `prompt`, `instruction`, ...), OpenAI-style chats (`messages`) or
ShareGPT chats (`conversations`). Chats are rendered with the model's chat template. Prompt text is
never logged: a private file's content stays out of every log line and error message."""

import hashlib
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

from datasets import load_dataset

from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import CorpusName, CorpusRef

__all__ = ["PROMPT_CORPORA", "prompt_text", "render_row", "verify_private_file"]

_LOG = logging.getLogger(__name__)
PROMPT_CORPORA: Final = frozenset({CorpusName.PROMPTS, CorpusName.PRIVATE_PROMPTS})
_ROW_SEPARATOR: Final = "\n\n"
_TEXT_COLUMNS: Final = ("text", "prompt", "instruction", "question", "content")
_CHAT_COLUMNS: Final = ("messages", "conversations")
_SHAREGPT_ROLES: Final = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}
_BUILDERS: Final = {
    ".jsonl": "json",
    ".json": "json",
    ".txt": "text",
    ".parquet": "parquet",
    ".csv": "csv",
}
_READ_CHUNK_B: Final = 1 << 20

ChatTemplate = Callable[[list[dict[str, str]]], str]


def _chat_message(turn: object) -> dict[str, str]:
    """One turn as {role, content}, from the OpenAI (role/content) or ShareGPT (from/value) shape."""
    if not isinstance(turn, Mapping):
        raise ConfigError(f"a chat turn must be a mapping, got {type(turn).__name__}")
    turn = {str(k): str(v) for k, v in turn.items()}
    if "role" in turn and "content" in turn:
        return {"role": turn["role"], "content": turn["content"]}
    if "from" in turn and "value" in turn:
        role = _SHAREGPT_ROLES.get(turn["from"])
        if role is None:
            raise ConfigError(
                f"unknown ShareGPT speaker {turn['from']!r}: expected human, gpt or system"
            )
        return {"role": role, "content": turn["value"]}
    raise ConfigError(f"a chat turn needs role/content or from/value, got keys {sorted(turn)}")


def _detect_column(row: Mapping[str, object]) -> str:
    for name in (*_CHAT_COLUMNS, *_TEXT_COLUMNS):
        if name in row:
            return name
    raise ConfigError(f"no prompt column found among {sorted(row)}; set `column` in the corpus")


def render_row(row: Mapping[str, object], column: str | None, template: ChatTemplate) -> str:
    """One row as text: a string as is, a list of chat turns through `template`."""
    name = column if column is not None else _detect_column(row)
    if name not in row:
        raise ConfigError(f"prompt column {name!r} is missing from a row; it has {sorted(row)}")
    value = row[name]
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and value and all(isinstance(t, Mapping) for t in value):
        return template([_chat_message(turn) for turn in value])
    raise ConfigError(f"column {name!r} holds neither text nor chat turns")


def _sha1_of(path: Path) -> str:
    digest = hashlib.sha1(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(_READ_CHUNK_B):
            digest.update(chunk)
    return digest.hexdigest()


def verify_private_file(corpus: CorpusRef) -> Path:
    """The private file's path once its sha1 equals `revision`; a changed file names the real sha1."""
    path = Path(corpus.repo_id).expanduser()
    if not path.is_file():
        raise ConfigError(f"private prompt file {path} does not exist")
    if path.suffix not in _BUILDERS:
        raise ConfigError(f"{path.suffix!r} is not a prompt file type: use {sorted(_BUILDERS)}")
    actual = _sha1_of(path)
    if actual != corpus.revision:
        raise ConfigError(
            f"{path.name} has sha1 {actual}, not the pinned {corpus.revision}; set revision to it if the change is intended"
        )
    return path


def _open_rows(corpus: CorpusRef) -> Iterable[Mapping[str, object]]:
    if corpus.name is CorpusName.PRIVATE_PROMPTS:
        path = verify_private_file(corpus)
        return load_dataset(
            _BUILDERS[path.suffix], data_files=str(path), split="train", streaming=True
        )
    return load_dataset(
        corpus.repo_id, corpus.config, revision=corpus.revision, split=corpus.split, streaming=True
    )


def prompt_text(corpus: CorpusRef, template: ChatTemplate, max_chars: int) -> str:
    """The first `max_chars` of the prompt set, rows rendered and joined."""
    parts: list[str] = []
    chars = 0
    for row in _open_rows(corpus):
        text = render_row(row, corpus.column, template)
        parts.append(text)
        chars += len(text) + len(_ROW_SEPARATOR)
        if chars >= max_chars:
            break
    if not parts:
        raise ConfigError(f"{corpus.name.value}: the prompt set has no rows")
    _LOG.info("%s: %d prompts read", corpus.name.value, len(parts))
    return _ROW_SEPARATOR.join(parts)
