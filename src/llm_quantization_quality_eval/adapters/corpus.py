"""Pinned evaluation corpora: stream a fixed text budget at an exact dataset commit, cut windows."""

import logging
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Final

import torch
from datasets import load_dataset
from datasets.exceptions import DatasetNotFoundError
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from llm_quantization_quality_eval.adapters.prompt_corpus import (
    PROMPT_CORPORA,
    ChatTemplate,
    prompt_text,
)
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import CorpusName, CorpusRef, EvalProtocol, ModelRef

__all__ = ["PINNED_CORPORA", "HfCorpus", "cut_windows"]

_LOG = logging.getLogger(__name__)
_ROW_SEPARATOR: Final = "\n\n"
# Characters read per wanted token: generous for English (about 4) and code (about 3), so the
# stream is cut by a fixed budget, never by the corpus size.
_CHARS_PER_TOKEN: Final = 10
_C4_FIRST_VALIDATION_SHARD: Final = "en/c4-validation.00000-of-00008.json.gz"

# Revisions are the dataset commit SHAs read from the HF API.
PINNED_CORPORA: Final[Mapping[CorpusName, CorpusRef]] = MappingProxyType(
    {
        CorpusName.WIKITEXT2: CorpusRef(
            name=CorpusName.WIKITEXT2,
            repo_id="Salesforce/wikitext",
            config="wikitext-2-raw-v1",
            revision="b08601e04326c79dfdd32d625aee71d232d685c3",
            split="test",
        ),
        CorpusName.C4: CorpusRef(
            name=CorpusName.C4,
            repo_id="allenai/c4",
            config="en",
            revision="1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
            split="validation",
        ),
        CorpusName.PYTHON: CorpusRef(
            name=CorpusName.PYTHON,
            repo_id="codeparrot/codeparrot-clean-valid",
            config=None,
            revision="4db92d2ec0c1b4c41eeb439cfae16854511d9dcd",
            split="train",
        ),
    }
)
_TEXT_COLUMN: Final[Mapping[CorpusName, str]] = MappingProxyType(
    {CorpusName.WIKITEXT2: "text", CorpusName.C4: "text", CorpusName.PYTHON: "content"}
)


def cut_windows(token_ids: list[int], ctx: int, stride: int, tokens: int) -> torch.Tensor:
    """Windows of `ctx` ids every `stride` ids over the first `tokens` ids, int64 [n, ctx]."""
    ids = token_ids[:tokens]
    if len(ids) < ctx:
        raise ConfigError(f"corpus gave {len(ids)} tokens, fewer than one window of {ctx}")
    starts = range(0, len(ids) - ctx + 1, stride)
    return torch.tensor([ids[s : s + ctx] for s in starts], dtype=torch.int64)


def _stream_text(corpus: CorpusRef, column: str, max_chars: int) -> str:
    """The first `max_chars` of the corpus, rows joined; a Hub that cannot be reached raises
    ConfigError naming the dataset, at open or mid-stream. No network gives ConnectionError; offline
    mode (HF_HUB_OFFLINE) with the corpus not in the local cache gives DatasetNotFoundError."""
    try:
        return _read_rows(corpus, column, max_chars)
    except ConnectionError as error:
        raise ConfigError(f"{corpus.repo_id}: the Hub could not be read ({error})") from error
    except DatasetNotFoundError as error:
        raise ConfigError(
            f"{corpus.repo_id}: not on the Hub and not in the local cache ({error}); "
            + "with HF_HUB_OFFLINE set, run once online to cache it"
        ) from error


def _read_rows(corpus: CorpusRef, column: str, max_chars: int) -> str:
    kwargs: dict[str, object] = {}
    if corpus.name is CorpusName.C4:
        kwargs["data_files"] = {corpus.split: _C4_FIRST_VALIDATION_SHARD}
    rows: Iterable[Mapping[str, str]] = load_dataset(
        corpus.repo_id,
        corpus.config,
        revision=corpus.revision,
        split=corpus.split,
        streaming=True,
        **kwargs,
    )
    parts: list[str] = []
    chars = 0
    for row in rows:
        parts.append(row[column])
        chars += len(row[column]) + len(_ROW_SEPARATOR)
        if chars >= max_chars:
            break
    return _ROW_SEPARATOR.join(parts)


def _chat_template(tokenizer: PreTrainedTokenizerBase) -> ChatTemplate:
    """Render chat turns with the model's own template; one without a template gets plain role lines."""
    if tokenizer.chat_template:
        return lambda turns: tokenizer.apply_chat_template(turns, tokenize=False)  # pyright: ignore[reportReturnType]
    return lambda turns: "\n".join(f"{t['role']}: {t['content']}" for t in turns)


class HfCorpus:
    """CorpusPort over `datasets`: one pinned slice per corpus name, tokenized into windows."""

    def windows(
        self, corpus: CorpusRef, tokenizer: ModelRef, protocol: EvalProtocol
    ) -> torch.Tensor:
        is_prompt_set = corpus.name in PROMPT_CORPORA
        pinned = PINNED_CORPORA.get(corpus.name)
        if not is_prompt_set and (pinned is None or pinned != corpus):
            raise ConfigError(f"{corpus.name}: not the pinned slice {pinned}")
        encode = AutoTokenizer.from_pretrained(tokenizer.repo_id, revision=tokenizer.revision)
        max_chars = protocol.tokens * _CHARS_PER_TOKEN
        if is_prompt_set:
            text = prompt_text(corpus, _chat_template(encode), max_chars)
        else:
            text = _stream_text(corpus, _TEXT_COLUMN[corpus.name], max_chars)
        token_ids: list[int] = encode(text, add_special_tokens=False)["input_ids"]
        _LOG.info("%s: %d tokens read, %d kept", corpus.name, len(token_ids), protocol.tokens)
        return cut_windows(token_ids, protocol.ctx, protocol.stride, protocol.tokens)
