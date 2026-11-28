"""Unit tests for adapters.prompt_corpus: row formats, the private-file pin, and the text budget."""

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

from llm_quantization_quality_eval.adapters import prompt_corpus
from llm_quantization_quality_eval.adapters.prompt_corpus import (
    prompt_text,
    render_row,
    verify_private_file,
)
from llm_quantization_quality_eval.core.platform.errors import ConfigError
from llm_quantization_quality_eval.core.schema import CorpusName, CorpusRef

_SHA = "a" * 40


def _template(turns: list[dict[str, str]]) -> str:
    return "|".join(f"{t['role']}={t['content']}" for t in turns)


def _private(path: Path, sha: str) -> CorpusRef:
    return CorpusRef(
        name=CorpusName.PRIVATE_PROMPTS, repo_id=str(path), revision=sha, split="train"
    )


def test_a_text_column_is_used_as_is() -> None:
    assert render_row({"prompt": "hello"}, None, _template) == "hello"


def test_an_openai_chat_goes_through_the_template() -> None:
    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    assert render_row(row, None, _template) == "user=hi|assistant=yo"


def test_a_sharegpt_chat_maps_its_speakers_to_roles() -> None:
    row = {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]}
    assert render_row(row, None, _template) == "user=hi|assistant=yo"


def test_an_explicit_column_beats_detection() -> None:
    assert render_row({"text": "a", "story": "b"}, "story", _template) == "b"


def test_a_row_with_no_known_column_names_its_columns() -> None:
    with pytest.raises(ConfigError, match=r"no prompt column found among \['foo'\]"):
        _ = render_row({"foo": "x"}, None, _template)


def test_an_unknown_sharegpt_speaker_is_refused() -> None:
    row = {"conversations": [{"from": "robot", "value": "hi"}]}
    with pytest.raises(ConfigError, match="unknown ShareGPT speaker 'robot'"):
        _ = render_row(row, None, _template)


def test_a_turn_without_role_keys_is_refused() -> None:
    with pytest.raises(ConfigError, match="a chat turn needs role/content or from/value"):
        _ = render_row({"messages": [{"who": "me"}]}, None, _template)


def test_a_non_text_non_chat_column_is_refused() -> None:
    with pytest.raises(ConfigError, match="neither text nor chat turns"):
        _ = render_row({"text": 7}, None, _template)


def test_a_private_file_with_the_pinned_sha1_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "prompts.jsonl"
    _ = path.write_text('{"text": "secret"}\n')
    sha = hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest()
    assert verify_private_file(_private(path, sha)) == path


def test_a_changed_private_file_names_the_real_sha1_and_never_its_text(tmp_path: Path) -> None:
    path = tmp_path / "prompts.jsonl"
    _ = path.write_text('{"text": "secret"}\n')
    sha = hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest()
    with pytest.raises(ConfigError, match=sha) as caught:
        _ = verify_private_file(_private(path, _SHA))
    assert "secret" not in str(caught.value)


def test_a_missing_private_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        _ = verify_private_file(_private(tmp_path / "gone.jsonl", _SHA))


def test_an_unsupported_private_file_type_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "prompts.docx"
    _ = path.write_text("x")
    with pytest.raises(ConfigError, match="is not a prompt file type"):
        _ = verify_private_file(_private(path, _SHA))


def _hub_ref(column: str | None = None) -> CorpusRef:
    return CorpusRef(
        name=CorpusName.PROMPTS, repo_id="org/prompts", revision=_SHA, split="train", column=column
    )


def _fake_load(rows: list[dict[str, str]]) -> object:
    def load(*_args: object, **_kwargs: object) -> Iterable[Mapping[str, object]]:
        return iter(rows)

    return load


def test_prompt_text_stops_at_the_character_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"text": "x" * 10}] * 50
    monkeypatch.setattr(prompt_corpus, "load_dataset", _fake_load(rows))
    text = prompt_text(_hub_ref(), _template, max_chars=40)
    assert text.count("x" * 10) == 4  # 12 chars per row with the separator: 4 rows reach 40


def test_an_empty_prompt_set_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompt_corpus, "load_dataset", _fake_load([]))
    with pytest.raises(ConfigError, match="the prompt set has no rows"):
        _ = prompt_text(_hub_ref(), _template, max_chars=100)


def test_a_private_jsonl_is_read_through_the_json_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "p.jsonl"
    _ = path.write_text('{"text": "a"}\n')
    sha = hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest()
    seen: list[object] = []

    def load(builder: str, **kwargs: object) -> Iterable[Mapping[str, object]]:
        seen.extend([builder, kwargs["data_files"]])
        return iter([{"text": "a"}])

    monkeypatch.setattr(prompt_corpus, "load_dataset", load)
    assert prompt_text(_private(path, sha), _template, max_chars=10) == "a"
    assert seen == ["json", str(path)]


def test_a_chat_column_with_a_non_mapping_turn_is_refused_by_column_name() -> None:
    with pytest.raises(ConfigError, match="column 'messages' holds neither text nor chat turns"):
        _ = render_row({"messages": ["hello"]}, "messages", _template)
