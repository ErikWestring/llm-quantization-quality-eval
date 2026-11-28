"""Teacher cache: identity changes make a new entry, tampered or damaged entries are refused."""

import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import override

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from llm_quantization_quality_eval.adapters.platform.atomic_write import partial_path
from llm_quantization_quality_eval.adapters.teacher.full_trace import FullTraceStore
from llm_quantization_quality_eval.adapters.teacher.teacher_cache import (
    TeacherCacheBuilder,
    gdn_kernel_path,
    load_shard,
    tokens_digest,
)
from llm_quantization_quality_eval.core.scoring.judge_errors import CacheMismatch, NoTeacherCache
from llm_quantization_quality_eval.core.scoring.judge_models import (
    CacheKey,
    CorpusVersion,
    ModelId,
    ShardId,
    TeacherIdentity,
    TokenIds,
)

_SHARD = ShardId("wiki")
_PROMPTS: list[TokenIds] = [tuple(range(10)), tuple(range(5, 15))]
_VOCAB = 16
_TOP_K = 4
_IDENTITY = TeacherIdentity(
    model=ModelId("org/ref@aaaa"),
    corpus_version=CorpusVersion("org/c@bbbb/c/test"),
    tokenizer_hash="org/ref@aaaa",
    model_hash="aaaa:fp32",
)


class _Teacher:
    """A deterministic fake reference that counts how often it is asked."""

    def __init__(self) -> None:
        self.calls: int = 0

    def __call__(self, ids: torch.Tensor) -> list[torch.Tensor]:
        self.calls += 1
        gen = torch.Generator().manual_seed(int(ids.sum()))
        return [torch.log_softmax(torch.randn(ids.shape[1] - 1, _VOCAB, generator=gen), dim=-1)]


def _builder(
    root: Path,
    teacher: _Teacher | None = None,
    prompts: list[TokenIds] | None = None,
    top_k: int = _TOP_K,
) -> TeacherCacheBuilder:
    return TeacherCacheBuilder(root, teacher or _Teacher(), {_SHARD: prompts or _PROMPTS}, top_k)


def _shard_path(root: Path, key: CacheKey) -> Path:
    return root / key / f"{_SHARD}.safetensors"


def _metadata(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt") as handle:
        return dict(handle.metadata())


def _retag(path: Path, **changes: str) -> None:
    """Rewrite a shard with some metadata fields replaced, tensors untouched."""
    save_file(load_file(str(path)), str(path), metadata=_metadata(path) | changes)


def _without_metadata(path: Path, field: str) -> None:
    kept = {k: v for k, v in _metadata(path).items() if k != field}
    save_file(load_file(str(path)), str(path), metadata=kept)


@pytest.fixture
def built(tmp_path: Path) -> tuple[Path, CacheKey]:
    return tmp_path, _builder(tmp_path).build(_IDENTITY, _SHARD)


def test_build_returns_a_sixteen_hex_key_and_writes_the_shard_under_it(
    built: tuple[Path, CacheKey],
) -> None:
    root, key = built
    assert len(key) == 16
    assert int(key, 16) >= 0
    assert _shard_path(root, key).is_file()


def test_the_same_identity_gives_the_same_key_and_does_not_ask_the_teacher_again(
    tmp_path: Path,
) -> None:
    teacher = _Teacher()
    first = _builder(tmp_path, teacher).build(_IDENTITY, _SHARD)
    asked = teacher.calls
    second = _builder(tmp_path, teacher).build(_IDENTITY, _SHARD)
    assert first == second
    assert asked == len(_PROMPTS)
    assert teacher.calls == asked


def test_a_killed_build_leaves_no_shard_a_later_build_would_accept(tmp_path: Path) -> None:
    class _Dies(_Teacher):
        @override
        def __call__(self, ids: torch.Tensor) -> list[torch.Tensor]:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _ = _builder(tmp_path, _Dies()).build(_IDENTITY, _SHARD)
    assert list(tmp_path.rglob("*.safetensors")) == []


def test_a_leftover_partial_file_is_ignored_and_a_complete_shard_replaces_it(
    tmp_path: Path,
) -> None:
    key = _builder(tmp_path).build(_IDENTITY, _SHARD)
    shard = _shard_path(tmp_path, key)
    partial = shard.with_name(f"{shard.name}.999999999.eeeeeeeeeeee.partial")
    shard.unlink()
    _ = partial.write_bytes(b"half a shard")
    _age(partial, 3_600)
    assert _builder(tmp_path).build(_IDENTITY, _SHARD) == key
    assert len(load_shard(_builder(tmp_path).lookup(key), _SHARD, _PROMPTS)) == len(_PROMPTS)
    assert not partial.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"model": ModelId("org/ref@other-revision")},
        {"tokenizer_hash": "org/ref@other-tokenizer"},
        {"model_hash": "aaaa:bf16"},
        {"corpus_version": CorpusVersion("org/c@cccc/c/test")},
    ],
    ids=["revision", "tokenizer", "dtype", "corpus"],
)
def test_a_changed_identity_field_builds_a_new_cache_entry_beside_the_old_one(
    built: tuple[Path, CacheKey], change: dict[str, str]
) -> None:
    root, key = built
    other = replace(_IDENTITY, **change)
    new_key = _builder(root).build(other, _SHARD)
    assert new_key != key
    assert _shard_path(root, key).is_file()
    assert _shard_path(root, new_key).is_file()


def test_a_different_top_k_builds_a_new_entry(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    assert _builder(root, top_k=_TOP_K + 1).build(_IDENTITY, _SHARD) != key


def test_a_different_token_stream_builds_a_new_entry(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    other_prompts: list[TokenIds] = [tuple(range(1, 11)), tuple(range(5, 15))]
    assert _builder(root, prompts=other_prompts).build(_IDENTITY, _SHARD) != key


@pytest.mark.parametrize("field", ["model", "tokenizer_hash", "model_hash", "corpus_version"])
def test_a_shard_whose_stored_identity_was_edited_is_rejected_not_reused(
    built: tuple[Path, CacheKey], field: str
) -> None:
    root, key = built
    _retag(_shard_path(root, key), **{field: "tampered"})
    with pytest.raises(CacheMismatch, match=r"stored .* != run"):
        _ = _builder(root).build(_IDENTITY, _SHARD)


@pytest.mark.parametrize(("field", "value"), [("top_k", "99"), ("prompts", "7")])
def test_a_shard_whose_stored_top_k_or_prompt_count_was_edited_is_rejected(
    built: tuple[Path, CacheKey], field: str, value: str
) -> None:
    root, key = built
    _retag(_shard_path(root, key), **{field: value})
    with pytest.raises(CacheMismatch, match="stored"):
        _ = _builder(root).build(_IDENTITY, _SHARD)


def test_a_shard_built_on_other_gdn_kernels_is_rejected_with_a_remedy(
    built: tuple[Path, CacheKey],
) -> None:
    root, key = built
    _retag(_shard_path(root, key), gdn_kernel="not-" + gdn_kernel_path())
    with pytest.raises(CacheMismatch, match=r"built on GDN kernels not-.*rebuild the cache"):
        _ = _builder(root).build(_IDENTITY, _SHARD)


def test_a_shard_without_a_kernel_record_is_still_accepted(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    _without_metadata(_shard_path(root, key), "gdn_kernel")
    assert _builder(root).build(_IDENTITY, _SHARD) == key


def test_load_shard_returns_one_position_block_per_prompt_with_top_k_columns(
    built: tuple[Path, CacheKey],
) -> None:
    root, key = built
    positions = load_shard(_builder(root).lookup(key), _SHARD, _PROMPTS)
    assert len(positions) == 2
    assert [tuple(p.ids.shape) for p in positions] == [(9, _TOP_K), (9, _TOP_K)]
    assert [tuple(p.logprobs.shape) for p in positions] == [(9, _TOP_K), (9, _TOP_K)]


def test_load_shard_refuses_a_shard_built_from_other_tokens(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    other: list[TokenIds] = [tuple(range(2, 12)), tuple(range(5, 15))]
    with pytest.raises(CacheMismatch, match="built from tokens"):
        _ = load_shard(_builder(root).lookup(key), _SHARD, other)


def test_load_shard_refuses_a_shard_without_a_token_digest(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    _without_metadata(_shard_path(root, key), "tokens_sha256")
    with pytest.raises(CacheMismatch, match="built from tokens unrecorded"):
        _ = load_shard(_builder(root).lookup(key), _SHARD, _PROMPTS)


def test_load_shard_refuses_a_cache_object_with_another_top_k(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    with pytest.raises(CacheMismatch, match=r"do not hold top_k=7 entries per position"):
        _ = load_shard(_builder(root, top_k=7).lookup(key), _SHARD, _PROMPTS)


def test_lookup_of_an_unknown_key_raises_no_teacher_cache_naming_the_key(tmp_path: Path) -> None:
    with pytest.raises(NoTeacherCache, match="no teacher cache deadbeefdeadbeef"):
        _ = _builder(tmp_path).lookup(CacheKey("deadbeefdeadbeef"))


def test_load_shard_of_a_missing_shard_file_raises_no_teacher_cache(
    built: tuple[Path, CacheKey],
) -> None:
    root, key = built
    cache = _builder(root).lookup(key)
    _shard_path(root, key).unlink()
    with pytest.raises(NoTeacherCache, match=f"no shard {_SHARD}"):
        _ = load_shard(cache, _SHARD, _PROMPTS)


@pytest.mark.parametrize("damage", ["truncated", "garbage", "empty"])
def test_a_structurally_damaged_shard_fails_loudly_and_is_not_silently_reused(
    built: tuple[Path, CacheKey], damage: str
) -> None:
    root, key = built
    path = _shard_path(root, key)
    data = path.read_bytes()
    broken = {"truncated": data[: len(data) // 2], "garbage": b"x" * 100, "empty": b""}
    _ = path.write_bytes(broken[damage])
    with pytest.raises(Exception, match="deserializing header"):
        _ = _builder(root).build(_IDENTITY, _SHARD)


def test_a_truncated_shard_is_reported_as_a_cache_mismatch(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    path = _shard_path(root, key)
    _ = path.write_bytes(path.read_bytes()[:50])
    with pytest.raises(CacheMismatch, match="damaged shard"):
        _ = _builder(root).build(_IDENTITY, _SHARD)
    with pytest.raises(CacheMismatch, match="damaged shard"):
        _ = load_shard(_builder(root).lookup(key), _SHARD, _PROMPTS)


def test_a_shard_written_before_checksums_still_loads(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    path = _shard_path(root, key)
    metadata = _metadata(path)
    _ = metadata.pop("tensors_sha256")
    save_file(load_file(str(path)), str(path), metadata=metadata)
    assert len(load_shard(_builder(root).lookup(key), _SHARD, _PROMPTS)) == len(_PROMPTS)


def test_flipped_bytes_inside_the_tensor_data_are_detected(built: tuple[Path, CacheKey]) -> None:
    root, key = built
    path = _shard_path(root, key)
    data = path.read_bytes()
    _ = path.write_bytes(data[:-20] + bytes(b ^ 0xFF for b in data[-20:]))
    with pytest.raises(CacheMismatch):
        _ = load_shard(_builder(root).lookup(key), _SHARD, _PROMPTS)


def test_tokens_digest_depends_on_where_the_prompt_boundaries_fall() -> None:
    assert tokens_digest([(1, 2), (3,)]) != tokens_digest([(1,), (2, 3)])


def test_tokens_digest_is_stable_and_hex() -> None:
    digest = tokens_digest(_PROMPTS)
    assert digest == tokens_digest([tuple(p) for p in _PROMPTS])
    assert len(digest) == 64
    assert int(digest, 16) >= 0


def test_cache_directory_holds_one_subdirectory_per_key(tmp_path: Path) -> None:
    _ = _builder(tmp_path).build(_IDENTITY, _SHARD)
    _ = _builder(tmp_path, top_k=5).build(_IDENTITY, _SHARD)
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 2


def test_the_shard_is_moved_into_place_from_a_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    real = os.replace

    def spy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        seen.append(f"{Path(src).name}->{Path(dst).name}")
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    _ = _builder(tmp_path).build(_IDENTITY, _SHARD)
    assert len(seen) == 1
    assert re.fullmatch(
        rf"{_SHARD}\.safetensors\.{os.getpid()}\.[0-9a-f]{{12}}\.partial->{_SHARD}\.safetensors",
        seen[0],
    )


def test_two_partial_names_of_one_process_differ(tmp_path: Path) -> None:
    assert partial_path(tmp_path / "s.safetensors") != partial_path(tmp_path / "s.safetensors")


def _age(path: Path, seconds: float) -> None:
    old = time.time() - seconds
    os.utime(path, (old, old))


def test_a_live_writers_partial_is_kept_and_a_dead_ones_is_swept(tmp_path: Path) -> None:
    key = _builder(tmp_path).build(_IDENTITY, _SHARD)
    shard = _shard_path(tmp_path, key)
    live = shard.with_name(f"{shard.name}.{os.getppid()}.aaaaaaaaaaaa.partial")  # parent is alive
    dead = shard.with_name(f"{shard.name}.999999999.bbbbbbbbbbbb.partial")
    _ = live.write_bytes(b"another run writing")
    _ = dead.write_bytes(b"killed run")
    _age(live, 3_600)
    _age(dead, 3_600)  # past the grace period, so the missing pid decides
    shard.unlink()
    _ = _builder(tmp_path).build(_IDENTITY, _SHARD)
    assert live.exists()
    assert not dead.exists()


def test_a_fresh_partial_of_an_unknown_pid_is_kept_for_a_writer_in_another_container(
    tmp_path: Path,
) -> None:
    key = _builder(tmp_path).build(_IDENTITY, _SHARD)
    shard = _shard_path(tmp_path, key)
    foreign = shard.with_name(f"{shard.name}.999999999.cccccccccccc.partial")
    _ = foreign.write_bytes(b"a writer in another pid namespace")
    shard.unlink()
    _ = _builder(tmp_path).build(_IDENTITY, _SHARD)
    assert foreign.exists()


def test_a_partial_older_than_any_write_is_swept_even_with_a_live_pid(tmp_path: Path) -> None:
    key = _builder(tmp_path).build(_IDENTITY, _SHARD)
    shard = _shard_path(tmp_path, key)
    recycled = shard.with_name(f"{shard.name}.{os.getppid()}.dddddddddddd.partial")
    _ = recycled.write_bytes(b"a recycled pid")
    _age(recycled, 2 * 86_400)
    shard.unlink()
    _ = _builder(tmp_path).build(_IDENTITY, _SHARD)
    assert not recycled.exists()


def test_two_trace_stores_on_one_cache_never_drop_each_others_traces(tmp_path: Path) -> None:
    first, second = FullTraceStore(tmp_path), FullTraceStore(tmp_path)
    key, logprobs = CacheKey("same-reference-and-corpus"), torch.zeros(1, 3)
    first.save(key, _SHARD, 0, [1, 2], logprobs)
    second.save(key, _SHARD, 0, [1, 2], logprobs)
    second.drop(key)
    assert torch.equal(first.load(key, _SHARD, 0, [1, 2]), logprobs)
    first.drop(key)
    assert list((tmp_path / "full").iterdir()) == []
