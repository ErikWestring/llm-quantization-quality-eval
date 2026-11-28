from pathlib import Path
from typing import cast

import pytest
import torch

from llm_quantization_quality_eval.adapters.teacher.teacher_cache import (
    TeacherCacheBuilder,
    chunked_prompt_scores,
    collect_top1_flips,
    gdn_kernel_path,
    load_shard,
    topk_rkl,
)
from llm_quantization_quality_eval.core.scoring.divergence import (
    CachedPosition,
    chunked_topk_kl,
    token_nll,
    topk_kl,
    topk_of,
)
from llm_quantization_quality_eval.core.scoring.judge_errors import CacheMismatch, NoTeacherCache
from llm_quantization_quality_eval.core.scoring.judge_models import (
    CacheKey,
    CorpusVersion,
    ModelId,
    ShardId,
    TeacherCache,
    TeacherIdentity,
)

_VOCAB = 50
_SHARD = ShardId("s0")
_PROMPTS = [(1, 2, 3), (4, 5, 6, 7)]


def _fake_teacher(token_ids: torch.Tensor) -> torch.Tensor:
    gen = torch.Generator().manual_seed(int(token_ids.sum()))
    return torch.randn(token_ids.shape[1], _VOCAB, generator=gen).mul(3).log_softmax(-1)


def _fake_chunks(token_ids: torch.Tensor) -> list[torch.Tensor]:
    """The fake teacher in chunks of 2 positions, as the long-prompt chunked head yields them."""
    logprobs = _fake_teacher(token_ids)
    return [logprobs[start : start + 2] for start in range(0, logprobs.shape[0], 2)]


def _builder(root: Path, top_k: int = 8) -> TeacherCacheBuilder:
    return TeacherCacheBuilder(root, _fake_chunks, {_SHARD: _PROMPTS}, top_k)


def _build(builder: TeacherCacheBuilder, model_hash: str = "m") -> CacheKey:
    identity = TeacherIdentity(ModelId("tiny"), CorpusVersion("v1"), "tok", model_hash)
    return builder.build(identity, _SHARD)


def test_identity_student_has_zero_kl_and_full_top1(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    cache = builder.lookup(_build(builder))
    for cached, ids in zip(load_shard(cache, _SHARD, _PROMPTS), _PROMPTS, strict=True):
        kl, agree = topk_kl(cached, _fake_teacher(torch.tensor([ids])))
        assert kl.abs().max().item() < 1e-6
        assert bool(agree.all())


def test_kl_matches_full_vocab_kl_when_top_k_is_vocab() -> None:
    teacher = _fake_teacher(torch.tensor([[1, 2]]))
    student = _fake_teacher(torch.tensor([[9, 9]]))
    kl, _ = topk_kl(topk_of(teacher, _VOCAB), student)
    full = (teacher.exp() * (teacher - student)).sum(-1)
    assert torch.allclose(kl.float(), full, atol=1e-5)
    assert bool((kl > 0).all())


def test_rkl_matches_full_vocab_reverse_kl_when_top_k_is_vocab() -> None:
    teacher = _fake_teacher(torch.tensor([[1, 2]]))
    student = _fake_teacher(torch.tensor([[9, 9]]))
    rkl = topk_rkl(topk_of(teacher, _VOCAB), student)
    full = (student.exp() * (student - teacher)).sum(-1)
    assert torch.allclose(rkl.float(), full, atol=1e-5)


def test_lumped_rkl_is_a_lower_bound_and_zero_for_the_teacher() -> None:
    teacher = _fake_teacher(torch.tensor([[1, 2, 3]]))
    student = _fake_teacher(torch.tensor([[7, 7, 7]]))
    full = (student.exp() * (student - teacher)).sum(-1)
    lumped = topk_rkl(topk_of(teacher, 8), student)
    assert bool((lumped.float() <= full + 1e-6).all())
    assert topk_rkl(topk_of(teacher, 8), teacher).abs().max().item() < 1e-6


def test_top1_counts_a_tied_maximum_as_agreement() -> None:
    logprobs = torch.tensor([[0.0, 2.0, 2.0, -1.0]]).log_softmax(-1)
    teacher = topk_of(logprobs, 2)
    _, tied = topk_kl(
        teacher, logprobs[:, [0, 2, 1, 3]]
    )  # swap the tied ids: argmax may now differ
    assert bool(tied.all())
    _, worse = topk_kl(teacher, torch.tensor([[0.0, -5.0, -5.0, 3.0]]).log_softmax(-1))
    assert not bool(worse.any())


def test_flips_are_the_complement_of_agreement_with_token_pairs() -> None:
    teacher_lp = torch.tensor(
        [[3.0, 1.0, 0.0, 0.0, -1.0, -2.0], [0.0, 2.0, 2.0, -1.0, -3.0, -4.0]]
    ).log_softmax(-1)
    student_lp = torch.tensor(
        [[0.0, 1.0, 0.0, 4.0, -1.0, -2.0], [0.0, 2.0, 2.0, -1.0, -3.0, -4.0]]
    ).log_softmax(-1)
    teacher = topk_of(teacher_lp, 5)
    _, agree = topk_kl(teacher, student_lp)
    flips = collect_top1_flips(teacher, student_lp)
    flipped = cast(list[int], (~agree).nonzero().squeeze(-1).tolist())
    assert flips["position"] == flipped == [0]
    assert (flips["bf16_id"], flips["quant_id"]) == ([0], [3])
    p = teacher_lp[0].exp()
    assert flips["bf16_p1"] == pytest.approx([float(p[0])])
    assert flips["bf16_margin"] == pytest.approx([float(p[0] - p[1])])
    q = student_lp[0].exp()
    assert flips["quant_p_bf16"] == pytest.approx([float(q[0])], rel=1e-5)
    assert flips["quant_p_top"] == pytest.approx([float(q[3])], rel=1e-5)
    assert flips["bf16_top5_id"] == [[0, 1, 2, 3, 4]] or flips["bf16_top5_id"] == [[0, 1, 3, 2, 4]]
    top5_id = cast(list[list[int]], flips["quant_top5_id"])
    top5_logprob = cast(list[list[float]], flips["quant_top5_logprob"])
    assert top5_id[0][:2] == [3, 1]
    assert top5_logprob[0][0] == pytest.approx(float(student_lp[0, 3]))


def test_flips_refuse_a_cache_under_top5() -> None:
    logprobs = torch.tensor([[0.0, 1.0, 2.0, 3.0]]).log_softmax(-1)
    with pytest.raises(ValueError, match="teacher cache"):
        _ = collect_top1_flips(topk_of(logprobs, 4), logprobs)


def test_rebuild_reuses_shard_and_mismatch_raises(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    key = _build(builder)
    shard_file = tmp_path / key / f"{_SHARD}.safetensors"
    mtime = shard_file.stat().st_mtime_ns
    assert _build(builder) == key
    assert shard_file.stat().st_mtime_ns == mtime
    other = TeacherCacheBuilder(tmp_path, _fake_chunks, {_SHARD: [(1, 2, 3)]}, 8)
    foreign = tmp_path / _build(other) / f"{_SHARD}.safetensors"
    _ = shard_file.write_bytes(foreign.read_bytes())  # a shard copied in under the wrong key
    with pytest.raises(CacheMismatch):
        _ = _build(builder)


def test_different_token_ids_get_a_different_key(tmp_path: Path) -> None:
    truncated = TeacherCacheBuilder(tmp_path, _fake_chunks, {_SHARD: [(1, 2), (4, 5)]}, 8)
    assert _build(truncated) != _build(_builder(tmp_path))


def test_a_killed_write_leaves_no_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _die(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(
        "llm_quantization_quality_eval.adapters.teacher.teacher_cache.os.replace", _die
    )
    builder = _builder(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        _ = _build(builder)
    assert not list(tmp_path.rglob("*.safetensors"))


def test_load_shard_refuses_a_cache_built_on_other_gdn_kernels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = "llm_quantization_quality_eval.adapters.teacher.teacher_cache.gdn_kernel_path"
    monkeypatch.setattr(target, lambda: "gdn=torch,conv=torch")
    builder = _builder(tmp_path)
    key = _build(builder)
    cache = builder.lookup(key)
    assert len(load_shard(cache, _SHARD, _PROMPTS)) == len(_PROMPTS)
    monkeypatch.setattr(target, lambda: "gdn=fla,conv=causal_conv1d")
    with pytest.raises(CacheMismatch, match="GDN kernels"):
        _ = load_shard(cache, _SHARD, _PROMPTS)
    with pytest.raises(CacheMismatch, match="GDN kernels"):
        _ = _build(builder)


def test_gdn_kernel_path_names_both_ops() -> None:
    gdn, conv = gdn_kernel_path().split(",")
    assert gdn in {"gdn=fla", "gdn=torch"}
    assert conv in {"conv=causal_conv1d", "conv=torch"}


@pytest.mark.parametrize("damage", [b"", b"not a safetensors file", b"\x00" * 64])
def test_load_shard_turns_a_malformed_shard_into_a_cache_mismatch(
    tmp_path: Path, damage: bytes
) -> None:
    builder = _builder(tmp_path)
    cache = builder.lookup(_build(builder))
    _ = (cache.root / f"{_SHARD}.safetensors").write_bytes(damage)
    with pytest.raises(CacheMismatch):
        _ = load_shard(cache, _SHARD, _PROMPTS)


def test_load_shard_refuses_a_cache_with_a_different_top_k(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    cache = builder.lookup(_build(builder))
    wider = TeacherCache(cache.key, cache.root, cache.top_k * 2)
    with pytest.raises(CacheMismatch):
        _ = load_shard(wider, _SHARD, _PROMPTS)


def test_load_shard_refuses_a_cache_built_from_other_tokens(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    cache = builder.lookup(_build(builder))
    with pytest.raises(CacheMismatch, match="rebuild"):
        _ = load_shard(cache, _SHARD, _PROMPTS[:1])  # the probe lost a row, the cache did not


def test_rounding_noise_in_the_tail_gives_no_kl() -> None:
    logprobs = _fake_teacher(torch.tensor([[1, 2, 3]]))
    cached = topk_of(logprobs, 4)
    noisy = CachedPosition(cached.ids, cached.logprobs, torch.full((3,), 5e-7))
    kl, _ = topk_kl(noisy, logprobs)
    assert kl.abs().max().item() < 1e-6


def test_chunked_build_and_kl_match_the_whole_prompt(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    cached = load_shard(builder.lookup(_build(builder)), _SHARD, _PROMPTS)[1]
    ids = torch.tensor([[4, 5, 6, 7]])
    whole = topk_of(_fake_teacher(ids), 8)
    assert torch.equal(cached.ids, whole.ids)
    assert torch.equal(cached.tail, whole.tail)
    student = _fake_teacher(torch.tensor([[9, 9, 9, 9]]))
    chunked_kl, chunked_agree = chunked_topk_kl(cached, [student[:3], student[3:]])
    kl, agree = topk_kl(cached, student)
    assert torch.allclose(chunked_kl, kl)
    assert torch.equal(chunked_agree, agree)


def test_chunked_prompt_scores_match_the_whole_prompt() -> None:
    """per-chunk KL, top-1, flips and NLL equal the [T, V] forms, flip positions prompt-absolute."""
    gen = torch.Generator().manual_seed(17734)
    ids = (3, 7, 1, 9, 4, 2, 8)
    teacher = topk_of(torch.randn(len(ids), _VOCAB, generator=gen).log_softmax(-1), 8)
    student = torch.randn(len(ids), _VOCAB, generator=gen).log_softmax(-1)
    got = chunked_prompt_scores(teacher, ids, [student[:3], student[3:5], student[5:]])
    kl, agree = topk_kl(teacher, student)
    assert torch.allclose(got.kl, kl)
    assert torch.equal(got.agree, agree)
    assert torch.equal(got.nll, token_nll(student[:-1], torch.tensor(ids[1:])))
    whole = collect_top1_flips(teacher, student)
    assert len(whole["position"]) > 1
    assert got.flips == whole


def test_chunked_prompt_scores_refuse_missing_positions() -> None:
    cached = topk_of(_fake_teacher(torch.tensor([[1, 2, 3]])), 4)
    with pytest.raises(ValueError, match="positions"):
        _ = chunked_prompt_scores(cached, (1, 2, 3), [_fake_teacher(torch.tensor([[1, 2]]))])


def test_chunked_topk_kl_refuses_missing_positions() -> None:
    cached = topk_of(_fake_teacher(torch.tensor([[1, 2, 3]])), 4)
    with pytest.raises(ValueError, match="positions"):
        _ = chunked_topk_kl(cached, [_fake_teacher(torch.tensor([[1, 2]]))])


def test_topk_kl_refuses_a_position_count_mismatch() -> None:
    cached = topk_of(_fake_teacher(torch.tensor([[1, 2, 3]])), 4)
    with pytest.raises(ValueError, match="positions"):
        _ = topk_kl(cached, _fake_teacher(torch.tensor([[1, 2]])))


def test_lookup_of_missing_key_raises(tmp_path: Path) -> None:
    with pytest.raises(NoTeacherCache):
        _ = _builder(tmp_path).lookup(CacheKey("absent"))
