# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# (safetensors' safe_open handle ships untyped)
"""BF16 teacher cache: top-k log-probs plus tail mass per position.

One safetensors file per shard under `<root>/<key>/`, tensors `<i>.ids`, `<i>.logprobs`, `<i>.tail`
per prompt i; the file metadata holds the identity fields, so a stale shard raises CacheMismatch
instead of being reused. `topk_kl` scores a student against a cached shard over the teacher's top-k
plus one tail bucket, which is exact when teacher and student are the same distribution.
"""

import functools
import hashlib
import importlib
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from llm_quantization_quality_eval.adapters.platform.atomic_write import (
    partial_path,
    sweep_dead_partials,
)
from llm_quantization_quality_eval.core.scoring.divergence import (
    TAIL_FLOOR,
    CachedPosition,
    topk_kl,
    topk_of,
)
from llm_quantization_quality_eval.core.scoring.judge_errors import CacheMismatch, NoTeacherCache
from llm_quantization_quality_eval.core.scoring.judge_models import (
    CacheKey,
    ShardId,
    TeacherCache,
    TeacherIdentity,
    TokenIds,
)

__all__ = [
    "ChunkedPromptScores",
    "FlipColumn",
    "TeacherCacheBuilder",
    "chunked_prompt_scores",
    "collect_top1_flips",
    "gdn_kernel_path",
    "load_shard",
    "topk_rkl",
]

# token ids [1, T] -> log-probs [T, V] float32, in consecutive position chunks (long prompts)
LogProbFn = Callable[[torch.Tensor], Iterable[torch.Tensor]]

_GDN_KERNEL = "gdn_kernel"
# checksum of the tensor bytes, so flipped data is refused; older shards carry none and pass
_TENSORS_SHA256 = "tensors_sha256"
_ID_DIMS = 2  # a position's ids are [tokens, top_k]


def tokens_digest(prompts: Sequence[Sequence[int]]) -> str:
    """Full SHA-256 of the token ids as canonical JSON, so a list and a tuple of ids hash alike."""
    return hashlib.sha256(json.dumps([list(p) for p in prompts]).encode()).hexdigest()


_FLIP_TOP = 5
FlipColumn = list[int] | list[float] | list[list[int]] | list[list[float]]


def collect_top1_flips(
    teacher: CachedPosition, student_logprobs: torch.Tensor
) -> dict[str, FlipColumn]:
    """The positions where `topk_kl` counts no top-1 agreement, as columns.

    Per flip: the BF16 top-1 id, the student's top-1 id, BF16 p1 and margin p1 - p2 (from the cached top-k),
    and the student's probabilities of the BF16 token and of its own top-1; plus both sides' top-5 ids and
    log-probs (how strong the flip is). Needs a cache with top_k >= 5."""
    if teacher.ids.shape[0] != student_logprobs.shape[0] or teacher.ids.shape[1] < _FLIP_TOP:
        raise ValueError(
            f"teacher cache {tuple(teacher.ids.shape)} for {student_logprobs.shape[0]} student positions"
        )
    top_q, top_id = student_logprobs.max(-1)
    q_bf16 = student_logprobs.gather(-1, teacher.ids[:, :1]).squeeze(-1)
    flipped = (q_bf16 < top_q).nonzero().squeeze(-1)  # the tie-aware complement of topk_kl's agree
    p = teacher.logprobs[flipped, :2].double().exp()
    quant_lp, quant_ids = student_logprobs[flipped].topk(_FLIP_TOP, dim=-1)
    return {
        "bf16_top5_id": teacher.ids[flipped, :_FLIP_TOP].tolist(),
        "bf16_top5_logprob": teacher.logprobs[flipped, :_FLIP_TOP].tolist(),
        "quant_top5_id": quant_ids.tolist(),
        "quant_top5_logprob": quant_lp.tolist(),
        "position": flipped.tolist(),
        "bf16_id": teacher.ids[flipped, 0].tolist(),
        "quant_id": top_id[flipped].tolist(),
        "bf16_p1": p[:, 0].tolist(),
        "bf16_margin": (p[:, 0] - p[:, 1]).tolist(),
        "quant_p_bf16": q_bf16[flipped].double().exp().tolist(),
        "quant_p_top": top_q[flipped].double().exp().tolist(),
    }


def topk_rkl(teacher: CachedPosition, student_logprobs: torch.Tensor) -> torch.Tensor:
    """Per-position reverse KL(student || teacher) over the teacher's top-k + one lumped tail bin.

    The teacher is known off its top-k only as the tail mass, so the tail bin lumps both sides; by the
    log-sum inequality this is a lower bound on the full-vocab reverse KL, exact when k is the vocab."""
    if teacher.ids.shape[0] != student_logprobs.shape[0]:
        raise ValueError(
            f"teacher cache has {teacher.ids.shape[0]} positions, student {student_logprobs.shape[0]}"
        )
    p_top = teacher.logprobs.double()
    q_top = student_logprobs.gather(-1, teacher.ids).double()
    head = (q_top.exp() * (q_top - p_top)).sum(-1)
    p_tail = teacher.tail.double().clamp_min(TAIL_FLOOR)
    q_tail = 1.0 - q_top.exp().sum(-1)
    tail = torch.where(
        q_tail > TAIL_FLOOR, q_tail * (q_tail.clamp_min(TAIL_FLOOR).log() - p_tail.log()), 0.0
    )
    return (head + tail).clamp_min(0.0)


@dataclass(frozen=True)
class ChunkedPromptScores:
    """One prompt's per-position KL and top-1 agreement [T], next-token NLL [T-1] and top-1 flips."""

    kl: torch.Tensor
    agree: torch.Tensor
    nll: torch.Tensor
    flips: dict[str, FlipColumn]


def chunked_prompt_scores(
    teacher: CachedPosition, token_ids: TokenIds, student_chunks: Iterable[torch.Tensor]
) -> ChunkedPromptScores:
    """`topk_kl`, `collect_top1_flips` and next-token NLL over student log-probs in consecutive position chunks,
    never holding [T, V]: a 16k-token trace is ~16 GB of fp32 log-probs (systemd-oomd kills)."""
    kls: list[torch.Tensor] = []
    agrees: list[torch.Tensor] = []
    nlls: list[torch.Tensor] = []
    flips: dict[str, list[object]] = {}
    start = 0
    for chunk in student_chunks:
        end = start + chunk.shape[0]
        part = CachedPosition(
            *(t[start:end].to(chunk.device) for t in (teacher.ids, teacher.logprobs, teacher.tail))
        )
        kl, agree = topk_kl(part, chunk)
        kls.append(kl.cpu())
        agrees.append(agree.cpu())
        # position t predicts token t+1; the prompt's last position has no target
        targets = torch.tensor(
            token_ids[start + 1 : end + 1], dtype=torch.long, device=chunk.device
        )
        nlls.append(
            -chunk[: targets.numel()].gather(-1, targets.unsqueeze(-1)).squeeze(-1).double().cpu()
        )
        for column, values in collect_top1_flips(part, chunk).items():
            shifted = [cast(int, p) + start for p in values] if column == "position" else values
            flips.setdefault(column, []).extend(shifted)
        start = end
    if start != teacher.ids.shape[0] or start != len(token_ids):
        raise ValueError(
            f"teacher cache has {teacher.ids.shape[0]} positions, prompt {len(token_ids)}, student chunks {start}"
        )
    columns = {k: cast(FlipColumn, v) for k, v in flips.items()}
    return ChunkedPromptScores(torch.cat(kls), torch.cat(agrees), torch.cat(nlls), columns)


@functools.cache
def gdn_kernel_path() -> str:
    """The GDN kernels transformers' Qwen3.5 runs in this process: FLA and causal-conv1d when they import,
    else its torch reference per op (hub_kernels.use_kernel_func_from_hub_with_fallback). The two paths
    differ by ~9e-4 KL, so a cache and its student must share one."""
    picked: list[str] = []
    for op, package in (("gdn", "fla"), ("conv", "causal_conv1d")):
        try:
            _ = importlib.import_module(package)
            picked.append(f"{op}={package}")
        except (ImportError, OSError):
            picked.append(f"{op}=torch")
    return ",".join(picked)


def _check_gdn_kernel(path: Path, metadata: Mapping[str, str]) -> None:
    """Refuse a shard built on another GDN kernel path; older shards carry none and pass."""
    stored = metadata.get(_GDN_KERNEL)
    if stored is not None and stored != gdn_kernel_path():
        raise CacheMismatch(
            f"{path}: built on GDN kernels {stored}, this process runs {gdn_kernel_path()};"
            + " score in a venv with the same kernels or rebuild the cache"
        )


def _tensors_digest(tensors: Mapping[str, torch.Tensor]) -> str:
    """SHA-256 over every tensor's name, dtype, shape and raw bytes, in name order."""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name].contiguous()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _read_shard(
    path: Path, *, with_tensors: bool
) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    """The shard's metadata (and tensors); a damaged file is a CacheMismatch, not a raw error."""
    try:
        with safe_open(str(path), framework="pt") as handle:
            metadata = cast(dict[str, str], dict(handle.metadata() or {}))
            names = cast(list[str], list(handle.keys())) if with_tensors else []
            tensors = {name: cast(torch.Tensor, handle.get_tensor(name)) for name in names}
    except (SafetensorError, OSError, RuntimeError) as err:
        raise CacheMismatch(f"{path}: damaged shard ({err}); delete it and rebuild") from err
    return metadata, tensors


def _positions_of(
    path: Path, metadata: dict[str, str], tensors: dict[str, torch.Tensor]
) -> list[CachedPosition]:
    """The shard's positions; a missing key or inconsistent shapes are a CacheMismatch."""
    try:
        count = int(metadata["prompts"])
        positions = [
            CachedPosition(tensors[f"{i}.ids"], tensors[f"{i}.logprobs"], tensors[f"{i}.tail"])
            for i in range(count)
        ]
    except (KeyError, ValueError) as err:
        raise CacheMismatch(
            f"{path}: malformed shard, missing or bad {err}; delete and rebuild"
        ) from err
    for i, p in enumerate(positions):
        if (
            p.ids.ndim != _ID_DIMS
            or p.ids.shape != p.logprobs.shape
            or p.tail.shape[0] != p.ids.shape[0]
        ):
            raise CacheMismatch(
                f"{path}: prompt {i} has ids {tuple(p.ids.shape)}, logprobs {tuple(p.logprobs.shape)}"
                + f", tail {tuple(p.tail.shape)}; delete and rebuild"
            )
    return positions


def load_shard(
    cache: TeacherCache, shard: ShardId, prompts: Sequence[Sequence[int]]
) -> list[CachedPosition]:
    """The cached shard, refused up front unless it was built from exactly `prompts` (a purged
    probe scored against its pre-purge cache failed only mid-run on a position count)."""
    path = cache.root / f"{shard}.safetensors"
    if not path.is_file():
        raise NoTeacherCache(f"no shard {shard} in teacher cache {cache.root}")
    metadata, tensors = _read_shard(path, with_tensors=True)
    _check_gdn_kernel(path, metadata)
    stored = metadata.get("tokens_sha256", "unrecorded")
    if stored != tokens_digest(prompts):
        raise CacheMismatch(
            f"{path}: built from tokens {stored[:16]}, the probe is {tokens_digest(prompts)[:16]};"
            + " rebuild the cache for this probe with llm_quantization_quality_eval.cli.quantize.bf16_baseline"
        )
    stored_data = metadata.get(_TENSORS_SHA256)
    if stored_data is not None and stored_data != _tensors_digest(tensors):
        raise CacheMismatch(f"{path}: tensor bytes do not match their checksum; delete and rebuild")
    positions = _positions_of(path, metadata, tensors)
    wrong_k = [i for i, p in enumerate(positions) if p.ids.shape[1] != cache.top_k]
    if wrong_k:
        raise CacheMismatch(
            f"{path}: prompts {wrong_k[:5]} do not hold top_k={cache.top_k} entries per position"
        )
    return positions


class TeacherCacheBuilder:
    """TeacherCachePort over an in-process teacher; `shards` maps each shard to its tokenized prompts."""

    def __init__(
        self, root: Path, teacher: LogProbFn, shards: Mapping[ShardId, list[TokenIds]], top_k: int
    ) -> None:
        self._root: Path = root
        self._teacher: LogProbFn = teacher
        self._shards: Mapping[ShardId, list[TokenIds]] = shards
        self._top_k: int = top_k

    def _identity(
        self, teacher: TeacherIdentity, shard: ShardId
    ) -> tuple[CacheKey, dict[str, str]]:
        # the token ids pin what corpus_version may not: truncation length and tokenizer drift
        tokens_sha256 = tokens_digest(self._shards[shard])
        identity = {
            "model": teacher.model,
            "corpus_version": teacher.corpus_version,
            "tokenizer_hash": teacher.tokenizer_hash,
            "model_hash": teacher.model_hash,
            "top_k": str(self._top_k),
            "tokens_sha256": tokens_sha256,
        }
        key = CacheKey(hashlib.sha256(repr(sorted(identity.items())).encode()).hexdigest()[:16])
        return key, identity

    def key_for(self, teacher: TeacherIdentity, shard: ShardId) -> CacheKey:
        """The key `build` would use, without forwarding or writing anything."""
        return self._identity(teacher, shard)[0]

    def build(self, teacher: TeacherIdentity, shard: ShardId) -> CacheKey:
        prompts = self._shards[shard]
        key, identity = self._identity(teacher, shard)
        path = self._root / key / f"{shard}.safetensors"
        if path.is_file():
            self._check_identity(path, identity, len(prompts))
            return key
        tensors: dict[str, torch.Tensor] = {}
        with torch.inference_mode():
            for i, ids in enumerate(prompts):
                chunks = [topk_of(c, self._top_k) for c in self._teacher(torch.tensor([ids]))]
                cached = CachedPosition(
                    torch.cat([c.ids for c in chunks]).cpu(),
                    torch.cat([c.logprobs for c in chunks]).cpu(),
                    torch.cat([c.tail for c in chunks]).cpu(),
                )
                tensors |= {
                    f"{i}.ids": cached.ids,
                    f"{i}.logprobs": cached.logprobs,
                    f"{i}.tail": cached.tail,
                }
        path.parent.mkdir(parents=True, exist_ok=True)
        # temp then rename: a killed write must not leave a shard that is_file() would accept
        partial = partial_path(path)
        # the kernel path stays out of the key: older shards keep their key
        metadata = identity | {
            "prompts": str(len(prompts)),
            _GDN_KERNEL: gdn_kernel_path(),
            _TENSORS_SHA256: _tensors_digest(tensors),
        }
        try:
            save_file(tensors, str(partial), metadata=metadata)
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
        sweep_dead_partials(path)
        return key

    def lookup(self, key: CacheKey) -> TeacherCache:
        root = self._root / key
        if not root.is_dir():
            raise NoTeacherCache(f"no teacher cache {key} under {self._root}")
        return TeacherCache(key, root, self._top_k)

    @staticmethod
    def _check_identity(path: Path, identity: dict[str, str], prompts: int) -> None:
        stored, _ = _read_shard(path, with_tensors=False)
        _check_gdn_kernel(path, stored)
        _ = stored.pop(_GDN_KERNEL, None)
        _ = stored.pop(_TENSORS_SHA256, None)
        expected = identity | {"prompts": str(prompts)}
        if stored != expected:
            raise CacheMismatch(f"{path}: stored {stored} != run {expected}")
