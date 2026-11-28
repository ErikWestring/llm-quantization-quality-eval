"""DivergenceMeter arithmetic. Pure.

Teacher-forced KL of the teacher against a build over the teacher's cached top tokens plus the tail
mass outside them.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from llm_quantization_quality_eval.core.scoring.bootstrap_ci import TooFewSubsets, bootstrap_mean_ci
from llm_quantization_quality_eval.core.scoring.judge_models import KlTop1

__all__ = [
    "TAIL_FLOOR",
    "CachedPosition",
    "TokenPosition",
    "chunked_topk_kl",
    "full_kl",
    "meter",
    "same_top",
    "token_kl",
    "token_nll",
    "token_top1",
    "topk_kl",
    "topk_of",
]

# Tail mass below this is float32 rounding of the cached top-k sum, not real mass: a floor of 1e-12
# turned that noise into ~3e-6 of spurious KL, which trips the 1e-6 identity gate.
TAIL_FLOOR = 1e-6


@dataclass(frozen=True)
class TokenPosition:
    """One position: the teacher's cached top-token probabilities, the build's log-probs on the same
    ids, and the build's highest log-prob over the whole vocabulary (for top-1)."""

    teacher_probs: tuple[float, ...]
    student_logprobs: tuple[float, ...]
    student_max_logprob: float

    def __post_init__(self) -> None:
        if not self.teacher_probs:
            raise ValueError("a position needs at least one cached token")
        if len(self.teacher_probs) != len(self.student_logprobs):
            raise ValueError(
                f"{len(self.teacher_probs)} teacher probs for {len(self.student_logprobs)} student logprobs"
            )
        if sum(self.teacher_probs) > 1 + 1e-6 or min(self.teacher_probs) < 0:
            raise ValueError(f"teacher probs are not a sub-distribution: {self.teacher_probs}")
        if self.student_max_logprob < max(self.student_logprobs):
            raise ValueError(
                f"student max log-prob {self.student_max_logprob} is below a cached one"
            )

    @property
    def captured_mass(self) -> float:
        return sum(self.teacher_probs)


_F64 = np.dtype[np.float64]


@dataclass(frozen=True)
class _Batch:
    """N positions padded to the widest k: absent slots hold teacher prob 0, student log-prob -inf."""

    probs: np.ndarray[tuple[int, int], _F64]
    logprobs: np.ndarray[tuple[int, int], _F64]
    max_logprobs: np.ndarray[tuple[int], _F64]

    @classmethod
    def of(cls, positions: Sequence[TokenPosition]) -> "_Batch":
        width = max(len(p.teacher_probs) for p in positions)
        probs = np.zeros((len(positions), width), dtype=np.float64)
        logprobs = np.full((len(positions), width), -np.inf, dtype=np.float64)
        for i, p in enumerate(positions):
            probs[i, : len(p.teacher_probs)] = p.teacher_probs
            logprobs[i, : len(p.student_logprobs)] = p.student_logprobs
        max_lp = np.array([p.student_max_logprob for p in positions], dtype=np.float64)
        return cls(probs, logprobs, max_lp)

    def kls(self) -> np.ndarray[tuple[int], _F64]:
        """KL(teacher || build) per position over the cached tokens plus one tail bucket, >= 0."""
        held = self.probs > 0
        safe_p = np.where(held, self.probs, 1.0)
        safe_lp = np.where(held, self.logprobs, 0.0)
        kl = np.where(held, self.probs * (np.log(safe_p) - safe_lp), 0.0).sum(axis=1)
        teacher_tail = 1.0 - self.probs.sum(axis=1)
        student_tail = np.maximum(1.0 - np.exp(self.logprobs).sum(axis=1), TAIL_FLOOR)
        has_tail = teacher_tail > TAIL_FLOOR
        safe_tail = np.where(has_tail, teacher_tail, 1.0)
        kl += np.where(has_tail, teacher_tail * np.log(safe_tail / student_tail), 0.0)
        return np.maximum(kl, 0.0)

    def top1(self) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        """Teacher's top token ties or beats the build's whole-vocabulary max (BF16 ties are common)."""
        best = self.probs.argmax(axis=1)
        return self.logprobs[np.arange(len(best)), best] >= self.max_logprobs


def token_kl(position: TokenPosition) -> float:
    """KL(teacher || build) over the cached tokens plus one tail bucket; never negative."""
    return float(_Batch.of([position]).kls().sum())


def token_top1(position: TokenPosition) -> bool:
    """True when the teacher's top token ties or beats every token of the build's whole vocabulary.

    Tie-aware: BF16 logits tie often at the top, and argmax and topk may break a tie differently.
    """
    return bool(np.all(_Batch.of([position]).top1()))


def meter(docs: Sequence[Sequence[TokenPosition]], low_mass_min: float) -> KlTop1:
    """Mean token KL and top-1 agreement over all positions of all docs.

    `low_mass_share` is the share of positions whose captured teacher mass is below `low_mass_min`.
    Raise ValueError on no positions.
    """
    positions = [position for doc in docs for position in doc]
    if not positions:
        raise ValueError("no token positions to measure")
    batch = _Batch.of(positions)
    kls = batch.kls()
    lengths = np.array([len(doc) for doc in docs if doc], dtype=np.int64)
    kl_lo, kl_hi = _kl_interval(kls, lengths)
    return KlTop1(
        kl=float(kls.mean()),
        top1=float(batch.top1().mean()),
        n_tokens=len(positions),
        n_docs=len(docs),
        low_mass_share=float((batch.probs.sum(axis=1) < low_mass_min).mean()),
        kl_lo=kl_lo,
        kl_hi=kl_hi,
    )


def _kl_interval(
    kls: np.ndarray[tuple[int], _F64],
    lengths: np.ndarray[tuple[int], np.dtype[np.int64]],
) -> tuple[float, float]:
    """BCa interval of the token-weighted mean KL, docs resampled whole.

    `kls` holds every position's KL in doc order, `lengths` each non-empty doc's position count.
    Under MIN_SUBSETS docs no trustworthy interval exists, so it is the vacuous [0, inf):
    the classifier then reports too few items instead of a false certainty.
    """
    sums = np.add.reduceat(kls, np.concatenate(([0], np.cumsum(lengths)[:-1])))
    weights = lengths.astype(np.float64)
    try:
        return bootstrap_mean_ci(sums, weights).bounds
    except TooFewSubsets:
        return 0.0, math.inf


@dataclass(frozen=True)
class CachedPosition:
    """One prompt's cached teacher: ids [T, k] int64, logprobs [T, k] and tail mass [T] float32."""

    ids: torch.Tensor
    logprobs: torch.Tensor
    tail: torch.Tensor


def topk_of(logprobs: torch.Tensor, top_k: int) -> CachedPosition:
    values, ids = logprobs.topk(top_k, dim=-1)
    tail = (1.0 - values.double().exp().sum(-1)).clamp_min(0.0).float()
    return CachedPosition(ids, values.float(), tail)


def topk_kl(
    teacher: CachedPosition, student_logprobs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position KL(teacher || student) over top-k + tail, and top-1 agreement (bool [T]).

    The vectorised form of core.divergence token_kl and token_top1; the two must agree."""
    if teacher.ids.shape[0] != student_logprobs.shape[0]:
        raise ValueError(
            f"teacher cache has {teacher.ids.shape[0]} positions, student {student_logprobs.shape[0]}"
        )
    vocab = student_logprobs.shape[-1]
    if teacher.ids.numel() and int(teacher.ids.max()) >= vocab:
        raise ValueError(
            f"teacher token id {int(teacher.ids.max())} is outside the student's vocabulary of"
            + f" {vocab}: the quant and the reference use different vocabularies"
        )
    p_top = teacher.logprobs.double()
    q_top = student_logprobs.gather(-1, teacher.ids).double()
    head = (p_top.exp() * (p_top - q_top)).sum(-1)
    p_tail = teacher.tail.double()
    q_tail = (1.0 - q_top.exp().sum(-1)).clamp_min(TAIL_FLOOR)
    tail = torch.where(
        p_tail > TAIL_FLOOR, p_tail * (p_tail.clamp_min(TAIL_FLOOR).log() - q_tail.log()), 0.0
    )
    # tie-aware on both sides: BF16 logits tie often at the top, and topk picks one id of a tied
    # teacher top by index, so any teacher id tied for the top that is a student argmax agrees
    teacher_tied_top = teacher.logprobs >= teacher.logprobs.max(-1, keepdim=True).values
    student_at_ids = student_logprobs.gather(-1, teacher.ids)
    student_max = student_logprobs.max(-1, keepdim=True).values
    agree = (teacher_tied_top & (student_at_ids >= student_max)).any(-1)
    return (head + tail).clamp_min(0.0), agree


def chunked_topk_kl(
    teacher: CachedPosition, student_chunks: Iterable[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """`topk_kl` over student log-probs that arrive in consecutive position chunks."""
    kls: list[torch.Tensor] = []
    agrees: list[torch.Tensor] = []
    start = 0
    for chunk in student_chunks:
        end = start + chunk.shape[0]
        # the cache slice goes to the chunk's device: moving a [chunk, vocab] chunk would cost GBs
        part = CachedPosition(
            teacher.ids[start:end].to(chunk.device),
            teacher.logprobs[start:end].to(chunk.device),
            teacher.tail[start:end].to(chunk.device),
        )
        kl, agree = topk_kl(part, chunk)
        kls.append(kl.cpu())
        agrees.append(agree.cpu())
        start = end
    if start != teacher.ids.shape[0]:
        raise ValueError(
            f"teacher cache has {teacher.ids.shape[0]} positions, student chunks {start}"
        )
    return torch.cat(kls), torch.cat(agrees)


def same_top(teacher_top1_ids: torch.Tensor, student_logprobs: torch.Tensor) -> torch.Tensor:
    """Tie-aware top-1 agreement (bool [T]): the teacher's top token is a student argmax."""
    chosen = student_logprobs.gather(-1, teacher_top1_ids.reshape(-1, 1)).squeeze(-1)
    return chosen >= student_logprobs.max(-1).values


def token_nll(logprobs: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of each target id under log-probs [T, V] (float64 [T])."""
    if logprobs.shape[0] != target_ids.shape[0]:
        raise ValueError(f"{logprobs.shape[0]} positions, {target_ids.shape[0]} targets")
    return -logprobs.gather(-1, target_ids.reshape(-1, 1)).squeeze(-1).double()


def full_kl(teacher_logprobs: torch.Tensor, student_logprobs: torch.Tensor) -> torch.Tensor:
    """Exact per-position KL(teacher || student) over the whole vocabulary: the reference that
    `topk_kl` approximates, used by the exact check and the property tests.

    Runs per chunk of positions: the float64 temporaries of a whole [T, V] window are several
    times its size (about 12 GiB of host RAM for 2k positions of a 248k vocabulary). Each row is
    reduced on its own, so the chunking does not change a value."""
    if teacher_logprobs.shape != student_logprobs.shape:
        raise ValueError(f"shapes {teacher_logprobs.shape} and {student_logprobs.shape} differ")
    parts = [
        _full_kl_rows(
            teacher_logprobs[start : start + _FULL_KL_ROWS],
            student_logprobs[start : start + _FULL_KL_ROWS],
        )
        for start in range(0, teacher_logprobs.shape[0], _FULL_KL_ROWS)
    ]
    return torch.cat(parts) if parts else teacher_logprobs.new_zeros(0, dtype=torch.float64)


_FULL_KL_ROWS = 64


def _full_kl_rows(teacher_logprobs: torch.Tensor, student_logprobs: torch.Tensor) -> torch.Tensor:
    p = teacher_logprobs.double()
    terms = p.exp() * (p - student_logprobs.double())
    # A slot the teacher gives zero mass contributes nothing; 0 * -inf would be NaN.
    # No clamp at zero: rounding noise stays two-sided, so the A/A floor can read about 0.
    return torch.where(torch.isinf(p), torch.zeros_like(terms), terms).sum(-1)
