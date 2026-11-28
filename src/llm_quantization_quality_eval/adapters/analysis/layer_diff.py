"""Layer diff: per-block local and propagated output error of a quantized build.

Two cache-free forwards per probe prompt, streaming: nothing but running error totals and the BF16
block outputs is kept. During the BF16 forward each block's hook runs the build's twin block on
that same input, which is the block's local error. The quantized build run freely gives the
propagated error (local plus everything upstream). Errors are total relative L2 over all probe
tokens. A GDN block without a cache starts from a zero recurrent
state, so its response to a recorded input is exact. The result carries the probe and
checkpoint hashes, and `check_fresh` refuses a measurement taken on other inputs.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from math import sqrt
from typing import cast

import torch

from llm_quantization_quality_eval.core.platform.errors import StaleMeasurement
from llm_quantization_quality_eval.core.scoring.judge_models import TokenIds

__all__ = [
    "BLOCK_SUFFIXES",
    "LOCAL",
    "LOCAL_COS",
    "PROPAGATED",
    "PROPAGATED_COS",
    "LayerDiff",
    "block_output",
    "check_fresh",
    "measure_layer_diff",
    "measure_linear_diff",
    "top_modules",
]

# decoder sub-blocks whose output joins the residual stream
BLOCK_SUFFIXES = (".linear_attn", ".self_attn", ".mlp")
LOCAL = "local_rel_l2"
PROPAGATED = "propagated_rel_l2"
# mean over tokens of the cosine between the quantized and BF16 output vectors: direction error,
# which rel-L2 mixes with magnitude error (rel-MSE and SNR are monotone in rel-L2, so not kept)
LOCAL_COS = "local_mean_cos"
PROPAGATED_COS = "propagated_mean_cos"

_PostHook = Callable[[torch.nn.Module, tuple[object, ...], dict[str, object], object], None]


@dataclass(frozen=True)
class LayerDiff:
    probe_sha: str
    source_sha: str
    build_sha: str
    per_module: dict[str, dict[str, float]]
    per_linear: dict[str, dict[str, float]]
    # decoder layer index -> KL when only that layer comes from the build; empty if not measurable
    swap_kl: dict[int, float] = field(default_factory=dict)


@dataclass
class _Err:
    """Running totals of one output stream against its BF16 target."""

    ref_sq: float = 0.0
    err_sq: float = 0.0
    cos_sum: float = 0.0
    tokens: int = 0

    def add(self, target: torch.Tensor, out: torch.Tensor) -> None:
        ref = target.float().reshape(-1, target.shape[-1])
        got = out.float().reshape(ref.shape)
        self.ref_sq += ref.pow(2).sum().item()
        self.err_sq += (got - ref).pow(2).sum().item()
        self.cos_sum += torch.nn.functional.cosine_similarity(got, ref, dim=-1).sum().item()
        self.tokens += ref.shape[0]

    def rel_l2(self) -> float:
        if self.ref_sq == 0.0:
            raise ValueError("the reference output is all zeros: relative error is undefined")
        return sqrt(self.err_sq / self.ref_sq)

    def mean_cos(self) -> float:
        return self.cos_sum / self.tokens


def _named(model: torch.nn.Module) -> Iterator[tuple[str, torch.nn.Module]]:
    return cast(Iterator[tuple[str, torch.nn.Module]], model.named_modules())


def _blocks(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {name: module for name, module in _named(model) if name.endswith(BLOCK_SUFFIXES)}


def _linears(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """Every Linear inside a decoder sub-block (lm_head and the vision tower excluded)."""
    return {
        name: module
        for name, module in _named(model)
        if isinstance(module, torch.nn.Linear)
        and any(f"{suffix}." in f"{name}." for suffix in BLOCK_SUFFIXES)
    }


def _named_like(model: torch.nn.Module, names: Iterable[str]) -> dict[str, torch.nn.Module]:
    """The modules of `model` that carry one of `names`, whatever their class."""
    wanted = set(names)
    return {name: module for name, module in _named(model) if name in wanted}


def block_output(out: object) -> torch.Tensor:
    return cast(torch.Tensor, cast(tuple[object, ...], out)[0] if isinstance(out, tuple) else out)


def _twins(
    reference: torch.nn.Module,
    quantized: torch.nn.Module,
    select: Callable[[torch.nn.Module], dict[str, torch.nn.Module]],
) -> dict[str, torch.nn.Module]:
    """The build's module for each selected module of the reference, matched by name."""
    wanted = select(reference)
    twins = _named_like(quantized, wanted)
    missing = sorted(wanted.keys() - twins.keys())
    if missing:
        raise ValueError(f"quantized forward never reached reference modules {missing[:3]}")
    return twins


def _run(model: torch.nn.Module, token_ids: torch.Tensor) -> None:
    with torch.inference_mode():
        device = next(model.parameters()).device
        # the module outputs are all that is read: one logit row, not a [T, vocab] matrix
        _ = cast(object, model(input_ids=token_ids.to(device), use_cache=False, logits_to_keep=1))


def _forward(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    modules: Iterable[tuple[str, torch.nn.Module]],
    make_hook: Callable[[str], _PostHook],
) -> None:
    """One cache-free forward with a post-hook on each module; modules the forward never reaches
    (a vision tower on a text-only probe) simply never fire."""
    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        for name, module in modules:
            handles.append(module.register_forward_hook(make_hook(name), with_kwargs=True))
        _run(model, token_ids)
    finally:
        for handle in handles:
            handle.remove()


def _warm_up(quantized: torch.nn.Module, prompt: TokenIds) -> None:
    """A packed build may decompress its weights on its first model-level forward (compressed-tensors
    does); its modules are called directly here, so that forward must have happened."""
    _run(quantized, torch.tensor([prompt]))


def _local_hook(
    twins: dict[str, torch.nn.Module],
    errs: dict[str, _Err],
    outputs: dict[str, torch.Tensor] | None,
) -> Callable[[str], _PostHook]:
    """Hook for the reference's forward: the build's twin runs on the reference's own input right
    there, so nothing but the running error totals (and optionally the output) is kept."""

    def make(name: str) -> _PostHook:
        def hook(
            _m: torch.nn.Module, args: tuple[object, ...], kwargs: dict[str, object], out: object
        ) -> None:
            target = block_output(out)
            got = block_output(cast(object, twins[name](*args, **kwargs)))
            errs.setdefault(name, _Err()).add(target, got)
            if outputs is not None:
                outputs[name] = target.cpu()

        return hook

    return make


def _free_hook(
    errs: dict[str, _Err], outputs: dict[str, torch.Tensor]
) -> Callable[[str], _PostHook]:
    def make(name: str) -> _PostHook:
        def hook(
            _m: torch.nn.Module, _args: tuple[object, ...], _kw: dict[str, object], out: object
        ) -> None:
            if name in outputs:
                got = block_output(out)
                errs.setdefault(name, _Err()).add(outputs[name].to(got.device), got)

        return hook

    return make


def measure_layer_diff(
    reference: torch.nn.Module, quantized: torch.nn.Module, prompts: list[TokenIds]
) -> dict[str, dict[str, float]]:
    """Block name -> {LOCAL, PROPAGATED} total relative L2 and {LOCAL_COS, PROPAGATED_COS} mean
    token cosine of the quantized output against BF16."""
    if not prompts:
        raise ValueError("no probe prompts")
    local_err: dict[str, _Err] = {}
    free_err: dict[str, _Err] = {}
    twins = _twins(reference, quantized, _blocks)
    _warm_up(quantized, prompts[0])
    for ids in prompts:
        token_ids = torch.tensor([ids])
        outputs: dict[str, torch.Tensor] = {}
        _forward(
            reference, token_ids, _blocks(reference).items(), _local_hook(twins, local_err, outputs)
        )
        _forward(quantized, token_ids, _blocks(quantized).items(), _free_hook(free_err, outputs))
        _require_reached(outputs.keys(), free_err.keys())
    if not local_err:
        raise ValueError("no decoder block ran on the probe")
    return {
        name: {
            LOCAL: err.rel_l2(),
            PROPAGATED: free_err[name].rel_l2(),
            LOCAL_COS: err.mean_cos(),
            PROPAGATED_COS: free_err[name].mean_cos(),
        }
        for name, err in sorted(local_err.items())
    }


def measure_linear_diff(
    reference: torch.nn.Module, quantized: torch.nn.Module, prompts: list[TokenIds]
) -> dict[str, dict[str, float]]:
    """Linear name -> {LOCAL, LOCAL_COS}: each Linear of the build fed its BF16 twin's input.

    A forward of its own: injecting the Linears inside a block would hide that block's local error.
    """
    if not prompts:
        raise ValueError("no probe prompts")
    local_err: dict[str, _Err] = {}
    # A packed build swaps nn.Linear for its own class: the twins are found by the reference's names.
    twins = _twins(reference, quantized, _linears)
    _warm_up(quantized, prompts[0])
    for ids in prompts:
        token_ids = torch.tensor([ids])
        _forward(
            reference, token_ids, _linears(reference).items(), _local_hook(twins, local_err, None)
        )
    if not local_err:
        raise ValueError("no decoder Linear ran on the probe")
    return {
        name: {LOCAL: err.rel_l2(), LOCAL_COS: err.mean_cos()}
        for name, err in sorted(local_err.items())
    }


def _require_reached(ref: Iterable[str], reached: Iterable[str]) -> None:
    missing = sorted(set(ref) - set(reached))
    if missing:
        raise ValueError(f"quantized forward never reached reference modules {missing[:3]}")


def top_modules(
    per_module: dict[str, dict[str, float]], stat: str, n: int
) -> list[tuple[str, float]]:
    return sorted(
        ((name, stats[stat]) for name, stats in per_module.items()), key=lambda item: -item[1]
    )[:n]


def check_fresh(diff: LayerDiff, probe_sha: str, source_sha: str, build_sha: str) -> None:
    """Raise StaleMeasurement unless the diff was taken on exactly these probe, source and build."""
    asked = (probe_sha, source_sha, build_sha)
    stored = (diff.probe_sha, diff.source_sha, diff.build_sha)
    if stored != asked:
        raise StaleMeasurement(
            f"layer diff taken on (probe, source, build) {stored}, asked {asked}"
        )
