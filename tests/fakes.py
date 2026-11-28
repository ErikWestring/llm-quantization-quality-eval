"""Shared fakes: deterministic ports that exercise the real cache, scoring and statistics."""

from pathlib import Path
from typing import Protocol, cast

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from llm_quantization_quality_eval.core.ports import LoadedModel
from llm_quantization_quality_eval.core.schema import (
    CorpusName,
    CorpusRef,
    Dtype,
    EnvInfo,
    EvalProtocol,
    KlMethod,
    ModelRef,
    QuantSpec,
    RunConfig,
)

VOCAB, CTX, WINDOWS = 32, 9, 40
SHA = "d" * 40
NOISE = {"ref": 0.0, "q-small": 0.05, "q-big": 0.5, "q-clone": 0.0}


def model_ref(name: str) -> ModelRef:
    return ModelRef(repo_id=f"org/{name}", revision=SHA)


class FakeModels:
    """Logits = a fixed function of the window, plus noise whose size is set per model name."""

    def __init__(self) -> None:
        self.loads: list[str] = []
        self.batch_sizes: list[int] = []

    def load(self, ref: ModelRef) -> LoadedModel:
        self.loads.append(ref.repo_id)
        return LoadedModel(
            ref=ref,
            directory=Path("."),
            module=torch.nn.Identity(),
            size_bytes=1000,
            param_count=1000,
        )

    def forward_logprobs(
        self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        self.batch_sizes.append(batch_size)
        gen = torch.Generator().manual_seed(int(window.sum()))
        base = torch.randn(window.shape[0] - 1, VOCAB, generator=gen) * 2
        noise = torch.randn(base.shape, generator=torch.Generator().manual_seed(7))
        scale = NOISE[model.ref.repo_id.split("/")[1]]
        return torch.log_softmax(base + scale * noise, dim=-1)


class FakeCorpus:
    def windows(
        self, corpus: CorpusRef, tokenizer: ModelRef, protocol: EvalProtocol
    ) -> torch.Tensor:
        gen = torch.Generator().manual_seed(11)
        return torch.randint(0, VOCAB, (WINDOWS, protocol.ctx), generator=gen)


def make_config(
    quants: tuple[str, ...], corpora: tuple[CorpusName, ...] = (CorpusName.WIKITEXT2,)
) -> RunConfig:
    return RunConfig(
        name="fake",
        reference=model_ref("ref"),
        quants=tuple(QuantSpec(name=q, model=model_ref(q)) for q in quants),
        corpora=tuple(
            CorpusRef(repo_id=f"org/{name}", revision=SHA, name=name, config="c", split="test")
            for name in corpora
        ),
        protocol=EvalProtocol(
            ctx=CTX,
            stride=CTX,
            tokens=CTX * WINDOWS,
            top_k=8,
            dtype=Dtype.FP32,
            seed=5,
            kl_method=KlMethod.TOPK,  # the cheap path; FULL-mode tests override it
        ),
    )


ENV = EnvInfo(
    git_sha=None,
    git_dirty=None,
    python="3",
    torch="2",
    transformers="5",
    cuda=None,
    gpu=None,
    driver=None,
)


class _Output(Protocol):
    logits: torch.Tensor


class TinyLlamaModels:
    """A real (random, tiny) Llama behind the ModelPort, so quantizing it really moves the logits."""

    def __init__(self) -> None:
        self.loads: list[str] = []

    def load(self, ref: ModelRef) -> LoadedModel:
        self.loads.append(ref.repo_id)
        _ = torch.manual_seed(3)
        config = LlamaConfig(
            vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
        )  # fmt: skip
        module = LlamaForCausalLM(config).eval().requires_grad_(False)
        return LoadedModel(
            ref=ref, directory=Path("."), module=module, size_bytes=1000, param_count=1000
        )

    def forward_logprobs(
        self, model: LoadedModel, window: torch.Tensor, batch_size: int = 1
    ) -> torch.Tensor:
        with torch.no_grad():
            output = cast(
                _Output, model.module(input_ids=window.unsqueeze(0).repeat(batch_size, 1))
            )
        return torch.log_softmax(output.logits[0, :-1].float(), dim=-1)
