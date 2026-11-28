"""HfModel against a tiny local checkpoint (the Hub calls are replaced, the load path is real)."""

from pathlib import Path
from types import SimpleNamespace
from typing import override

import httpx
import pytest
import torch
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from safetensors.torch import save_file
from transformers import Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM

from llm_quantization_quality_eval.adapters import hf_model
from llm_quantization_quality_eval.adapters.hf_model import HfModel, check_gated, resolve_revision
from llm_quantization_quality_eval.adapters.report import bits_per_weight
from llm_quantization_quality_eval.core.platform.errors import (
    ConfigError,
    GatedModel,
    ModelFilesMissing,
)
from llm_quantization_quality_eval.core.schema import Dtype, ModelRef

_SHA = "b" * 40


def _tiny_checkpoint(directory: Path) -> None:
    _ = torch.manual_seed(3)
    config = LlamaConfig(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
    )
    LlamaForCausalLM(config).save_pretrained(directory, safe_serialization=True)


class _FakeApi:
    def __init__(self, sha: str | None, gated: object) -> None:
        self._info: SimpleNamespace = SimpleNamespace(sha=sha, gated=gated)

    def model_info(self, repo_id: str, revision: str | None = None) -> SimpleNamespace:
        return self._info


def test_load_and_forward_logprobs_normalise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tiny_checkpoint(tmp_path)
    monkeypatch.setattr(hf_model, "HfApi", lambda: _FakeApi(_SHA, False))

    def _download(repo_id: str, revision: str) -> str:
        return str(tmp_path)

    monkeypatch.setattr(hf_model, "snapshot_download", _download)
    port = HfModel(Dtype.FP32, "cpu")
    loaded = port.load(ModelRef(repo_id="org/tiny", revision=_SHA))
    assert loaded.size_bytes == sum(p.nbytes for p in loaded.module.state_dict().values())
    window = torch.arange(12, dtype=torch.int64) % 48
    logprobs = port.forward_logprobs(loaded, window)
    assert tuple(logprobs.shape) == (11, 48)
    assert torch.allclose(logprobs.exp().sum(-1), torch.ones(11), atol=1e-5)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_chunked_head_matches_the_full_softcapped_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    _ = torch.manual_seed(5)
    config = Gemma2Config(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        final_logit_softcapping=2.0,
    )
    Gemma2ForCausalLM(config).save_pretrained(tmp_path, safe_serialization=True)
    monkeypatch.setattr(hf_model, "HfApi", lambda: _FakeApi(_SHA, False))
    monkeypatch.setattr(hf_model, "snapshot_download", lambda repo_id, revision: str(tmp_path))
    monkeypatch.setattr(hf_model, "_LOGSOFTMAX_CHUNK_POSITIONS", 4)
    port = HfModel(Dtype.FP32, "cpu")
    loaded = port.load(ModelRef(repo_id="org/tiny-gemma", revision=_SHA))
    window = torch.arange(14, dtype=torch.int64) % 40
    with torch.no_grad():
        logits = loaded.module(input_ids=window.unsqueeze(0)).logits[0, :-1]
    assert float(logits.abs().max()) <= 2.0
    expected = torch.log_softmax(logits.float(), dim=-1)
    got = port.forward_logprobs(loaded, window, batch_size)
    assert got.shape == expected.shape
    assert torch.allclose(got, expected, atol=1e-6)


class _StringSoftcapConfig:
    def get_text_config(self) -> object:
        return SimpleNamespace(final_logit_softcapping="30")


def test_a_non_numeric_softcap_is_refused() -> None:
    with pytest.raises(ConfigError, match="final_logit_softcapping"):
        _ = hf_model._softcap(_StringSoftcapConfig())


def test_size_and_weights_count_text_tensors_only(tmp_path: Path) -> None:
    save_file(
        {
            "model.language_model.layers.0.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
            "model.visual.blocks.0.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
            "model.audio_tower.proj.weight": torch.zeros(2, 2),
        },
        str(tmp_path / "model.safetensors"),
        metadata={"format": "pt"},
    )
    assert hf_model._param_count(tmp_path) == 32
    assert hf_model._size_bytes(tmp_path) == 64


def test_multimodal_architecture_picks_the_image_text_loader(tmp_path: Path) -> None:
    _ = (tmp_path / "config.json").write_text(
        '{"architectures": ["Qwen3_5ForConditionalGeneration"]}'
    )
    assert hf_model._is_multimodal(tmp_path)
    _ = (tmp_path / "config.json").write_text('{"architectures": ["LlamaForCausalLM"]}')
    assert not hf_model._is_multimodal(tmp_path)


def test_non_finite_weights_after_load_are_refused() -> None:
    module = torch.nn.Linear(2, 2)
    module.weight.data[0, 0] = float("nan")
    ref = ModelRef(repo_id="org/m", revision=_SHA)
    with pytest.raises(ConfigError, match="weight weight is NaN or inf"):
        hf_model._require_finite_weights(module, ref)


def test_a_nan_in_a_later_chunk_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hf_model, "_FINITE_CHUNK_ELEMENTS", 4)
    values = torch.ones(3, 5)
    assert hf_model._all_finite(values)
    values[2, 4] = float("inf")
    assert not hf_model._all_finite(values)


def test_directory_without_shards_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelFilesMissing, match="safetensors"):
        _ = hf_model._size_bytes(tmp_path)


def test_param_count_sums_every_tensor_shape_without_loading_weights(tmp_path: Path) -> None:
    _tiny_checkpoint(tmp_path)
    expected = sum(p.numel() for p in LlamaForCausalLM.from_pretrained(tmp_path).parameters())
    assert hf_model._param_count(tmp_path) == expected


def test_bits_per_weight_is_file_bits_over_weight_count() -> None:
    assert bits_per_weight(size_bytes=1000, reference_params=2000) == 4.0


def test_gated_repo_is_refused_before_any_download(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hf_model, "HfApi", lambda: _FakeApi(_SHA, "manual"))

    def _boom(repo_id: str, revision: str) -> str:
        raise AssertionError("downloaded a gated repo")

    monkeypatch.setattr(hf_model, "snapshot_download", _boom)
    with pytest.raises(GatedModel, match=r"manual, licence page https://huggingface.co/org/closed"):
        check_gated("org/closed")
    with pytest.raises(GatedModel):
        _ = HfModel(Dtype.FP32, "cpu").load(ModelRef(repo_id="org/closed", revision=_SHA))


class _RaisingApi:
    def __init__(self, error: Exception) -> None:
        self._error: Exception = error

    def model_info(self, repo_id: str, revision: str | None = None) -> SimpleNamespace:
        raise self._error


def _http_error(cls: type[HfHubHTTPError]) -> HfHubHTTPError:
    return cls("boom", response=httpx.Response(401, request=httpx.Request("GET", "https://hub")))


def test_a_missing_repo_raises_a_config_error_naming_it(monkeypatch: pytest.MonkeyPatch) -> None:
    error = _http_error(RepositoryNotFoundError)
    monkeypatch.setattr(hf_model, "HfApi", lambda: _RaisingApi(error))
    with pytest.raises(ConfigError, match=r"org/missing.*no such repo"):
        check_gated("org/missing")


def test_a_gated_repo_the_hub_refuses_to_describe_raises_gated_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = _http_error(GatedRepoError)
    monkeypatch.setattr(hf_model, "HfApi", lambda: _RaisingApi(error))
    with pytest.raises(GatedModel, match="org/closed"):
        check_gated("org/closed")


def test_an_unreachable_hub_raises_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    error = httpx.ConnectError("no route")
    monkeypatch.setattr(hf_model, "HfApi", lambda: _RaisingApi(error))
    with pytest.raises(ConfigError, match="could not be read"):
        check_gated("org/m")


def test_resolve_revision_returns_sha_or_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hf_model, "HfApi", lambda: _FakeApi(_SHA, False))
    assert resolve_revision("org/m", "main") == _SHA
    monkeypatch.setattr(hf_model, "HfApi", lambda: _FakeApi(None, False))
    with pytest.raises(ConfigError, match="no commit SHA"):
        _ = resolve_revision("org/m", None)


def test_lookup_tables_are_found_by_name_in_the_shards(tmp_path: Path) -> None:
    save_file(
        {"model.language_model.embed_tokens_per_layer.weight": torch.zeros(2, 2)},
        str(tmp_path / "model.safetensors"),
    )
    assert hf_model._lookup_tables(tmp_path) == ["model.language_model.embed_tokens_per_layer"]


def test_only_a_bitsandbytes_checkpoint_loads_straight_onto_the_device(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    _ = config.write_text('{"quantization_config": {"quant_method": "bitsandbytes"}}')
    assert hf_model._load_device(tmp_path, "cuda") == "cuda"
    _ = config.write_text('{"quantization_config": {"quant_method": "compressed-tensors"}}')
    assert hf_model._load_device(tmp_path, "cuda") == "cpu"
    _ = config.write_text("{}")
    assert hf_model._load_device(tmp_path, "cuda") == "cpu"


class _Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.table: torch.nn.Embedding = torch.nn.Embedding(5, 3)

    @override
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table(ids)


def test_a_parked_table_still_serves_rows_to_the_compute_device() -> None:
    net = _Net()
    ids = torch.tensor([1, 4])
    expected = net(ids).detach()
    hf_model._place(net, ["table"], "cpu")
    assert torch.equal(net(ids).detach(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_everything_but_the_tables_moves_to_the_device() -> None:
    net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Embedding(4, 2))
    net.register_buffer("scale", torch.ones(1))
    hf_model._place(net, ["1"], "cuda")
    assert net[0].weight.is_cuda
    assert net.get_buffer("scale").is_cuda
    assert net[1].weight.device.type == "cpu"


def test_a_module_without_a_bias_is_placed_without_error() -> None:
    net = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    hf_model._place(net, [], "cpu")
    assert net[0].bias is None
    assert net[0].weight.device.type == "cpu"


def test_a_gpu_load_frees_the_allocator_cache_before_and_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tiny_checkpoint(tmp_path)
    emptied: list[str] = []
    monkeypatch.setattr(hf_model, "HfApi", lambda: _FakeApi(_SHA, False))
    monkeypatch.setattr(hf_model, "snapshot_download", lambda repo_id, revision: str(tmp_path))
    monkeypatch.setattr(hf_model, "_load_device", lambda _directory, _device: "cpu")
    monkeypatch.setattr(hf_model, "_place", lambda _module, _tables, _device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append("empty"))
    _ = HfModel(Dtype.FP32, "cuda").load(ModelRef(repo_id="org/tiny", revision=_SHA))
    assert emptied == ["empty", "empty"]


def test_a_cpu_load_leaves_the_allocator_cache_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tiny_checkpoint(tmp_path)
    emptied: list[str] = []
    monkeypatch.setattr(hf_model, "HfApi", lambda: _FakeApi(_SHA, False))
    monkeypatch.setattr(hf_model, "snapshot_download", lambda repo_id, revision: str(tmp_path))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append("empty"))
    _ = HfModel(Dtype.FP32, "cpu").load(ModelRef(repo_id="org/tiny", revision=_SHA))
    assert emptied == []


def test_prefetch_downloads_every_snapshot_and_survives_a_failed_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fetched: list[str] = []

    def fake_download(repo_id: str, revision: str) -> str:
        if repo_id == "org/broken":
            raise OSError("disk full")
        fetched.append(f"{repo_id}@{revision}")
        return "/unused"

    monkeypatch.setattr(hf_model, "snapshot_download", fake_download)
    refs = [ModelRef(repo_id=r, revision=_SHA) for r in ("org/a", "org/broken", "org/b")]
    HfModel(Dtype.FP32, "cpu").prefetch(refs).join(timeout=10)
    assert fetched == [f"org/a@{_SHA}", f"org/b@{_SHA}"]
    assert "prefetch of org/broken" in caplog.text


def test_placing_a_table_that_is_not_a_submodule_fails_loudly() -> None:
    with pytest.raises(AttributeError, match="missing"):
        hf_model._place(_Net(), ["missing"], "cpu")
