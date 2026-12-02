"""CLI commands and layer-view degradation paths, driven through fake ports so they run unmarked."""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import final

import pytest
import torch
from fakes import ENV, SHA, FakeCorpus, FakeModels, TinyLlamaModels, make_config
from typer.testing import CliRunner

from llm_quantization_quality_eval.app import gpu_memory, layer_views
from llm_quantization_quality_eval.app.context import RunContext
from llm_quantization_quality_eval.app.gpu_memory import release_gpu_memory, stream_decoder_layers
from llm_quantization_quality_eval.cli import main as cli
from llm_quantization_quality_eval.core.schema import DEMO_INT4_REPO, ModelRef, QuantSpec, RunConfig

_RUNNER = CliRunner()
_LAYERS_CSV = "layers.csv"
_STATS = {
    "local_rel_l2": 0.1,
    "propagated_rel_l2": 0.2,
    "local_cos": 0.99,
    "propagated_cos": 0.98,
}


def _context(layer_views_on: bool, cache: Path) -> RunContext:
    return RunContext(FakeModels(), FakeCorpus(), cache, ENV, layer_views=layer_views_on)


@pytest.fixture
def toml(tmp_path: Path) -> Path:
    path = tmp_path / "run.toml"
    _ = path.write_text("# replaced by the patched loader\n", encoding="utf-8")
    return path


@pytest.fixture
def fake_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_config(("q-small",))
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr(
        cli,
        "build_context",
        lambda _c, cache, layer_views=False: _context(layer_views, cache),
    )
    monkeypatch.setattr(cli, "check_repo_access", lambda _repo: None)


def test_smoke_without_a_config_runs_the_self_check_and_says_ok(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checked: list[RunConfig] = []
    monkeypatch.setattr(cli, "build_context", lambda _c, cache: _context(False, cache))
    monkeypatch.setattr(cli, "run_selfcheck", lambda config, _ctx, _dir: checked.append(config))
    result = _RUNNER.invoke(cli.app, ["smoke", "--cache", str(tmp_path / "c")])
    assert result.exit_code == 0, result.output
    assert "smoke: ok" in result.output
    assert len(checked) == 1


def test_smoke_gpu_also_compares_the_first_quant(
    fake_ports: None, toml: Path, tmp_path: Path
) -> None:
    result = _RUNNER.invoke(cli.app, ["smoke", str(toml), "--gpu", "--cache", str(tmp_path / "c")])
    assert result.exit_code == 0, result.output
    assert f"q-small compared on {cli.SMOKE_TOKENS} tokens" in result.output


def test_run_all_writes_each_run_and_an_index(
    fake_ports: None, monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    base = make_config(("q-small",))
    configs = [base.model_copy(update={"name": "one"})]
    monkeypatch.setattr(cli, "load_suite", lambda _path: configs)
    monkeypatch.setattr(cli, "check_resources", lambda _config, dry_run=False: [])
    monkeypatch.setattr(
        cli,
        "build_suite_context",
        lambda _configs, cache, layer_views=False: _context(layer_views, cache),
    )
    out = tmp_path / "out"
    args = ["run-all", str(toml), "--out", str(out), "--cache", str(tmp_path / "c"), "--no-layers"]
    result = _RUNNER.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert (out / "one" / "report.md").is_file()
    index = Path(result.output.strip().splitlines()[-1])
    assert "[one](one/report.md)" in index.read_text(encoding="utf-8")


def test_demo_writes_a_report_and_prints_it(
    monkeypatch: pytest.MonkeyPatch, toml: Path, tmp_path: Path
) -> None:
    quant = QuantSpec(name="rtn-int4", model=ModelRef(repo_id=DEMO_INT4_REPO, revision=SHA))
    config = make_config(("x",)).model_copy(update={"quants": (quant,)})
    monkeypatch.setattr(cli, "load_config", lambda _path: config)
    monkeypatch.setattr(
        cli,
        "build_context",
        lambda _c, cache, layer_views=False: RunContext(
            TinyLlamaModels(), FakeCorpus(), cache, ENV, layer_views=layer_views
        ),
    )
    out = tmp_path / "demo"
    args = ["demo", str(toml), "--out", str(out), "--cache", str(tmp_path / "c"), "--no-layers"]
    result = _RUNNER.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert (out / "report.md").is_file()
    assert str(out / "report.md") in result.output


def test_a_failing_layer_view_degrades_to_the_headline_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _boom(*_a: object) -> dict[str, object]:
        raise RuntimeError("view ran out of room")

    monkeypatch.setattr(layer_views, "measure_layer_diff", _boom)
    out = tmp_path / "out"
    with caplog.at_level(logging.ERROR):
        report = layer_views.run_report(
            make_config(("q-small",)), _context(True, tmp_path / "cache"), out
        )
    assert report.exists()
    assert "view ran out of room" in (out / "layers.md").read_text(encoding="utf-8")
    assert "layer views skipped for q-small" in caplog.text


def test_one_failing_quant_keeps_the_other_quants_layer_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[int] = []

    def _second_fails(*_a: object) -> dict[str, dict[str, float]]:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("second quant broke")
        return {"model.layers.0.mlp": _STATS}

    monkeypatch.setattr(layer_views, "measure_layer_diff", _second_fails)
    monkeypatch.setattr(
        layer_views, "measure_linear_diff", lambda *_a: {"model.layers.0.mlp.up_proj": _STATS}
    )
    monkeypatch.setattr(layer_views, "_swap_kl", lambda *_a: {})
    out = tmp_path / "out"
    with caplog.at_level(logging.ERROR):
        _ = layer_views.run_report(
            make_config(("q-small", "q-big")), _context(True, tmp_path / "cache"), out
        )
    assert len(calls) == 2
    assert (out / _LAYERS_CSV).exists()
    assert "layer views missing for 1 quant(s)" in caplog.text
    assert "second quant broke" in caplog.text


@final
class _Net(torch.nn.Module):
    """Decoder `layers` on the host plus one head parameter on the meta device (not on the host)."""

    def __init__(self) -> None:
        super().__init__()
        self.linears: list[torch.nn.Linear] = [torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)]
        self.layers: torch.nn.ModuleList = torch.nn.ModuleList(self.linears)
        self.head: torch.nn.Linear = torch.nn.Linear(4, 4, device="meta")


def test_streaming_a_model_with_resident_parts_hooks_every_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_copies: Callable[..., list[torch.Tensor]] = gpu_memory._pinned_copies
    monkeypatch.setattr(gpu_memory, "_pinned_copies", lambda tensors: real_copies(tensors, False))
    net = _Net()
    expected = [layer.weight.detach().clone() for layer in net.linears]
    stream_decoder_layers(net)
    for layer, weight in zip(net.linears, expected, strict=True):
        assert len(layer._forward_pre_hooks) == 1
        assert len(layer._forward_hooks) == 1
        out = layer(torch.ones(1, 4))
        assert out.shape == (1, 4)
        assert torch.equal(layer.weight, weight)


def test_releasing_gpu_memory_without_a_card_is_a_no_op() -> None:
    assert release_gpu_memory() is None
