"""fake_quantize_int4: values land on a 4-bit grid, lm_head stays, the count is honest."""

import logging

import pytest
import torch

from llm_quantization_quality_eval.adapters.quantize.rtn_int4 import fake_quantize_int4


class _Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj: torch.nn.Linear = torch.nn.Linear(16, 8, bias=False)
        self.lm_head: torch.nn.Linear = torch.nn.Linear(8, 4, bias=False)


def test_weights_snap_to_at_most_sixteen_levels_per_group() -> None:
    _ = torch.manual_seed(0)
    net = _Net()
    head_before = net.lm_head.weight.detach().clone()
    assert fake_quantize_int4(net, group_size=16) == 1
    for row in net.proj.weight.detach():
        assert row.unique().numel() <= 16
    assert torch.equal(net.lm_head.weight, head_before)


def test_error_is_bounded_by_half_a_step() -> None:
    _ = torch.manual_seed(1)
    net = _Net()
    before = net.proj.weight.detach().clone()
    _ = fake_quantize_int4(net, group_size=16)
    step = before.abs().amax(dim=-1, keepdim=True) / 7
    assert bool(((net.proj.weight.detach() - before).abs() <= step / 2 + 1e-6).all())


def test_module_without_linear_layers_changes_nothing() -> None:
    assert fake_quantize_int4(torch.nn.Sequential(torch.nn.ReLU())) == 0


def test_a_row_length_off_the_group_size_falls_back_loudly(
    caplog: pytest.LogCaptureFixture,
) -> None:
    net = _Net()  # proj has 16 inputs, not a multiple of 12
    with caplog.at_level(logging.WARNING):
        assert fake_quantize_int4(net, group_size=12) == 1
    assert any("proj" in r.message and "one scale per row" in r.message for r in caplog.records)


def test_a_matching_group_size_logs_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        _ = fake_quantize_int4(_Net(), group_size=16)
    assert not caplog.records
