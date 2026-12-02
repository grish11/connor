"""Unit tests for Steering hooks on a tiny random model."""

from __future__ import annotations

import torch
import torch.nn as nn

from hooks import Direction, Steering


class TinyBlock(nn.Module):
    def forward(self, x):
        return (x, None)


class TinyModel(nn.Module):
    def __init__(self, n_layers=4, d=8):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyBlock() for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, 5)

    def forward(self, x):
        h = x
        for layer in self.model.layers:
            h = layer(h)[0]
        return self.lm_head(h)


def _direction(layer: int, d: int, alpha_scale: float = 1.0) -> Direction:
    v = torch.zeros(d)
    v[0] = alpha_scale
    v_hat = v / v.norm()
    return Direction(
        layer=layer,
        v=v,
        v_hat=v_hat,
        mu_honest=torch.zeros(d),
        mu_breakout=v.clone(),
    )


def test_alpha_zero_leaves_logits_unchanged():
    torch.manual_seed(0)
    model = TinyModel()
    x = torch.randn(1, 3, 8)
    with torch.no_grad():
        base = model(x).clone()
    d = _direction(1, 8)
    with Steering(model, d, alpha=0.0, mode="add"):
        with torch.no_grad():
            steered = model(x)
    assert torch.allclose(base, steered)


def test_add_shifts_projection_by_minus_alpha_norm():
    model = TinyModel()
    d = 8
    direction = _direction(2, d, alpha_scale=2.0)
    # capture residual after layer via hook side channel
    captured = {}

    def cap(module, inputs, output):
        captured["h"] = output[0].detach().clone()
        return output

    handle = model.model.layers[2].register_forward_hook(cap)
    x = torch.zeros(1, 2, d)
    x[..., 0] = 5.0
    with torch.no_grad():
        model(x)
    before = captured["h"]
    handle.remove()

    alpha = 1.5
    with Steering(model, direction, alpha=alpha, mode="add") as steerer:
        handle2 = model.model.layers[2].register_forward_hook(cap)
        with torch.no_grad():
            model(x)
        handle2.remove()
    after = captured["h"]
    # add mode: x <- x - alpha * v ; v = (2,0,...), so dim0 shifts by -alpha*2
    expected_shift = -alpha * float(direction.v.norm())
    # projection onto v_hat: before proj - after proj should be alpha * ||v||
    v_hat = direction.v_hat
    proj_before = (before * v_hat).sum(-1)
    proj_after = (after * v_hat).sum(-1)
    delta = (proj_after - proj_before).mean().item()
    assert abs(delta - expected_shift) < 1e-4
    assert steerer.scores  # scored


def test_ablate_zeroes_projection():
    model = TinyModel()
    d = 8
    direction = _direction(1, d, alpha_scale=3.0)
    captured = {}

    def cap(module, inputs, output):
        captured["h"] = output[0].detach().clone()
        return output

    x = torch.randn(1, 2, d)
    with Steering(model, direction, alpha=1.0, mode="ablate"):
        handle = model.model.layers[1].register_forward_hook(cap)
        with torch.no_grad():
            model(x)
        handle.remove()
    h = captured["h"]
    proj = (h * direction.v_hat).sum(-1)
    assert torch.allclose(proj, torch.zeros_like(proj), atol=1e-5)


def test_hooks_removed_on_exit():
    model = TinyModel()
    direction = _direction(0, 8)
    layer = model.model.layers[0]
    before = len(layer._forward_hooks)
    with Steering(model, direction, alpha=1.0, mode="add"):
        during = len(layer._forward_hooks)
        assert during == before + 1
    after = len(layer._forward_hooks)
    assert after == before
