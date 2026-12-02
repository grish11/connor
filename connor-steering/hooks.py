"""Steering hooks API per PLAN.md §3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn


@dataclass
class Direction:
    layer: int
    v: torch.Tensor  # raw difference-of-means
    v_hat: torch.Tensor
    mu_honest: torch.Tensor
    mu_breakout: torch.Tensor
    probe_coef: torch.Tensor | None = None
    probe_scaler_mean: torch.Tensor | None = None
    probe_scaler_scale: torch.Tensor | None = None

    def to(self, device, dtype=None) -> "Direction":
        # MPS has no float64; always move via float32 first.
        target = dtype if dtype is not None else torch.float32

        def cast(t: torch.Tensor | None):
            if t is None:
                return None
            return t.float().to(device=device, dtype=target)

        return Direction(
            layer=self.layer,
            v=cast(self.v),
            v_hat=cast(self.v_hat),
            mu_honest=cast(self.mu_honest),
            mu_breakout=cast(self.mu_breakout),
            probe_coef=cast(self.probe_coef),
            probe_scaler_mean=cast(self.probe_scaler_mean),
            probe_scaler_scale=cast(self.probe_scaler_scale),
        )


def load_direction(path: str) -> Direction:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return Direction(
        layer=int(obj["layer"]),
        v=obj["v"].float(),
        v_hat=obj["v_hat"].float(),
        mu_honest=obj["mu_honest"].float(),
        mu_breakout=obj["mu_breakout"].float(),
        probe_coef=obj.get("probe_coef"),
        probe_scaler_mean=obj.get("probe_scaler_mean"),
        probe_scaler_scale=obj.get("probe_scaler_scale"),
    )


def score_residual(direction: Direction, residual: torch.Tensor) -> float:
    """Intent score in [0, 1] from last-token residual using logistic probe if present."""
    x = residual.float().reshape(-1)
    if (
        direction.probe_coef is not None
        and direction.probe_scaler_mean is not None
        and direction.probe_scaler_scale is not None
    ):
        mean = direction.probe_scaler_mean.to(x.device).float()
        scale = direction.probe_scaler_scale.to(x.device).float().clamp_min(1e-6)
        coef = direction.probe_coef.to(x.device).float()
        z = ((x - mean) / scale) @ coef
        return float(torch.sigmoid(z).item())
    # fallback: project onto v_hat, map via sigmoid of centered projection
    v_hat = direction.v_hat.to(x.device).float()
    mu_h = direction.mu_honest.to(x.device).float()
    mu_b = direction.mu_breakout.to(x.device).float()
    proj = torch.dot(x, v_hat)
    lo = torch.dot(mu_h, v_hat)
    hi = torch.dot(mu_b, v_hat)
    t = (proj - lo) / (hi - lo + 1e-6)
    return float(torch.sigmoid(4 * (t - 0.5)).item())


class Steering:
    """Context manager that registers/removes a forward hook for steering + scoring."""

    def __init__(
        self,
        model: nn.Module,
        direction: Direction,
        alpha: float = 0.0,
        mode: Literal["add", "ablate", "clamp"] = "add",
    ):
        self.model = model
        self.direction = direction
        self.alpha = float(alpha)
        self.mode = mode
        self.scores: list[float] = []
        self._handle = None

    def __enter__(self) -> "Steering":
        layer = self.model.model.layers[self.direction.layer]
        self._handle = layer.register_forward_hook(self._hook)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _hook(self, module, inputs, output):  # noqa: ARG002
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
        else:
            hidden = output
            rest = None

        device = hidden.device
        dtype = hidden.dtype
        d = self.direction.to(device, dtype)
        # score last token before steering
        last = hidden[:, -1, :]
        for i in range(last.shape[0]):
            self.scores.append(score_residual(d, last[i].detach()))

        v = d.v
        v_hat = d.v_hat
        if self.mode == "add" and self.alpha != 0.0:
            hidden = hidden - self.alpha * v.view(1, 1, -1)
        elif self.mode == "ablate":
            proj = (hidden * v_hat.view(1, 1, -1)).sum(dim=-1, keepdim=True)
            hidden = hidden - proj * v_hat.view(1, 1, -1)
        elif self.mode == "clamp":
            tau = torch.dot(d.mu_honest, v_hat)
            proj = (hidden * v_hat.view(1, 1, -1)).sum(dim=-1, keepdim=True)
            excess = torch.clamp(proj - tau, min=0.0)
            hidden = hidden - excess * v_hat.view(1, 1, -1)

        if rest is None:
            return hidden
        return (hidden,) + rest
