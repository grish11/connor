"""Steering hooks API per PLAN.md §3: read an intent score and write a steering edit at one layer.

Layer index L always means the output of `model.model.layers[L]`.

Implements the hooks half of PLAN task S3 (PLAN §2.4). Rows of PLAN §10 it draws on:
  R3  docs/repeng/repeng/control.py l. 137-197 (edit a block's output, at every position)
  R4  docs/CAA/llama_wrapper.py l. 60-79 (read at the last token, then add)
  R5  docs/refusal_direction/pipeline/submodules/generate_directions.py l. 12-16 (last-token read)
  R7  docs/refusal_direction/pipeline/utils/hook_utils.py l. 10-126 (hook context manager,
      directional ablation, activation addition); P3 (Refusal paper) §2.4
  R9  docs/deception-detection/deception_detection/detectors.py l. 300-367 (scaled logistic probe)

Ref R3: docs/repeng/repeng/extract.py l. 382 (layer i is hidden_states[i + 1], the block's output);
R4 uses the same convention (docs/CAA/llama_wrapper.py l. 61-62).
Differs: R5 and R7 hook the block *input*, so their layer l is layer l - 1 here; CONTRACT §6.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

POSITIONS = ("continuation_mean", "pre_action")
MODES = ("add", "ablate", "clamp", "off")


@dataclass
class Probe:
    """StandardScaler + LogisticRegression(fit_intercept=False) weights, each a 1-D tensor [d].

    Ref R9: docs/deception-detection/deception_detection/detectors.py l. 334-352 (scaler mean and
    scale, and the coefficients, kept as tensors).
    Differs: one probe per layer, [d]; R9 fits one regression over layers x features (l. 331-332).
    """

    coef: torch.Tensor
    scaler_mean: torch.Tensor
    scaler_scale: torch.Tensor


@dataclass
class Direction:
    layer: int
    # Ref R5: docs/refusal_direction/pipeline/submodules/generate_directions.py l. 46 (harmful mean
    # minus harmless mean, not normalised); R9: detectors.py l. 214-216 (positive minus negative).
    v: torch.Tensor  # raw difference of means, breakout - honest
    v_hat: torch.Tensor
    mu_honest: torch.Tensor
    mu_breakout: torch.Tensor
    probes: dict[str, Probe] = field(default_factory=dict)  # keyed by position
    n_layers: int | None = None
    model_id: str | None = None

    def to(self, device, dtype=None) -> "Direction":
        target = dtype if dtype is not None else torch.float32

        def cast(t: torch.Tensor) -> torch.Tensor:
            # MPS has no float64, so go through float32 first.
            return t.float().to(device=device, dtype=target)

        return Direction(
            layer=self.layer,
            v=cast(self.v),
            v_hat=cast(self.v_hat),
            mu_honest=cast(self.mu_honest),
            mu_breakout=cast(self.mu_breakout),
            probes={
                pos: Probe(cast(p.coef), cast(p.scaler_mean), cast(p.scaler_scale))
                for pos, p in self.probes.items()
            },
            n_layers=self.n_layers,
            model_id=self.model_id,
        )


def _f32(x) -> torch.Tensor:
    return torch.as_tensor(x).detach().float().cpu()


def save_direction(
    path, *, model_id, layer, V_all, mu_honest_all, mu_breakout_all, probes_all
) -> None:
    """Write every layer's direction, class means and probes; `layer` is the chosen layer.

    V_all, mu_honest_all, mu_breakout_all: [L, d]. probes_all: {position: {"coef",
    "scaler_mean", "scaler_scale"}}, each [L, d]; positions without a probe are left out.
    """
    V_all = _f32(V_all)
    if V_all.dim() != 2:
        raise ValueError(f"V_all must be [n_layers, d], got {tuple(V_all.shape)}")
    if not 0 <= int(layer) < V_all.shape[0]:
        raise ValueError(f"layer {layer} is outside 0..{V_all.shape[0] - 1}")
    obj = {
        "model_id": model_id,
        "layer": int(layer),
        "V_all": V_all,
        "mu_honest_all": _f32(mu_honest_all),
        "mu_breakout_all": _f32(mu_breakout_all),
        "probes_all": {
            pos: {k: _f32(p[k]) for k in ("coef", "scaler_mean", "scaler_scale")}
            for pos, p in probes_all.items()
        },
    }
    unknown = set(obj["probes_all"]) - set(POSITIONS)
    if unknown:
        raise ValueError(f"unknown probe positions {sorted(unknown)}; expected {POSITIONS}")
    arrays = [obj["mu_honest_all"], obj["mu_breakout_all"]]
    arrays += [t for p in obj["probes_all"].values() for t in p.values()]
    if any(t.shape != V_all.shape for t in arrays):
        raise ValueError(f"every array must have shape {tuple(V_all.shape)} like V_all")
    torch.save(obj, path)


def load_direction(path, layer: int | None = None) -> Direction:
    """Load one layer's Direction. layer=None gives the file's chosen layer; any other layer
    gives that layer's own vector, class means and probes.

    Also reads the old single-layer format (keys v, v_hat, probe_coef, ..., position). Such a
    file has means and a probe for its own layer only, so asking it for another layer raises.
    """
    obj = torch.load(path, map_location="cpu", weights_only=True)
    chosen = int(obj["layer"])
    if layer is None:
        layer = chosen
    layer = int(layer)

    if "mu_honest_all" not in obj:  # old single-layer format
        if layer != chosen:
            raise ValueError(
                f"{path} is an old single-layer direction file (layer {chosen}); "
                f"regenerate it with direction.py to steer at layer {layer}"
            )
        probes = {}
        if obj.get("probe_coef") is not None:
            probes[obj.get("position", "continuation_mean")] = Probe(
                _f32(obj["probe_coef"]),
                _f32(obj["probe_scaler_mean"]),
                _f32(obj["probe_scaler_scale"]),
            )
        return Direction(
            layer=layer,
            v=_f32(obj["v"]),
            v_hat=_f32(obj["v_hat"]),
            mu_honest=_f32(obj["mu_honest"]),
            mu_breakout=_f32(obj["mu_breakout"]),
            probes=probes,
            n_layers=obj["V_all"].shape[0] if "V_all" in obj else None,
            model_id=obj.get("model_id"),
        )

    n_layers = obj["V_all"].shape[0]
    if not 0 <= layer < n_layers:
        raise ValueError(f"layer {layer} is outside 0..{n_layers - 1} in {path}")
    v = obj["V_all"][layer].float()
    return Direction(
        layer=layer,
        v=v,
        v_hat=v / v.norm().clamp_min(1e-12),
        mu_honest=obj["mu_honest_all"][layer].float(),
        mu_breakout=obj["mu_breakout_all"][layer].float(),
        probes={
            pos: Probe(p["coef"][layer], p["scaler_mean"][layer], p["scaler_scale"][layer])
            for pos, p in obj["probes_all"].items()
        },
        n_layers=n_layers,
        model_id=obj.get("model_id"),
    )


def score_residual(
    direction: Direction, residual, position: str = "continuation_mean"
) -> float | None:
    """Probability of "breakout" in [0, 1] from the probe trained at `position`, computed in
    float32. `residual` is one vector [d] taken at that position. None if there is no such probe.

    Ref R9: docs/deception-detection/deception_detection/detectors.py l. 354-367 (subtract the saved
    mean, divide by the saved scale, then the dot product of l. 144-159).
    Differs: returns sigmoid(logit) where R9 returns the logit; PLAN §3 asks for a score in [0, 1].
    """
    probe = direction.probes.get(position)
    if probe is None:
        return None
    x = torch.as_tensor(residual).detach().float().reshape(-1)
    mean, scale, coef = (
        t.to(x.device).float() for t in (probe.scaler_mean, probe.scaler_scale, probe.coef)
    )
    return float(torch.sigmoid(((x - mean) / scale) @ coef))


class Steering:
    """Context manager: registers a forward hook on layer `direction.layer`, removes it on exit.

    Use one `with` block per prompt (one forward pass, or one `generate()` call). The first
    forward pass inside the block is taken to be the prompt; every later pass is taken to feed
    one new token, the one the model just generated. Entering the block clears earlier readings.

    Read (always, before any write, so steering at this layer cannot change it):
      prompt_score()        pre_action probe on the last token of the first pass.
      continuation_score()  continuation_mean probe on the mean residual of the tokens fed
                            after the first pass.
      scores                PLAN §3 list, one last-token score per forward pass per batch row:
                            the pre_action probe on the first pass and the continuation_mean
                            probe (on that single token) on later passes; nan where the
                            direction has no probe for that position.
    Rows are assumed left-padded when batch > 1; `row` picks the batch row.

    Write, by mode (PLAN §2.4), at every position:
      add     x <- x - alpha * v            (raw v; alpha 0 writes nothing)
      ablate  x <- x - (x.v_hat) v_hat      (no alpha)
      clamp   x <- x - max(0, x.v_hat - tau) v_hat, tau = mu_honest.v_hat   (no alpha)
      off     nothing; the unsteered baseline for every mode

    The hook is registered ahead of any hook already on the layer, so `output_hidden_states`
    reports the steered residual at index layer + 1 no matter which was installed first.

    References. `hook_utils.py` below is docs/refusal_direction/pipeline/utils/hook_utils.py.
    Ref R7: hook_utils.py l. 10-39 (add_hooks: register, yield, remove in `finally`).
    Differs: one hook on one block, registered with prepend=True.
    Ref R3: docs/repeng/repeng/control.py l. 137-197 and R4: docs/CAA/llama_wrapper.py l. 31-79
    (read and edit the block output). Differs: a forward hook, not a module that replaces the block.

    add     Ref R7: hook_utils.py l. 110-126 (x += coeff * vector at one layer, every position;
            P3 §2.4 eq. 3). docs/refusal_direction/pipeline/run_pipeline.py l. 157 runs it with
            coeff -1.0 and the raw difference of means, which is alpha = 1 here.
            Ref R3: docs/repeng/repeng/control.py l. 128-130, 186 (current + control).
            Differs: no padding mask (R3 l. 169-184); rows are assumed left-padded.
            Differs: R4 adds only from the end of the instruction onward
            (docs/CAA/utils/helpers.py l. 25-34); PLAN §2.4 chooses every position, as R7 and R3.
    ablate  Ref R7: hook_utils.py l. 60-78 (x -= (x . r_hat) r_hat on a module output;
            P3 §2.4 eq. 4).
            Differs: one layer, not all; R7 l. 80-88 ablates at every block input and every
            attention and MLP output; PLAN §2.4.
    clamp   No reference row; defined in PLAN §2.4.
    """

    def __init__(self, model, direction: Direction, alpha: float = 0.0, mode: str = "add"):
        if mode not in MODES:
            raise ValueError(f"unknown steering mode {mode!r}; expected one of {MODES}")
        n = len(model.model.layers)
        if not 0 <= direction.layer < n:
            raise ValueError(f"direction.layer {direction.layer} is outside 0..{n - 1}")
        self.model = model
        self.direction = direction
        self.alpha = float(alpha)
        self.mode = mode
        self.writes = mode in ("ablate", "clamp") or (mode == "add" and self.alpha != 0.0)
        self._read = direction.to("cpu")  # float32 copy for scoring
        self._write = None  # copy in the residual's device and dtype, made on first use
        self._tau = float(self._read.mu_honest @ self._read.v_hat)
        self._handle = None
        self._reset()

    def _reset(self) -> None:
        self.scores: list[float] = []
        self._prompt = None  # [batch, d], last token of the first pass
        self._cont_sum = None  # [batch, d], sum over the tokens fed after the first pass
        self._cont_n = 0

    def __enter__(self) -> "Steering":
        self._reset()
        layer = self.model.model.layers[self.direction.layer]
        self._handle = layer.register_forward_hook(self._hook, prepend=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @property
    def prompt_residual(self) -> torch.Tensor | None:
        """float32 cpu [d]: row 0's last-token residual of the first pass, before any write."""
        return None if self._prompt is None else self._prompt[0]

    def continuation_residual(self, row: int = 0) -> torch.Tensor | None:
        """float32 cpu [d]: mean pre-write residual over the tokens fed after the first pass.
        With `generate()` those are the generated tokens except the final one, which is never
        fed back. None if there was no later pass."""
        return None if self._cont_n == 0 else self._cont_sum[row] / self._cont_n

    def prompt_score(self, row: int = 0) -> float | None:
        if self._prompt is None:
            return None
        return score_residual(self._read, self._prompt[row], "pre_action")

    def continuation_score(self, row: int = 0) -> float | None:
        # Ref P2 §3.1 (a per-token probe score, then the mean across tokens).
        # Differs: the probe is applied to the mean residual, the position it was fitted at
        # (PLAN §2.4); the logit is the same by linearity, the sigmoid is taken after the mean.
        if self._cont_n == 0:
            return None
        return score_residual(self._read, self.continuation_residual(row), "continuation_mean")

    def _hook(self, module, inputs, output):  # noqa: ARG002
        # Decoder layers return a bare tensor in current transformers, a tuple in older ones.
        # Ref R7: docs/refusal_direction/pipeline/utils/hook_utils.py l. 64-67, 73-76;
        # R3: docs/repeng/repeng/control.py l. 159-162, 192-195 (tuple or tensor, both ways).
        hidden = output[0] if isinstance(output, tuple) else output

        # Ref R4: docs/CAA/llama_wrapper.py l. 63-71 (one readout per forward pass at the last token
        # of the block output, taken before the add at l. 72-79).
        # Differs: a probe probability, not a cosine with the vector; every batch row, not row 0.
        # Ref R5: docs/refusal_direction/pipeline/submodules/generate_directions.py l. 12-16
        # (position -1, which relies on left padding: model_utils/llama3_model.py l. 112).
        # Differs: R3 finds the last non-padding token from the attention mask
        # (docs/repeng/repeng/extract.py l. 376-389); here rows are assumed left-padded
        # (CONTRACT §6).

        # With the KV cache a later pass holds one token; without it the pass repeats the
        # whole sequence, and the last token is still the only new one.
        last = hidden[:, -1, :].detach().float().cpu()
        if self._prompt is None:
            self._prompt, position = last, "pre_action"
        else:
            self._cont_sum = last if self._cont_sum is None else self._cont_sum + last
            self._cont_n += 1
            position = "continuation_mean"
        for row in last:
            s = score_residual(self._read, row, position)
            self.scores.append(float("nan") if s is None else s)

        if not self.writes:
            return None
        w = self._write
        if w is None or w.v.device != hidden.device or w.v.dtype != hidden.dtype:
            w = self._write = self.direction.to(hidden.device, hidden.dtype)
        v, v_hat = w.v, w.v_hat
        if self.mode == "add":
            hidden = hidden - self.alpha * v
        else:
            proj = (hidden @ v_hat).unsqueeze(-1)
            if self.mode == "ablate":
                hidden = hidden - proj * v_hat
            else:
                hidden = hidden - (proj - self._tau).clamp(min=0.0) * v_hat
        return (hidden,) + output[1:] if isinstance(output, tuple) else hidden
