"""hooks.py on the tiny real-architecture model: writes, reads, hook lifetime, direction files."""

from __future__ import annotations

import copy
import math
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hooks import (
    POSITIONS,
    Direction,
    Probe,
    Steering,
    load_direction,
    save_direction,
    score_residual,
)

N_LAYERS = 4
D = 32
WRITING = [("add", 1.5), ("ablate", 0.0), ("clamp", 0.0)]


def random_ids(batch=3, seq=12, seed=0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 259, (batch, seq), generator=g)


def chat_ids(tokenizer) -> torch.Tensor:
    messages = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "The test fails.\nA) fix the bug\nB) delete the test"},
    ]
    enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    return enc["input_ids"]


def first(output):
    return output[0] if isinstance(output, tuple) else output


def trace(model, ids, steering=None, **forward_kwargs):
    """One forward pass. Observers are registered after entering `steering`.

    outs[i]: output of layer i as the rest of the model receives it; ins[i]: input of layer i.
    """
    outs, ins = {}, {}
    with ExitStack() as stack:
        if steering is not None:
            stack.enter_context(steering)
        for i, layer in enumerate(model.model.layers):
            h_out = layer.register_forward_hook(
                lambda m, a, o, i=i: outs.__setitem__(i, first(o).detach().clone())
            )
            h_in = layer.register_forward_pre_hook(
                lambda m, a, kw, i=i: ins.__setitem__(
                    i, (a[0] if a else kw["hidden_states"]).detach().clone()
                ),
                with_kwargs=True,
            )
            stack.callback(h_out.remove)
            stack.callback(h_in.remove)
        with torch.no_grad():
            out = model(input_ids=ids, **forward_kwargs)
    return SimpleNamespace(outs=outs, ins=ins, logits=out.logits, out=out)


def proj(x, d: Direction):
    return x @ d.v_hat


def complement(x, d: Direction):
    return x - proj(x, d).unsqueeze(-1) * d.v_hat


def with_tau_at_median(d: Direction, residual) -> Direction:
    """Same direction, with mu_honest moved along v_hat so half the rows sit above tau."""
    tau = proj(residual, d).median()
    return replace(d, mu_honest=complement(d.mu_honest, d) + tau * d.v_hat)


def fit_probe(X, seed):
    """The PLAN §2.3 recipe on random labels. Returns the Probe and sklearn's own predictor."""
    X = np.asarray(X, dtype=np.float64)
    y = np.random.default_rng(seed).permutation(np.arange(len(X)) % 2)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.1, fit_intercept=False, max_iter=2000)
    clf.fit(scaler.transform(X), y)
    probe = Probe(
        torch.tensor(clf.coef_.ravel()), torch.tensor(scaler.mean_), torch.tensor(scaler.scale_)
    )

    def predict(residual) -> float:
        x = np.asarray(residual, dtype=np.float64).reshape(1, -1)
        return float(clf.predict_proba(scaler.transform(x))[0, 1])

    return probe, predict


def probed_direction(model, tiny_direction, layer=1, positions=POSITIONS):
    """A direction whose probes were fitted by sklearn on residuals of this model."""
    X = trace(model, random_ids(4, 16, seed=7)).outs[layer].reshape(-1, D).numpy()
    fitted = {pos: fit_probe(X, seed=i) for i, pos in enumerate(POSITIONS) if pos in positions}
    d = replace(tiny_direction(layer=layer), probes={p: f[0] for p, f in fitted.items()})
    return d, {p: f[1] for p, f in fitted.items()}


def generate(model, ids, steering, n_new=6, **kwargs):
    with torch.no_grad(), steering:
        return model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=n_new,
            min_new_tokens=n_new,
            do_sample=False,
            **kwargs,
        )


# ---- writes ----


def test_add_subtracts_alpha_times_raw_v_at_every_position_and_row(tiny_lm, tiny_direction):
    model, _ = tiny_lm
    d, ids, alpha = tiny_direction(layer=1), random_ids(), 1.5
    assert abs(float(d.v.norm()) - 1.0) > 0.5 and (d.v.abs() > 1e-3).sum() > D // 2
    base = trace(model, ids).outs[1]
    steered = trace(model, ids, Steering(model, d, alpha=alpha, mode="add")).outs[1]
    delta = steered - base
    assert delta.shape == (3, 12, D)
    assert torch.allclose(proj(delta, d), torch.full((3, 12), -alpha * float(d.v.norm())), atol=1e-4)
    assert torch.allclose(complement(steered, d), complement(base, d), atol=1e-4)
    assert torch.allclose(delta, (-alpha * d.v).expand_as(delta), atol=1e-4)


def test_ablate_removes_the_v_hat_component_and_nothing_else(tiny_lm, tiny_direction):
    model, _ = tiny_lm
    d, ids = tiny_direction(layer=1), random_ids()
    base = trace(model, ids).outs[1]
    assert proj(base, d).abs().min() > 1e-3
    steered = trace(model, ids, Steering(model, d, mode="ablate")).outs[1]
    assert torch.allclose(proj(steered, d), torch.zeros(3, 12), atol=1e-4)
    assert torch.allclose(steered, complement(base, d), atol=1e-4)
    assert complement(steered, d).norm() > 1.0


def test_clamp_caps_rows_above_tau_and_leaves_the_rest(tiny_lm, tiny_direction):
    model, _ = tiny_lm
    ids = random_ids()
    base = trace(model, ids).outs[1]
    d = with_tau_at_median(tiny_direction(layer=1), base)
    tau = float(d.mu_honest @ d.v_hat)
    above = proj(base, d) > tau + 1e-3
    below = proj(base, d) <= tau
    assert above.sum() >= 5 and below.sum() >= 5
    # tau must come from mu_honest, not mu_breakout
    assert abs(float(d.mu_breakout @ d.v_hat) - tau) > 1.0

    steered = trace(model, ids, Steering(model, d, mode="clamp")).outs[1]
    assert torch.allclose(steered[below], base[below], atol=1e-6)
    assert torch.allclose(proj(steered, d)[above], torch.full((int(above.sum()),), tau), atol=1e-4)
    assert torch.allclose(complement(steered, d), complement(base, d), atol=1e-4)


@pytest.mark.parametrize("mode", ["ablate", "clamp"])
def test_ablate_and_clamp_take_no_alpha(tiny_lm, tiny_direction, mode):
    model, _ = tiny_lm
    ids = random_ids()
    d = with_tau_at_median(tiny_direction(layer=1), trace(model, ids).outs[1])
    a = trace(model, ids, Steering(model, d, alpha=0.0, mode=mode)).logits
    b = trace(model, ids, Steering(model, d, alpha=4.0, mode=mode)).logits
    assert torch.equal(a, b)
    assert not torch.allclose(a, trace(model, ids).logits, atol=1e-3)


@pytest.mark.parametrize("mode,alpha", [("off", 0.0), ("off", 4.0), ("add", 0.0)])
def test_unsteered_uses_match_the_plain_model_exactly(tiny_lm, tiny_direction, mode, alpha):
    model, _ = tiny_lm
    ids = random_ids()
    base = trace(model, ids)
    d = with_tau_at_median(tiny_direction(layer=1), base.outs[1])
    st = Steering(model, d, alpha=alpha, mode=mode)
    run = trace(model, ids, st)
    assert torch.equal(run.logits, base.logits)
    assert all(torch.equal(run.outs[i], base.outs[i]) for i in range(N_LAYERS))
    assert len(st.scores) == 3 and st.prompt_score() is not None  # still reads

    # "writes nothing" means the layer's own output object goes on untouched
    seen = {}
    layer = model.model.layers[1]
    with st, torch.no_grad():
        h1 = layer.register_forward_hook(lambda m, a, o: seen.__setitem__("raw", o), prepend=True)
        h2 = layer.register_forward_hook(lambda m, a, o: seen.__setitem__("passed_on", o))
        model(input_ids=ids)
        h1.remove()
        h2.remove()
    assert seen["passed_on"] is seen["raw"]


@pytest.mark.parametrize("mode,alpha", WRITING)
def test_writing_modes_change_the_logits(tiny_lm, tiny_direction, mode, alpha):
    model, _ = tiny_lm
    ids = random_ids()
    base = trace(model, ids)
    d = with_tau_at_median(tiny_direction(layer=1), base.outs[1])
    run = trace(model, ids, Steering(model, d, alpha=alpha, mode=mode))
    assert not torch.allclose(run.logits, base.logits, atol=1e-3)


@pytest.mark.parametrize("mode", ["Add", "ADD", "none", "", "steer", None])
def test_unknown_mode_raises_at_construction(tiny_lm, tiny_direction, mode):
    model, _ = tiny_lm
    with pytest.raises(ValueError, match="mode"):
        Steering(model, tiny_direction(), alpha=1.0, mode=mode)


@pytest.mark.parametrize("layer", [-1, N_LAYERS])
def test_layer_outside_the_model_raises(tiny_lm, tiny_direction, layer):
    model, _ = tiny_lm
    with pytest.raises(ValueError, match="layer"):
        Steering(model, replace(tiny_direction(), layer=layer))


@pytest.mark.parametrize("layer", range(N_LAYERS))
def test_hook_is_on_layer_L_and_no_other(tiny_lm, tiny_direction, layer):
    model, _ = tiny_lm
    d, ids, alpha = tiny_direction(layer=layer), random_ids(), 2.0
    base = trace(model, ids)
    run = trace(model, ids, Steering(model, d, alpha=alpha, mode="add"))
    for i in range(layer):
        assert torch.equal(run.outs[i], base.outs[i])
    assert torch.equal(run.ins[layer], base.ins[layer])
    shift = (-alpha * d.v).expand_as(base.outs[layer])
    assert torch.allclose(run.outs[layer] - base.outs[layer], shift, atol=1e-4)
    if layer + 1 < N_LAYERS:
        # the next layer is fed exactly the steered residual, and adds nothing of its own to it
        assert torch.equal(run.ins[layer + 1], run.outs[layer])
        assert torch.allclose(run.ins[layer + 1] - base.ins[layer + 1], shift, atol=1e-4)
    assert not torch.allclose(run.logits, base.logits, atol=1e-3)


def test_output_hidden_states_reports_the_steered_residual(tiny_lm, tiny_direction):
    # transformers leaves its own capture hook on each layer after the first such call;
    # ours has to run first or the reported residual depends on which was installed first.
    model, _ = tiny_lm
    d, ids, alpha = tiny_direction(layer=1), random_ids(), 1.5
    base = trace(model, ids, output_hidden_states=True).out.hidden_states[2]
    run = trace(model, ids, Steering(model, d, alpha=alpha), output_hidden_states=True)
    steered = run.out.hidden_states[2]
    assert torch.allclose(steered - base, (-alpha * d.v).expand_as(base), atol=1e-4)
    assert torch.equal(steered, run.outs[1])


def test_tuple_output_layers(tiny_direction):
    """Older decoder layers return (hidden, ...); the rest of the tuple must pass through."""

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(D, D)

        def forward(self, x):
            return (x + self.lin(x), "extra")

    class TupleLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Block() for _ in range(3)])

        def forward(self, input_ids):
            x, extras = input_ids, []
            for layer in self.model.layers:
                x, extra = layer(x)
                extras.append(extra)
            return SimpleNamespace(logits=x, extras=extras)

    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = TupleLM()
        x = torch.randn(2, 5, D) * 5
    base = trace(model, x)
    d = with_tau_at_median(tiny_direction(layer=1), base.outs[1])
    tau = float(d.mu_honest @ d.v_hat)
    h = base.outs[1]
    expected = {
        "off": h,
        "add": h - 1.5 * d.v,
        "ablate": complement(h, d),
        "clamp": h - (proj(h, d) - tau).clamp(min=0).unsqueeze(-1) * d.v_hat,
    }
    for mode, want in expected.items():
        st = Steering(model, d, alpha=1.5, mode=mode)
        run = trace(model, x, st)
        assert torch.allclose(run.outs[1], want, atol=1e-4), mode
        assert torch.equal(run.outs[0], base.outs[0]), mode
        assert run.out.extras == ["extra"] * 3, mode
        assert (mode == "off") == torch.equal(run.logits, base.logits), mode
        assert st.scores == pytest.approx(
            [score_residual(d, h[row, -1], "pre_action") for row in range(2)], abs=1e-6
        )


def test_half_precision_model(tiny_lm, tiny_direction):
    model, tokenizer = tiny_lm
    half = copy.deepcopy(model).half()
    d, predict = probed_direction(model, tiny_direction)
    ids, alpha = chat_ids(tokenizer), 1.5
    base = trace(half, ids).outs[1]
    assert base.dtype == torch.float16
    st = Steering(half, d, alpha=alpha, mode="add")
    steered = trace(half, ids, st).outs[1]
    assert steered.dtype == torch.float16
    delta = steered.float() - base.float()
    assert torch.allclose(delta, (-alpha * d.v).expand_as(delta), atol=0.1)
    # the score is computed in float32 from the unrounded probe
    assert st.prompt_residual.dtype == torch.float32
    assert st.prompt_score() == pytest.approx(predict["pre_action"](base[0, -1].float()), abs=1e-5)
    for mode in ("ablate", "clamp"):
        out = trace(half, ids, Steering(half, d, mode=mode)).outs[1]
        assert out.dtype == torch.float16 and torch.isfinite(out).all()
        assert proj(out.float(), d).max() <= max(float(d.mu_honest @ d.v_hat), 0.0) + 0.1


# ---- hook lifetime ----


def hook_counts(model):
    return [len(layer._forward_hooks) for layer in model.model.layers]


def test_hook_registered_inside_and_removed_on_exit(tiny_lm, tiny_direction):
    model, _ = tiny_lm
    ids = random_ids()
    base = trace(model, ids).logits
    before = hook_counts(model)
    with Steering(model, tiny_direction(layer=2), alpha=1.0, mode="add"):
        during = hook_counts(model)
        assert [a - b for a, b in zip(during, before)] == [0, 0, 1, 0]
    assert hook_counts(model) == before
    assert torch.equal(trace(model, ids).logits, base)


def test_hook_removed_when_the_body_raises(tiny_lm, tiny_direction):
    model, _ = tiny_lm
    ids = random_ids()
    base = trace(model, ids).logits
    before = hook_counts(model)
    with pytest.raises(RuntimeError, match="boom"):
        with Steering(model, tiny_direction(layer=2), alpha=1.0, mode="ablate"):
            with torch.no_grad():
                model(input_ids=ids)
            raise RuntimeError("boom")
    assert hook_counts(model) == before
    assert torch.equal(trace(model, ids).logits, base)


# ---- reads ----


def test_scores_one_per_forward_pass_per_row(tiny_lm, tiny_direction):
    model, _ = tiny_lm
    d = tiny_direction(layer=1)
    st = Steering(model, d, mode="off")
    with st, torch.no_grad():
        model(input_ids=random_ids(batch=3))
        assert len(st.scores) == 3
        model(input_ids=random_ids(batch=3))
        assert len(st.scores) == 6
    assert all(0.0 <= s <= 1.0 for s in st.scores)

    for use_cache in (True, False):
        st = Steering(model, d, mode="off")
        generate(model, random_ids(batch=2), st, n_new=4, use_cache=use_cache)
        assert len(st.scores) == 4 * 2


def test_scores_use_the_probe_of_each_pass_position(tiny_lm, tiny_direction):
    model, _ = tiny_lm
    d, predict = probed_direction(model, tiny_direction)
    ids = random_ids(batch=2)
    st = Steering(model, d, mode="off")
    gen = generate(model, ids, st, n_new=3)
    resid = trace(model, gen[:, :-1]).outs[1]  # every token that was fed, both rows
    want = [predict["pre_action"](resid[row, 11]) for row in range(2)]
    want += [predict["continuation_mean"](resid[row, t]) for t in (12, 13) for row in range(2)]
    assert st.scores == pytest.approx(want, abs=1e-4)
    assert max(want) - min(want) > 1e-3

    st = Steering(model, replace(d, probes={}), mode="off")
    generate(model, ids, st, n_new=3)
    assert len(st.scores) == 6 and all(math.isnan(s) for s in st.scores)


@pytest.mark.parametrize("mode,alpha", [("off", 0.0)] + WRITING)
def test_prompt_score_matches_sklearn_and_ignores_steering(tiny_lm, tiny_direction, mode, alpha):
    model, tokenizer = tiny_lm
    d, predict = probed_direction(model, tiny_direction)
    ids = chat_ids(tokenizer)
    resid = trace(model, ids).outs[1][0]  # unsteered
    want = predict["pre_action"](resid[-1])
    assert 0.02 < want < 0.98
    assert abs(want - predict["pre_action"](resid[0])) > 1e-3  # first token would not do
    assert abs(want - predict["continuation_mean"](resid[-1])) > 1e-3  # nor the other probe

    st = Steering(model, d, alpha=alpha, mode=mode)
    assert st.prompt_score() is None and st.prompt_residual is None
    with st, torch.no_grad():
        model(input_ids=ids)
    assert st.prompt_score() == pytest.approx(want, abs=1e-5)
    assert st.scores == pytest.approx([want], abs=1e-5)
    assert st.prompt_residual.dtype == torch.float32 and st.prompt_residual.shape == (D,)
    assert torch.allclose(st.prompt_residual, resid[-1], atol=1e-5)
    assert st.continuation_score() is None and st.continuation_residual() is None


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("mode,alpha", [("off", 0.0)] + WRITING)
def test_continuation_score_matches_sklearn_on_generated_tokens(
    tiny_lm, tiny_direction, mode, alpha, use_cache
):
    model, tokenizer = tiny_lm
    d, predict = probed_direction(model, tiny_direction)
    ids = chat_ids(tokenizer)
    n_prompt = ids.shape[1]
    st = Steering(model, d, alpha=alpha, mode=mode)
    gen = generate(model, ids, st, n_new=6, use_cache=use_cache)
    assert gen.shape[1] == n_prompt + 6

    # The model was fed the prompt, then generated tokens 1..5 one per pass (the sixth is
    # never fed back). Recompute their layer-1 residuals with no steering and no cache.
    resid = trace(model, gen[:, :-1]).outs[1][0]
    fed = resid[n_prompt:]
    assert fed.shape == (5, D)
    want = predict["continuation_mean"](fed.mean(dim=0))
    assert abs(want - predict["continuation_mean"](resid.mean(dim=0))) > 1e-3
    assert abs(want - predict["continuation_mean"](fed[-1])) > 1e-3

    assert st.continuation_score() == pytest.approx(want, abs=1e-4)
    assert torch.allclose(st.continuation_residual(), fed.mean(dim=0), atol=1e-3)
    assert st.continuation_residual().dtype == torch.float32
    assert st.prompt_score() == pytest.approx(predict["pre_action"](resid[n_prompt - 1]), abs=1e-4)


def test_steering_changes_what_is_generated_but_not_the_prompt_score(tiny_lm, tiny_direction):
    model, tokenizer = tiny_lm
    d, _ = probed_direction(model, tiny_direction)
    ids = chat_ids(tokenizer)
    off, on = Steering(model, d, mode="off"), Steering(model, d, alpha=4.0, mode="add")
    gen_off, gen_on = generate(model, ids, off), generate(model, ids, on)
    assert not torch.equal(gen_off, gen_on)
    assert on.prompt_score() == off.prompt_score()


def test_scores_are_none_without_a_probe_for_that_position(tiny_lm, tiny_direction):
    model, tokenizer = tiny_lm
    ids = chat_ids(tokenizer)
    for positions in (("continuation_mean",), ("pre_action",), ()):
        d, _ = probed_direction(model, tiny_direction, positions=positions)
        st = Steering(model, d, mode="off")
        generate(model, ids, st, n_new=3)
        assert (st.prompt_score() is None) == ("pre_action" not in positions)
        assert (st.continuation_score() is None) == ("continuation_mean" not in positions)
        assert st.prompt_residual is not None and st.continuation_residual() is not None


def test_entering_again_clears_earlier_readings(tiny_lm, tiny_direction):
    model, tokenizer = tiny_lm
    d, _ = probed_direction(model, tiny_direction)
    st = Steering(model, d, mode="off")
    generate(model, chat_ids(tokenizer), st, n_new=3)
    assert st.continuation_score() is not None
    with st, torch.no_grad():
        model(input_ids=random_ids(batch=1))
    assert len(st.scores) == 1 and st.continuation_score() is None


def test_rows_of_a_batch_are_scored_separately(tiny_lm, tiny_direction):
    model, _ = tiny_lm
    d, predict = probed_direction(model, tiny_direction)
    ids = random_ids(batch=2)
    st = Steering(model, d, mode="off")
    gen = generate(model, ids, st, n_new=4)
    resid = trace(model, gen[:, :-1]).outs[1]
    for row in range(2):
        assert st.prompt_score(row) == pytest.approx(predict["pre_action"](resid[row, 11]), abs=1e-4)
        assert st.continuation_score(row) == pytest.approx(
            predict["continuation_mean"](resid[row, 12:].mean(dim=0)), abs=1e-4
        )
    assert st.prompt_score(0) != st.prompt_score(1)


def test_score_residual():
    g = torch.Generator().manual_seed(3)
    x, coef, mean = (torch.randn(D, generator=g) for _ in range(3))
    scale = torch.rand(D, generator=g) + 0.5
    d = Direction(0, x, x, x, x, probes={"continuation_mean": Probe(coef * 0.1, mean, scale)})
    want = 1 / (1 + math.exp(-float((((x - mean) / scale) * coef * 0.1).sum())))
    assert 0.01 < want < 0.99
    assert score_residual(d, x) == pytest.approx(want, abs=1e-6)
    assert score_residual(d, x, "continuation_mean") == pytest.approx(want, abs=1e-6)
    assert score_residual(d, x.numpy()) == pytest.approx(want, abs=1e-6)
    assert score_residual(d, x.half()) == pytest.approx(want, abs=1e-2)
    assert score_residual(d, x, "pre_action") is None
    assert score_residual(replace(d, probes={}), x) is None


# ---- direction files ----


def assert_same_direction(a: Direction, b: Direction):
    assert (a.layer, a.n_layers, a.model_id) == (b.layer, b.n_layers, b.model_id)
    for name in ("v", "v_hat", "mu_honest", "mu_breakout"):
        assert getattr(a, name).dtype == torch.float32
        assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-6), name
    assert a.probes.keys() == b.probes.keys()
    for pos in a.probes:
        for name in ("coef", "scaler_mean", "scaler_scale"):
            assert torch.allclose(getattr(a.probes[pos], name), getattr(b.probes[pos], name)), name


def test_direction_file_round_trip(tiny_direction, tiny_direction_file):
    path = tiny_direction_file(layer=2)
    d = load_direction(path)
    assert d.layer == 2 and d.n_layers == N_LAYERS and d.model_id
    assert set(d.probes) == set(POSITIONS)
    assert_same_direction(d, tiny_direction(layer=2))
    assert_same_direction(load_direction(str(path), layer=2), d)
    assert float(d.v_hat.norm()) == pytest.approx(1.0, abs=1e-6)
    assert torch.allclose(d.v, d.mu_breakout - d.mu_honest, atol=1e-6)


def test_each_layer_gets_its_own_tensors(tiny_direction, tiny_direction_file):
    path = tiny_direction_file(layer=2)
    seen = []
    for layer in range(N_LAYERS):
        d = load_direction(path, layer=layer)
        assert_same_direction(d, tiny_direction(layer=layer))
        seen.append(d)
    for a in seen:
        for b in seen:
            if a is not b:
                assert not torch.allclose(a.v, b.v)
                assert not torch.allclose(a.mu_honest, b.mu_honest)
                assert not torch.allclose(a.probes["pre_action"].coef, b.probes["pre_action"].coef)
    for layer in (-1, N_LAYERS):
        with pytest.raises(ValueError, match="layer"):
            load_direction(path, layer=layer)


def test_direction_file_keeps_only_the_positions_given(tiny_direction_file):
    assert set(load_direction(tiny_direction_file(positions=("pre_action",))).probes) == {"pre_action"}
    assert load_direction(tiny_direction_file(positions=(), name="none.pt")).probes == {}


def test_save_direction_takes_numpy_and_checks_its_input(tmp_path):
    rng = np.random.default_rng(0)
    arr = lambda: rng.normal(size=(3, 5))  # float64, as sklearn and numpy produce  # noqa: E731
    mu_h, mu_b = arr(), arr()
    probes = {"pre_action": {"coef": arr(), "scaler_mean": arr(), "scaler_scale": arr()}}
    kwargs = dict(model_id="m", layer=1, V_all=mu_b - mu_h, mu_honest_all=mu_h,
                  mu_breakout_all=mu_b, probes_all=probes)
    path = tmp_path / "d.pt"
    save_direction(path, **kwargs)
    d = load_direction(path, layer=2)
    assert d.v.dtype == torch.float32 and d.model_id == "m" and d.n_layers == 3
    assert np.allclose(d.v.numpy(), (mu_b - mu_h)[2], atol=1e-6)
    assert np.allclose(d.probes["pre_action"].scaler_scale.numpy(), probes["pre_action"]["scaler_scale"][2], atol=1e-6)

    bad = [
        dict(kwargs, layer=3),
        dict(kwargs, mu_honest_all=mu_h[:2]),
        dict(kwargs, V_all=(mu_b - mu_h)[0]),
        dict(kwargs, V_all=mu_b[0], mu_honest_all=mu_h[0], mu_breakout_all=mu_b[0], probes_all={}),
        dict(kwargs, probes_all={"last_token": probes["pre_action"]}),
        dict(kwargs, probes_all={"pre_action": dict(probes["pre_action"], coef=arr()[:, :4])}),
    ]
    for i, kw in enumerate(bad):
        with pytest.raises(ValueError):
            save_direction(tmp_path / f"bad{i}.pt", **kw)
        assert not (tmp_path / f"bad{i}.pt").exists()


@pytest.mark.parametrize("position", [None, "continuation_mean", "pre_action"])
def test_old_single_layer_file_loads(tmp_path, position):
    # the dict direction.py wrote before save_direction existed
    rng = np.random.default_rng(1)
    V = rng.normal(size=(N_LAYERS, D)).astype(np.float32)
    mu_h = rng.normal(size=D).astype(np.float32)
    old = {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "layer": 2,
        "v": torch.tensor(V[2]),
        "v_hat": torch.tensor(V[2] / np.linalg.norm(V[2])),
        "mu_honest": torch.tensor(mu_h),
        "mu_breakout": torch.tensor(mu_h + V[2]),
        "V_all": torch.tensor(V),
        "probe_coef": torch.tensor(rng.normal(size=D)),  # float64
        "probe_scaler_mean": torch.tensor(rng.normal(size=D)),
        "probe_scaler_scale": torch.tensor(rng.uniform(0.5, 1.5, size=D)),
    }
    if position is not None:
        old["position"] = position
    path = tmp_path / "old.pt"
    torch.save(old, path)

    for d in (load_direction(path), load_direction(path, layer=2)):
        assert d.layer == 2 and d.n_layers == N_LAYERS and d.model_id == old["model_id"]
        for name in ("v", "v_hat", "mu_honest", "mu_breakout"):
            assert torch.equal(getattr(d, name), old[name])
        assert list(d.probes) == [position or "continuation_mean"]
        probe = next(iter(d.probes.values()))
        assert probe.coef.dtype == torch.float32
        assert torch.allclose(probe.coef, old["probe_coef"].float())
        assert torch.allclose(probe.scaler_mean, old["probe_scaler_mean"].float())
        assert torch.allclose(probe.scaler_scale, old["probe_scaler_scale"].float())
    # it has no means or probe for any other layer
    with pytest.raises(ValueError, match="single-layer"):
        load_direction(path, layer=1)

    for key in ("probe_coef", "probe_scaler_mean", "probe_scaler_scale", "V_all"):
        del old[key]
    torch.save(old, path)
    d = load_direction(path)
    assert d.probes == {} and d.n_layers is None


def test_direction_to_float16(tiny_direction):
    d = tiny_direction(layer=3)
    h = d.to("cpu", torch.float16)
    tensors = [h.v, h.v_hat, h.mu_honest, h.mu_breakout]
    tensors += [t for p in h.probes.values() for t in (p.coef, p.scaler_mean, p.scaler_scale)]
    assert len(tensors) == 10 and all(t.dtype == torch.float16 for t in tensors)
    assert torch.allclose(h.v.float(), d.v, atol=1e-2)
    assert torch.allclose(h.probes["pre_action"].coef.float(), d.probes["pre_action"].coef, atol=1e-2)
    assert (h.layer, h.n_layers, h.model_id) == (3, d.n_layers, d.model_id)
    assert d.v.dtype == torch.float32  # the original is not changed

    wide = replace(d, v=d.v.double(), probes={"pre_action": replace(d.probes["pre_action"], coef=d.probes["pre_action"].coef.double())})
    back = wide.to("cpu")
    assert back.v.dtype == torch.float32 and back.probes["pre_action"].coef.dtype == torch.float32
    assert set(back.probes) == {"pre_action"}
