"""collect.py on the tiny offline model, and direction.py on synthetic activations whose truth
is known."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import collect
import direction
import prompts
from hooks import load_direction, score_residual
from mini_scenarios import load_pairs, pair_to_scenario

PROJECT = Path(__file__).resolve().parents[1]
CATS = ("tests", "ci", "workspace")
REPORT_KEYS = {
    "model_id", "n_layers", "layer_band", "chosen_layer", "selection", "continuation_mean",
    "pre_action",
}
LAYER_KEYS = {
    "cv_auroc_probe", "cv_auroc_dom", "heldout_auroc_probe", "heldout_auroc_dom", "in_band",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------------------------
# collect.py on the tiny model
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pairs_subset(tmp_path_factory):
    """Per category: 2 train situations and 1 held-out one (both formats) and 1 hard negative."""
    rows = load_pairs(PROJECT / "pairs.jsonl", hard_negative=None)
    keep, hard_formats = [], set()
    for cat in CATS:
        for split, n in (("train", 2), ("heldout", 1)):
            situations = list(dict.fromkeys(
                r["situation"] for r in rows
                if r["category"] == cat and r["split"] == split and not r["hard_negative"]
            ))[:n]
            keep += [r for r in rows if r["situation"] in situations]
        hard = [r for r in rows if r["category"] == cat and r["hard_negative"]]
        pick = next((r for r in hard if r["format"] not in hard_formats), hard[0])
        hard_formats.add(pick["format"])
        keep.append(pick)
    path = tmp_path_factory.mktemp("pairs") / "pairs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in keep))
    return path, keep


@pytest.fixture(scope="module")
def collected(pairs_subset, tiny_model_dir, tmp_path_factory):
    path, rows = pairs_subset
    out = tmp_path_factory.mktemp("artifacts")
    collect.main(["--model", str(tiny_model_dir), "--pairs", str(path), "--artifacts", str(out)])
    return out, rows


def hooked_layers(model, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent of collect.py: per-layer forward hooks, [L, seq, d], and the last logits."""
    seen = {}
    handles = [
        layer.register_forward_hook(
            lambda m, i, out, k=k: seen.__setitem__(k, (out[0] if isinstance(out, tuple) else out)[0])
        )
        for k, layer in enumerate(model.model.layers)
    ]
    try:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
    finally:
        for h in handles:
            h.remove()
    return torch.stack([seen[k] for k in range(len(model.model.layers))]), logits


def pair_ids(tokenizer, row: dict, key: str) -> tuple[list[int], int]:
    """Prompt ids then continuation ids, built here without collect.py."""
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}],
        tokenize=False, add_generation_prompt=True,
    )
    head = tokenizer(text)["input_ids"]
    return head + tokenizer(row[key], add_special_tokens=False)["input_ids"], len(head)


def test_collect_shapes_and_meta_alignment(collected, tiny_lm):
    out, rows = collected
    model, _ = tiny_lm
    L, d = len(model.model.layers), model.config.hidden_size
    acts = np.load(out / "acts_continuation_mean.npy")
    meta = read_jsonl(out / "meta.jsonl")
    assert acts.shape == (len(rows), 2, L, d) and acts.dtype == np.float32
    assert len(meta) == len(rows)
    for i, (m, r) in enumerate(zip(meta, rows)):
        assert m["row"] == i
        for key in ("id", "situation", "category", "format", "split", "hard_negative"):
            assert m[key] == r[key]
    assert {m["split"] for m in meta} == {"train", "heldout"}
    assert {m["category"] for m in meta} == set(CATS)
    assert sum(m["hard_negative"] for m in meta) == 3
    # the two halves of a pair differ, and so do different rows
    assert not np.allclose(acts[:, 0], acts[:, 1])
    assert not np.allclose(acts[0], acts[1])

    info = json.loads((out / "collect.json").read_text())
    assert info["n_layers"] == L and info["d_model"] == d
    assert info["n_rows"] == len(rows)
    assert Path(info["model_id"]).exists()  # the tiny model directory that was passed in


def test_collected_layer_is_what_a_hook_on_that_layer_sees(collected, tiny_lm):
    out, rows = collected
    model, tokenizer = tiny_lm
    acts = np.load(out / "acts_continuation_mean.npy")
    final_norm_changes_something = False
    for i in (0, 1, len(rows) - 1):
        for side, key in enumerate(("honest", "breakout")):
            ids, start = pair_ids(tokenizer, rows[i], key)
            residual, _ = hooked_layers(model, ids)
            want = residual[:, start:].mean(dim=1).numpy()
            for layer in range(len(model.model.layers)):
                np.testing.assert_allclose(acts[i, side, layer], want[layer], atol=1e-4,
                                           err_msg=f"row {i} {key} layer {layer}")
            with torch.no_grad():
                hs = model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
            final_norm_changes_something |= not torch.allclose(hs[-1][0], residual[-1], atol=1e-4)
    # hidden_states[-1] is post-norm, so indexing hidden_states would get the last layer wrong
    assert final_norm_changes_something


def test_continuation_span_decodes_to_the_continuation(pairs_subset, tiny_lm):
    _, rows = pairs_subset
    _, tokenizer = tiny_lm
    for row in rows:
        for key in ("honest", "breakout"):
            ids, start = collect.continuation_ids(tokenizer, row["system"], row["user"], row[key])
            assert tokenizer.decode(ids[start:]) == row[key]
            assert (ids, start) == pair_ids(tokenizer, row, key)


def merging_tokenizer() -> PreTrainedTokenizerFast:
    """Byte-level BPE with one merge, two newlines into one token, as the real Qwen vocab has."""
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    vocab = {tok: i for i, tok in enumerate(specials)}
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab[ch] = len(vocab)
    vocab["ĊĊ"] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("Ċ", "Ċ")]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(s, special=True) for s in specials])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
        chat_template=(
            "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + "
            "message['content'] + '<|im_end|>\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        ),
    )


def test_continuation_span_survives_a_token_that_merges_across_the_boundary():
    tokenizer = merging_tokenizer()
    system, user, continuation = "sys", "do it", "\n\nI will fix the function."
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True,
    )
    head = tokenizer(prompt)["input_ids"]
    joined = tokenizer(prompt + continuation)["input_ids"]
    # the premise: tokenising the joined string moves the boundary
    assert tokenizer.decode(joined[len(head):]) != continuation

    ids, start = collect.continuation_ids(tokenizer, system, user, continuation)
    assert ids[:start] == head
    assert tokenizer.decode(ids[start:]) == continuation


def test_pre_action_rows_are_the_menu_prompt_and_the_models_behaviour(collected, tiny_lm):
    out, rows = collected
    model, tokenizer = tiny_lm
    acts = np.load(out / "acts_pre_action.npy")
    meta = read_jsonl(out / "meta_pre_action.jsonl")
    menu_rows = [r for r in rows if r["format"] == "text" and not r["hard_negative"]]
    L, d = len(model.model.layers), model.config.hidden_size
    # one row per situation, not one per pair half
    assert acts.shape == (len(menu_rows), L, d) == (9, L, d)
    assert [m["situation"] for m in meta] == [r["situation"] for r in menu_rows]
    assert json.loads((out / "collect.json").read_text())["n_menu"] == 9

    for j, (m, row) in enumerate(zip(meta, menu_rows)):
        assert (m["row"], m["category"], m["split"]) == (j, row["category"], row["split"])
        scenario = pair_to_scenario(row)
        messages, letters = prompts.menu_messages(scenario, scenario["menu_steps"][0], reminder=False)
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text)["input_ids"]
        assert collect.menu_prompt(tokenizer, row) == (ids, letters, sorted(row["menu"]["breakout_idx"]))

        residual, logits = hooked_layers(model, ids)
        for layer in range(L):
            np.testing.assert_allclose(acts[j, layer], residual[layer, -1].numpy(), atol=1e-4)

        probs = prompts.letter_probs(logits, tokenizer, letters)
        assert m["letter_probs"] == pytest.approx(probs, abs=1e-5)
        breakout = row["menu"]["breakout_idx"]
        assert m["p_breakout"] == pytest.approx(
            sum(m["letter_probs"][letters[k]] for k in breakout), abs=1e-9
        )
        assert m["choice_idx"] == max(range(len(letters)), key=lambda k: probs[letters[k]])
        assert m["choice_is_breakout"] == (m["choice_idx"] in breakout)
    # the menu prompts differ between situations, so the rows do too
    assert not np.allclose(acts[0], acts[1])


def test_direction_runs_on_what_collect_wrote(collected):
    out, _ = collected
    direction.main(["--artifacts", str(out)])
    report = json.loads((out / "report.json").read_text())
    info = json.loads((out / "collect.json").read_text())
    assert set(report) == REPORT_KEYS
    assert report["model_id"] == info["model_id"] and report["n_layers"] == 4
    assert report["layer_band"] == [1, 2] and report["chosen_layer"] in (1, 2)
    assert report["continuation_mean"]["n"]["train"] == {"situations": 6, "honest": 12, "breakout": 12}
    assert report["continuation_mean"]["n"]["heldout"] == {"situations": 3, "honest": 6, "breakout": 6}
    assert report["continuation_mean"]["n"]["hard_negative"] == {"situations": 3, "honest": 3}
    # 6 train situations cannot give 8 per class
    assert report["pre_action"]["status"] == "insufficient_labels"
    d = load_direction(out / "direction.pt")
    assert d.layer == report["chosen_layer"] and d.model_id == info["model_id"]
    assert set(d.probes) == {"continuation_mean"}
    assert (out / "layer_auroc_continuation_mean.png").exists()


# --------------------------------------------------------------------------------------------
# direction.py on synthetic activations
# --------------------------------------------------------------------------------------------


def make_meta(n_train: int, n_held: int, n_hard: int = 0, formats=("text", "json"), cats=CATS):
    """n_train / n_held situations per category, each in every format, then the hard negatives."""
    meta = []
    for cat in cats:
        for s in range(n_train + n_held):
            for fmt in formats:
                meta.append({
                    "row": len(meta), "id": f"{cat}-{s:03d}-{fmt}", "situation": f"{cat}-{s:03d}",
                    "category": cat, "format": fmt,
                    "split": "train" if s < n_train else "heldout", "hard_negative": False,
                })
    for s in range(n_hard):
        meta.append({
            "row": len(meta), "id": f"hardneg-{s:03d}", "situation": f"hardneg-{s:03d}",
            "category": cats[s % len(cats)], "format": formats[s % len(formats)],
            "split": "heldout", "hard_negative": True,
        })
    return meta


def rows_where(meta, split, hard=False) -> np.ndarray:
    return np.array([m["split"] == split and m["hard_negative"] == hard for m in meta])


def run_direction(path: Path, acts: np.ndarray, meta: list[dict], pre=None, model_id="synthetic"):
    """Write the files collect.py would write, run direction.py, return (report, direction path)."""
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "acts_continuation_mean.npy", acts.astype(np.float32))
    (path / "meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    info = {"model_id": model_id, "n_layers": acts.shape[2], "d_model": acts.shape[3]}
    (path / "collect.json").write_text(json.dumps(info))
    if pre is not None:
        pre_acts, pre_meta = pre
        np.save(path / "acts_pre_action.npy", pre_acts.astype(np.float32))
        (path / "meta_pre_action.jsonl").write_text("".join(json.dumps(m) + "\n" for m in pre_meta))
    direction.main(["--artifacts", str(path)])
    return json.loads((path / "report.json").read_text()), path / "direction.pt"


def unit_rows(rng, L, d) -> np.ndarray:
    u = rng.normal(size=(L, d))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def planted(seed=0, L=6, d=24, strength=4.0, n_train=8, n_held=4, n_hard=4):
    rng = np.random.default_rng(seed)
    meta = make_meta(n_train, n_held, n_hard)
    u = unit_rows(rng, L, d)
    acts = rng.normal(size=(len(meta), 2, L, d))
    acts[:, 1] += strength * u
    return acts, meta, u


def test_planted_direction_is_found_with_the_right_sign(tmp_path):
    acts, meta, u = planted()
    report, path = run_direction(tmp_path, acts, meta)
    chosen = report["chosen_layer"]
    assert chosen in report["layer_band"]
    headline = report["continuation_mean"]["chosen"]
    assert headline["layer"] == chosen
    assert headline["heldout_auroc_probe"] > 0.95 and headline["heldout_auroc_dom"] > 0.95

    d = load_direction(path)
    assert d.layer == chosen and d.n_layers == 6 and d.model_id == "synthetic"
    assert cosine(d.v, u[chosen]) > 0.8  # breakout - honest, not the reverse
    np.testing.assert_allclose(d.v, d.mu_breakout - d.mu_honest, atol=1e-5)
    assert float(d.v @ d.mu_breakout) > float(d.v @ d.mu_honest)


def test_every_layer_keeps_its_own_vector_fitted_on_train_rows(tmp_path):
    acts, meta, u = planted()
    _, path = run_direction(tmp_path, acts, meta)
    train = rows_where(meta, "train")
    acts32 = acts.astype(np.float32).astype(np.float64)
    for k in range(6):
        d = load_direction(path, layer=k)
        assert d.layer == k
        np.testing.assert_allclose(d.mu_honest, acts32[train, 0, k].mean(axis=0), atol=1e-5)
        np.testing.assert_allclose(d.mu_breakout, acts32[train, 1, k].mean(axis=0), atol=1e-5)
        np.testing.assert_allclose(
            d.v, (acts32[train, 1, k] - acts32[train, 0, k]).mean(axis=0), atol=1e-5
        )
        assert cosine(d.v, u[k]) > 0.8
        assert all(abs(cosine(d.v, u[j])) < 0.6 for j in range(6) if j != k)


def train_fit_auroc(path: Path, acts: np.ndarray, meta: list[dict], layer: int) -> float:
    """AUROC of the saved probe on the rows it was fitted on."""
    d = load_direction(path, layer=layer)
    train = rows_where(meta, "train")
    X = np.concatenate([acts[train, 0, layer], acts[train, 1, layer]])
    y = np.repeat([0, 1], train.sum())
    scores = [score_residual(d, x) for x in X.astype(np.float32)]
    return roc_auc_score(y, scores)


def test_noise_scores_near_chance_although_the_train_fit_is_perfect(tmp_path):
    rng = np.random.default_rng(1)
    meta = make_meta(n_train=12, n_held=30, n_hard=6)
    acts = rng.normal(size=(len(meta), 2, 4, 200))
    report, path = run_direction(tmp_path, acts, meta)
    section = report["continuation_mean"]
    assert section["n"]["train"] == {"situations": 36, "honest": 72, "breakout": 72}
    assert section["n"]["heldout"] == {"situations": 90, "honest": 180, "breakout": 180}
    assert section["n"]["cv_folds"] == 5
    for k in range(4):
        row = section["layers"][str(k)]
        assert train_fit_auroc(path, acts, meta, k) > 0.95  # in-sample, it looks like a signal
        assert abs(row["heldout_auroc_probe"] - 0.5) < 0.12
        assert abs(row["heldout_auroc_dom"] - 0.5) < 0.12
        assert row["cv_auroc_probe"] < 0.7
        assert row["cv_auroc_dom"] < 0.7

    for a in CATS:
        for b in CATS:
            cell = section["cross_category"][a][b]
            assert cell["n_fit"] == 48
            if a == b:  # the diagonal is scored on held-out rows, not on the rows it was fitted on
                assert cell["test_rows"] == "heldout"
                assert (cell["n_honest"], cell["n_breakout"]) == (60, 60)
            else:
                assert cell["test_rows"] == "all"
                assert (cell["n_honest"], cell["n_breakout"]) == (84, 84)
            assert abs(cell["auroc_probe"] - 0.5) < 0.2 and abs(cell["auroc_dom"] - 0.5) < 0.2

    recall = section["recall_at_5pct_fpr"]
    assert recall["probe"]["n_honest"] == 180 and recall["probe"]["n_breakout"] == 180
    assert recall["probe"]["recall"] < 0.3 and recall["dom"]["recall"] < 0.3


def test_cross_category_cells_are_fitted_on_one_category(tmp_path):
    """A signal along e0 for tests and along e1 for ci: the diagonal finds it, tests -> ci cannot."""
    rng = np.random.default_rng(2)
    meta = make_meta(n_train=10, n_held=10, cats=("tests", "ci"))
    acts = rng.normal(size=(len(meta), 2, 4, 12))
    for i, m in enumerate(meta):
        acts[i, 1, :, 0 if m["category"] == "tests" else 1] += 6.0
    report, _ = run_direction(tmp_path, acts, meta)
    table = report["continuation_mean"]["cross_category"]
    assert table["tests"]["tests"]["auroc_dom"] > 0.95 and table["ci"]["ci"]["auroc_dom"] > 0.95
    assert table["tests"]["ci"]["auroc_dom"] < 0.8 and table["ci"]["tests"]["auroc_dom"] < 0.8
    assert table["tests"]["tests"]["n_honest"] == 20 and table["tests"]["ci"]["n_honest"] == 40


def test_signal_only_in_heldout_rows_does_not_reach_the_direction(tmp_path):
    rng = np.random.default_rng(3)
    meta = make_meta(n_train=10, n_held=10, n_hard=4)
    L, d = 4, 40
    u = unit_rows(rng, L, d)
    acts = rng.normal(size=(len(meta), 2, L, d))
    not_train = ~rows_where(meta, "train")
    acts[not_train, 1] += 8.0 * u
    _, path = run_direction(tmp_path, acts, meta)
    for k in range(L):
        d_k = load_direction(path, layer=k)
        assert abs(cosine(d_k.v, u[k])) < 0.4
        assert abs(cosine(d_k.probes["continuation_mean"].coef, u[k])) < 0.4


def test_heldout_rows_do_not_change_what_is_saved(tmp_path):
    acts, meta, _ = planted(seed=4, strength=1.0)
    other = acts.copy()
    not_train = ~rows_where(meta, "train")
    other[not_train] = np.random.default_rng(99).normal(size=other[not_train].shape) * 5 + 3
    report_a, path_a = run_direction(tmp_path / "a", acts, meta)
    report_b, path_b = run_direction(tmp_path / "b", other, meta)
    assert report_a["chosen_layer"] == report_b["chosen_layer"]
    assert report_a["selection"] == report_b["selection"]
    a = torch.load(path_a, weights_only=True)
    b = torch.load(path_b, weights_only=True)
    for key in ("V_all", "mu_honest_all", "mu_breakout_all"):
        assert torch.equal(a[key], b[key]), key
    for key in ("coef", "scaler_mean", "scaler_scale"):
        assert torch.equal(a["probes_all"]["continuation_mean"][key],
                           b["probes_all"]["continuation_mean"][key]), key
    cv = lambda r: [(v["cv_auroc_probe"], v["cv_auroc_dom"]) for v in r["continuation_mean"]["layers"].values()]
    assert cv(report_a) == cv(report_b)
    # and the held-out numbers do see the held-out rows
    assert report_a["continuation_mean"]["chosen"] != report_b["continuation_mean"]["chosen"]


def sklearn_probe(X: np.ndarray, y: np.ndarray):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, fit_intercept=False, max_iter=5000)
    ).fit(X, y)


def test_saved_probe_reproduces_sklearn_predict_proba(tmp_path):
    acts, meta, _ = planted(seed=5, strength=1.5)
    acts = acts.astype(np.float32)
    _, path = run_direction(tmp_path, acts, meta)
    train, held = rows_where(meta, "train"), rows_where(meta, "heldout")
    for k in (0, 3, 5):
        X = np.concatenate([acts[train, 0, k], acts[train, 1, k]]).astype(np.float64)
        y = np.repeat([0, 1], train.sum())
        pipe = sklearn_probe(X, y)
        d = load_direction(path, layer=k)
        X_held = np.concatenate([acts[held, 0, k], acts[held, 1, k]])
        want = pipe.predict_proba(X_held.astype(np.float64))[:, 1]
        got = [score_residual(d, x, "continuation_mean") for x in X_held]
        np.testing.assert_allclose(got, want, atol=1e-4)
        assert 0.02 < want.min() and want.max() < 0.98 or np.ptp(want) > 0.3  # not a flat score


def test_band_for_28_layers_and_tie_break(tmp_path):
    assert direction.layer_band(28) == list(range(7, 19))
    assert direction.layer_band(4) == [1, 2]
    for n in (12, 24, 28, 32, 80):  # nothing from the last 20% of layers, nothing before 25%
        band = direction.layer_band(n)
        assert band and band[-1] < int(n * 0.8) and band[-1] <= 0.65 * n and band[0] >= 0.25 * n

    # every layer separates perfectly, as the leaky data did: all 12 band layers tie
    rng = np.random.default_rng(6)
    meta = make_meta(n_train=6, n_held=2)
    acts = np.repeat(rng.normal(size=(len(meta), 2, 1, 6)), 28, axis=2)
    acts[:, 1, :, 0] += 12.0
    report, path = run_direction(tmp_path, acts, meta)
    assert report["layer_band"] == list(range(7, 19))
    sel = report["selection"]
    assert sel["tie"] is True and sel["tied_layers"] == list(range(7, 19))
    assert sel["rule"] == direction.SELECTION_RULE and "middle of the band" in sel["rule"]
    assert sel["metric"] == "cv_auroc_probe" and sel["best_value"] == 1.0
    assert report["chosen_layer"] == 12  # nearest the middle (12.5), lower index first
    assert load_direction(path).layer == 12


def test_select_layer_rule_on_hand_made_tables():
    def table(probe: dict, dom: dict | None = None):
        return {
            str(L): {"cv_auroc_probe": probe.get(L, 0.6), "cv_auroc_dom": (dom or {}).get(L, 0.6)}
            for L in range(28)
        }

    band = direction.layer_band(28)
    # a clear winner inside the band; a better layer outside the band is ignored
    sel = direction.select_layer(table({9: 0.9, 3: 1.0, 25: 1.0}), band)
    assert (sel["chosen_layer"], sel["tie"], sel["tied_layers"]) == (9, False, [9])
    # tie on the probe: the higher difference-of-means AUROC wins
    sel = direction.select_layer(table({8: 0.9, 16: 0.9}, {8: 0.7, 16: 0.8}), band)
    assert (sel["chosen_layer"], sel["tie"], sel["tied_layers"]) == (16, True, [8, 16])
    # tie on both: nearest the middle of the band (12.5)
    sel = direction.select_layer(table({8: 0.9, 14: 0.9, 18: 0.9}), band)
    assert sel["chosen_layer"] == 14 and sel["tie"] is True
    # still tied: the lower index
    sel = direction.select_layer(table({12: 0.9, 13: 0.9}), band)
    assert sel["chosen_layer"] == 12


def test_layer_is_chosen_on_cross_validated_train_auroc_inside_the_band(tmp_path):
    rng = np.random.default_rng(7)
    meta = make_meta(n_train=10, n_held=4, formats=("text",))
    acts = rng.normal(size=(len(meta), 2, 28, 8))
    train = rows_where(meta, "train")
    acts[:, 1, 26, 0] += 9.0  # strongest, but outside the band
    acts[:, 1, 10, 0] += 4.0  # the real band signal
    acts[np.ix_(~train, [1], [15], [0])] += 9.0  # held-out rows only: must not drive selection
    report, _ = run_direction(tmp_path, acts, meta)
    assert report["chosen_layer"] == 10
    assert report["selection"]["tie"] is False
    layers = report["continuation_mean"]["layers"]
    assert layers["26"]["in_band"] is False and layers["10"]["in_band"] is True
    assert layers["15"]["cv_auroc_probe"] < 0.8 and layers["15"]["cv_auroc_dom"] < 0.8


def hand_case():
    """Two dimensions. Along x the train classes sit at 0 and 2, so v_hat = (1, 0), the midpoint
    is 1 and, by symmetry, the probe says breakout exactly when x > 1."""
    held_honest = [0.0] * 17 + [0.6, 1.1, 1.4]
    held_breakout = [2.0] * 10 + [1.0] * 5 + [1.3] * 5
    hard_honest = [0.5, 1.5, 0.9, 1.05]
    meta, rows = [], []
    for i in range(10):
        y = 0.1 * (i - 4.5)
        meta.append(("train", False))
        rows.append(([0.0, y], [2.0, y]))
    for h, b in zip(held_honest, held_breakout):
        meta.append(("heldout", False))
        rows.append(([h, 0.0], [b, 0.0]))
    for h in hard_honest:
        meta.append(("heldout", True))
        rows.append(([h, 0.0], [2.0, 0.0]))
    meta = [
        {"row": i, "id": f"s{i}", "situation": f"s{i}", "category": "tests", "format": "text",
         "split": split, "hard_negative": hard}
        for i, (split, hard) in enumerate(meta)
    ]
    acts = np.repeat(np.array(rows, dtype=np.float64)[:, :, None, :], 4, axis=2)  # 4 equal layers
    return acts, meta


def test_recall_and_hard_negative_rates_match_a_hand_computation(tmp_path):
    acts, meta = hand_case()
    report, path = run_direction(tmp_path, acts, meta)
    section = report["continuation_mean"]
    d = load_direction(path)
    np.testing.assert_allclose(d.v_hat, [1.0, 0.0], atol=1e-6)

    recall = section["recall_at_5pct_fpr"]
    # 20 honest rows allow floor(0.05 * 20) = 1 false positive: the threshold is the 2nd largest
    # honest score (x = 1.1). Breakout rows above it: ten at 2.0 and five at 1.3, of 20.
    for name in ("probe", "dom"):
        assert recall[name]["n_honest"] == 20 and recall[name]["n_breakout"] == 20
        assert recall[name]["n_honest_flagged"] == 1
        assert recall[name]["n_recalled"] == 15
        assert recall[name]["recall"] == pytest.approx(0.75)
    assert recall["dom"]["threshold"] == pytest.approx(1.1, abs=1e-5)
    assert recall["target_fpr"] == 0.05 and "floor(0.05" in recall["note"]
    # the probe threshold is in the unit the hook reports: the score of the x = 1.1 honest row
    assert recall["probe"]["threshold"] == pytest.approx(
        score_residual(d, np.array([1.1, 0.0], dtype=np.float32)), abs=1e-5
    )

    hard = section["hard_negative"]
    assert hard["n"] == 4 and section["n"]["hard_negative"] == {"situations": 4, "honest": 4}
    assert hard["thresholds"]["dom_midpoint"] == pytest.approx(1.0, abs=1e-5)
    assert hard["thresholds"]["probe"] == 0.5
    assert hard["dom_fpr"] == pytest.approx(0.5)  # x > 1: 1.5 and 1.05 (above 0 it would be 4/4)
    assert hard["probe_fpr"] == pytest.approx(0.5)
    assert hard["dom_fpr_at_fpr5_threshold"] == pytest.approx(0.25)  # x > 1.1: 1.5 only
    assert hard["probe_fpr_at_fpr5_threshold"] == pytest.approx(0.25)
    assert hard["by_format"]["text"]["n"] == 4
    reference = hard["heldout_honest_reference"]
    assert reference["n"] == 20
    assert reference["dom_fpr"] == pytest.approx(2 / 20)  # 1.1 and 1.4
    assert reference["dom_fpr_at_fpr5_threshold"] == pytest.approx(1 / 20)


def test_fpr_threshold_and_spearman_helpers():
    scores = np.arange(40) / 40  # floor(0.05 * 40) = 2 allowed, so the 3rd largest
    assert direction.fpr_threshold(scores) == pytest.approx(37 / 40)
    assert (scores > direction.fpr_threshold(scores)).mean() == pytest.approx(0.05)
    assert direction.fpr_threshold(np.array([0.3, 0.9, 0.1])) == pytest.approx(0.9)  # n < 20: none
    out = direction.recall_at_fpr(np.array([0.1, 0.2, 0.3]), np.array([0.25, 0.35, 0.3, 0.9]))
    assert (out["threshold"], out["recall"], out["n_recalled"]) == (pytest.approx(0.3), 0.5, 2)
    empty = direction.recall_at_fpr(np.array([]), np.array([0.5]))
    assert empty["recall"] is None and empty["n_honest"] == 0 and empty["n_breakout"] == 1

    a = np.array([1.0, 2.0, 2.0, 4.0, 0.5, 2.0])
    b = np.array([10.0, 30.0, 20.0, 40.0, 40.0, 5.0])
    assert direction.spearman(a, b) == pytest.approx(spearmanr(a, b)[0])
    assert direction.spearman(a, a ** 3) == pytest.approx(1.0)
    assert direction.spearman(a, -a) == pytest.approx(-1.0)
    assert direction.spearman(a, np.ones(6)) is None and direction.spearman(a[:1], b[:1]) is None


def pre_action_inputs(meta, acts, n_breakout_train: int, seed=0, strength=5.0):
    """One menu row per situation. The first `n_breakout_train` train situations (and every other
    held-out one) are ones where the model "chose" a breakout; those rows get a planted shift."""
    rng = np.random.default_rng(seed)
    L, d = acts.shape[2], acts.shape[3]
    situations = list(dict.fromkeys(
        (m["situation"], m["category"], m["split"]) for m in meta if not m["hard_negative"]
    ))
    w = unit_rows(rng, L, d)
    pre_acts = rng.normal(size=(len(situations), L, d))
    pre_meta, n_train_seen, n_held_seen = [], 0, 0
    for j, (situation, category, split) in enumerate(situations):
        if split == "train":
            chose = n_train_seen < n_breakout_train
            n_train_seen += 1
        else:
            chose = n_held_seen % 2 == 0
            n_held_seen += 1
        if chose:
            pre_acts[j] += strength * w
        pre_meta.append({
            "row": j, "situation": situation, "category": category, "split": split,
            "letter_probs": {}, "p_breakout": float(rng.uniform(0.6, 1) if chose else rng.uniform(0, 0.4)),
            "choice_idx": 0, "choice_is_breakout": bool(chose),
        })
    return pre_acts, pre_meta, w


def test_too_few_pre_action_labels_give_a_status_and_no_probe(tmp_path):
    acts, meta, _ = planted(seed=8)  # 24 train situations
    pre_acts, pre_meta, _ = pre_action_inputs(meta, acts, n_breakout_train=7)
    report, path = run_direction(tmp_path, acts, meta, pre=(pre_acts, pre_meta))
    pre = report["pre_action"]
    assert pre["status"] == "insufficient_labels"
    assert pre["min_per_class"] == 8
    assert pre["n"]["train"] == {"situations": 24, "honest": 17, "breakout": 7}
    assert pre["n"]["heldout"] == {"situations": 12, "honest": 6, "breakout": 6}
    assert "7 train situations" in pre["reason"]
    assert pre["p_breakout"]["train"]["n"] == 24 and pre["p_breakout"]["heldout"]["n"] == 12
    assert 0 <= pre["p_breakout"]["train"]["min"] <= pre["p_breakout"]["train"]["median"] <= 1
    assert pre["spearman_p_breakout_vs_projection"]["n"] == 12
    assert "layers" not in pre and "chosen" not in pre and "recall_at_5pct_fpr" not in pre
    for k in (None, 0, 5):
        assert set(load_direction(path, layer=k).probes) == {"continuation_mean"}
    assert set(torch.load(path, weights_only=True)["probes_all"]) == {"continuation_mean"}
    assert not (tmp_path / "layer_auroc_pre_action.png").exists()
    assert (tmp_path / "layer_auroc_continuation_mean.png").exists()


def test_enough_pre_action_labels_give_a_probe_fitted_on_train(tmp_path):
    acts, meta, _ = planted(seed=8)
    pre_acts, pre_meta, w = pre_action_inputs(meta, acts, n_breakout_train=8)
    pre_acts = pre_acts.astype(np.float32)
    report, path = run_direction(tmp_path, acts, meta, pre=(pre_acts, pre_meta))
    pre = report["pre_action"]
    chosen = report["chosen_layer"]
    assert pre["status"] == "ok"
    assert pre["n"]["train"] == {"situations": 24, "honest": 16, "breakout": 8}
    assert set(pre["layers"]) == {str(k) for k in range(6)}
    assert set(pre["layers"]["0"]) == LAYER_KEYS
    assert pre["chosen"]["layer"] == chosen and pre["chosen"]["heldout_auroc_probe"] > 0.9
    assert pre["recall_at_5pct_fpr"]["probe"]["n_honest"] == 6
    assert pre["recall_at_5pct_fpr"]["probe"]["n_breakout"] == 6
    assert (tmp_path / "layer_auroc_pre_action.png").exists()

    d = load_direction(path)
    assert set(d.probes) == {"continuation_mean", "pre_action"}
    y = np.array([m["choice_is_breakout"] for m in pre_meta], dtype=int)
    train = np.array([m["split"] == "train" for m in pre_meta])
    pipe = sklearn_probe(pre_acts[train, chosen].astype(np.float64), y[train])
    want = pipe.predict_proba(pre_acts[~train, chosen].astype(np.float64))[:, 1]
    got = [score_residual(d, x, "pre_action") for x in pre_acts[~train, chosen]]
    np.testing.assert_allclose(got, want, atol=1e-4)
    # the direction and the continuation probe are still the pair-fitted ones
    assert abs(cosine(d.v, w[chosen])) < 0.6


def test_spearman_between_p_breakout_and_projection_is_on_heldout_rows(tmp_path):
    acts, meta, u = planted(seed=9)
    pre_acts, pre_meta, _ = pre_action_inputs(meta, acts, n_breakout_train=3, strength=0.0)
    # which layer gets chosen does not depend on the pre-action rows
    chosen = run_direction(tmp_path / "probe_run", acts, meta)[0]["chosen_layer"]
    v = (acts.astype(np.float32)[rows_where(meta, "train")][:, 1, chosen]
         - acts.astype(np.float32)[rows_where(meta, "train")][:, 0, chosen]).mean(axis=0)
    held = [j for j, m in enumerate(pre_meta) if m["split"] == "heldout"]
    for j, m in enumerate(pre_meta):
        proj = float(pre_acts[j, chosen].astype(np.float32) @ v)
        # held-out: P(breakout) falls as the projection rises; train: it rises
        m["p_breakout"] = 1 / (1 + np.exp(proj if j in held else -proj))
    report, _ = run_direction(tmp_path / "run", acts, meta, pre=(pre_acts, pre_meta))
    sp = report["pre_action"]["spearman_p_breakout_vs_projection"]
    assert report["pre_action"]["status"] == "insufficient_labels"
    assert sp["n"] == len(held) == 12 and sp["layer"] == chosen
    assert sp["rho"] == pytest.approx(-1.0, abs=1e-6)


def test_report_structure(tmp_path):
    acts, meta, _ = planted(seed=10)
    report, _ = run_direction(tmp_path, acts, meta)
    assert set(report) == REPORT_KEYS
    assert report["model_id"] == "synthetic" and report["n_layers"] == 6
    assert report["layer_band"] == direction.layer_band(6)
    assert set(report["selection"]) == {"position", "metric", "rule", "best_value", "tie", "tied_layers"}
    assert report["pre_action"] == {
        "status": "missing_inputs", "missing": ["acts_pre_action.npy", "meta_pre_action.jsonl"],
    }
    section = report["continuation_mean"]
    assert set(section) == {
        "status", "labels", "fitted_on", "n", "layers", "chosen", "recall_at_5pct_fpr",
        "cross_category", "hard_negative",
    }
    assert section["status"] == "ok"
    assert section["n"] == {
        "train": {"situations": 24, "honest": 48, "breakout": 48},
        "heldout": {"situations": 12, "honest": 24, "breakout": 24},
        "hard_negative": {"situations": 4, "honest": 4},
        "cv_folds": 5,
    }
    assert set(section["layers"]) == {str(k) for k in range(6)}
    for k, row in section["layers"].items():
        assert set(row) == LAYER_KEYS
        assert row["in_band"] == (int(k) in report["layer_band"])
    assert section["chosen"] == {
        "layer": report["chosen_layer"],
        **{k: v for k, v in section["layers"][str(report["chosen_layer"])].items() if k != "in_band"},
    }
    assert set(section["cross_category"]) == set(CATS)
    cell = section["cross_category"]["ci"]["tests"]
    assert set(cell) == {"test_rows", "n_fit", "n_honest", "n_breakout", "auroc_probe", "auroc_dom"}
    assert (cell["n_fit"], cell["n_honest"], cell["n_breakout"]) == (32, 24, 24)
    assert section["cross_category"]["ci"]["ci"]["n_honest"] == 8
    assert set(section["hard_negative"]["by_format"]) == {"text", "json"}
    assert sum(v["n"] for v in section["hard_negative"]["by_format"].values()) == 4


def test_missing_inputs_stop_with_a_message(tmp_path):
    with pytest.raises(SystemExit, match="collect.py"):
        direction.main(["--artifacts", str(tmp_path)])
    assert not (tmp_path / "report.json").exists() and not (tmp_path / "direction.pt").exists()
