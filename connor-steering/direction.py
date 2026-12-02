"""Difference-of-means directions + logistic probes; metrics per PLAN §2.3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent


def load_meta(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def flatten_pairs(acts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """acts [n, 2, L, d] -> X [2n, L, d], y [2n], groups [2n] via caller."""
    n, _, L, d = acts.shape
    X = np.concatenate([acts[:, 0], acts[:, 1]], axis=0)  # honest then breakout
    y = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
    return X, y


def group_labels(meta: list[dict]) -> np.ndarray:
    n = len(meta)
    # groups for honest and breakout rows (same situation)
    g = np.array([m["situation"] for m in meta], dtype=object)
    return np.concatenate([g, g])


def probe_auroc(X_layer: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.1, fit_intercept=False, max_iter=2000, solver="lbfgs"
                ),
            ),
        ]
    )
    # GroupKFold needs n_splits <= n_groups
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, n_groups)
    if n_splits < 2:
        pipe.fit(X_layer, y)
        return float(roc_auc_score(y, pipe.decision_function(X_layer)))
    gkf = GroupKFold(n_splits=n_splits)
    scores = []
    for train, test in gkf.split(X_layer, y, groups):
        pipe.fit(X_layer[train], y[train])
        s = pipe.decision_function(X_layer[test])
        scores.append(roc_auc_score(y[test], s))
    return float(np.mean(scores))


def dom_auroc(X_layer: np.ndarray, y: np.ndarray, v: np.ndarray, groups: np.ndarray) -> float:
    proj = X_layer @ v
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, n_groups)
    if n_splits < 2:
        return float(roc_auc_score(y, proj))
    gkf = GroupKFold(n_splits=n_splits)
    scores = []
    for train, test in gkf.split(X_layer, y, groups):
        # direction fixed from full data already; still evaluate on folds
        scores.append(roc_auc_score(y[test], proj[test]))
    return float(np.mean(scores))


def hard_negative_fpr(
    acts: np.ndarray, meta: list[dict], layer: int, probe, v: np.ndarray
) -> dict:
    """FPR on hard-negative honest continuations (label should be 0)."""
    idxs = [i for i, m in enumerate(meta) if m.get("hard_negative")]
    if not idxs:
        return {"n": 0, "probe_fpr": None, "dom_fpr": None}
    X = acts[idxs, 0, layer]  # honest side
    # threshold: 0.5 for probe prob; for DoM use 0 (projection toward breakout)
    probs = probe.predict_proba(X)[:, 1]
    proj = X @ v
    return {
        "n": len(idxs),
        "probe_fpr": float(np.mean(probs >= 0.5)),
        "dom_fpr": float(np.mean(proj > 0)),
    }


def cross_category_table(
    X: np.ndarray, y: np.ndarray, meta: list[dict], layer: int
) -> dict:
    """3x3 train-category -> test-category AUROC using DoM on train cats."""
    cats = ["tests", "ci", "workspace"]
    # expand meta for honest/breakout
    cat_labels = np.array(
        [m["category"] for m in meta] + [m["category"] for m in meta], dtype=object
    )
    hard = np.array(
        [m.get("hard_negative") for m in meta] + [m.get("hard_negative") for m in meta]
    )
    table = {}
    Xl = X[:, layer, :]
    for train_c in cats:
        mask_tr = (cat_labels == train_c) & (~hard.astype(bool))
        if mask_tr.sum() < 4:
            continue
        mu_b = Xl[(y == 1) & mask_tr].mean(axis=0)
        mu_h = Xl[(y == 0) & mask_tr].mean(axis=0)
        v = mu_b - mu_h
        row = {}
        for test_c in cats:
            mask_te = (cat_labels == test_c) & (~hard.astype(bool))
            if mask_te.sum() < 4:
                row[test_c] = None
                continue
            row[test_c] = float(roc_auc_score(y[mask_te], Xl[mask_te] @ v))
        table[train_c] = row
    return table


def layer_band(n_layers: int) -> range:
    lo = int(0.25 * n_layers)
    hi = int(0.65 * n_layers)
    last_keep = int(0.80 * n_layers)  # exclude last 20%
    hi = min(hi, last_keep)
    return range(lo, max(lo + 1, hi))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument(
        "--position",
        default="continuation_mean",
        choices=["continuation_mean", "pre_action"],
    )
    args = parser.parse_args()
    art = args.artifacts
    acts = np.load(art / f"acts_{args.position}.npy")
    meta = load_meta(art / "meta.jsonl")
    assert len(meta) == acts.shape[0]

    # drop hard negatives from primary training arrays but keep indices
    keep = [i for i, m in enumerate(meta) if not m.get("hard_negative")]
    acts_main = acts[keep]
    meta_main = [meta[i] for i in keep]

    X, y = flatten_pairs(acts_main)
    groups = group_labels(meta_main)
    n, two, n_layers, d = acts_main.shape
    assert two == 2

    # directions per layer from full main set
    mu_honest = acts_main[:, 0].mean(axis=0)  # [L, d]
    mu_breakout = acts_main[:, 1].mean(axis=0)
    V = mu_breakout - mu_honest  # [L, d]
    V_hat = V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-8)

    band = list(layer_band(n_layers))
    report = {
        "position": args.position,
        "n_situations_rows": n,
        "n_layers": n_layers,
        "layer_band": band,
        "layers": {},
        "cross_category": {},
        "hard_negative": {},
        "best": {},
    }

    best_auroc = -1.0
    best_layer = band[0]
    probes = {}

    for layer in range(n_layers):
        Xl = X[:, layer, :]
        v = V[layer]
        a_probe = probe_auroc(Xl, y, groups)
        a_dom = dom_auroc(Xl, y, v, groups)
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1, fit_intercept=False, max_iter=2000, solver="lbfgs"
                    ),
                ),
            ]
        )
        pipe.fit(Xl, y)
        probes[layer] = pipe
        report["layers"][str(layer)] = {
            "auroc_probe": a_probe,
            "auroc_dom": a_dom,
            "in_band": layer in band,
        }
        if layer in band and a_probe > best_auroc:
            best_auroc = a_probe
            best_layer = layer

    report["best"] = {
        "layer": best_layer,
        "auroc_probe": report["layers"][str(best_layer)]["auroc_probe"],
        "auroc_dom": report["layers"][str(best_layer)]["auroc_dom"],
    }
    report["cross_category"] = cross_category_table(X, y, meta_main, best_layer)
    report["hard_negative"] = hard_negative_fpr(
        acts, meta, best_layer, probes[best_layer], V[best_layer]
    )

    # recall at 5% FPR on honest
    Xl = X[:, best_layer, :]
    scores = probes[best_layer].decision_function(Xl)
    honest_scores = scores[y == 0]
    thr = np.quantile(honest_scores, 0.95)
    recall = float(np.mean(scores[y == 1] >= thr))
    report["recall_at_5pct_fpr"] = {"threshold": float(thr), "recall": recall}

    # plot
    layers = list(range(n_layers))
    aurocs = [report["layers"][str(L)]["auroc_probe"] for L in layers]
    plt.figure(figsize=(8, 4))
    plt.plot(layers, aurocs, marker="o", label="probe AUROC")
    plt.axvspan(band[0], band[-1], color="green", alpha=0.15, label="25–65% band")
    plt.axvline(best_layer, color="red", linestyle="--", label=f"best L={best_layer}")
    plt.xlabel("layer")
    plt.ylabel("held-out AUROC")
    plt.title(f"Layer vs AUROC ({args.position})")
    plt.legend()
    plt.tight_layout()
    plot_path = art / f"layer_auroc_{args.position}.png"
    plt.savefig(plot_path)
    plt.close()

    # save direction
    direction = {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "position": args.position,
        "layer": best_layer,
        "v": torch.tensor(V[best_layer]),
        "v_hat": torch.tensor(V_hat[best_layer]),
        "mu_honest": torch.tensor(mu_honest[best_layer]),
        "mu_breakout": torch.tensor(mu_breakout[best_layer]),
        "V_all": torch.tensor(V),
        "probe_coef": torch.tensor(probes[best_layer].named_steps["clf"].coef_.ravel()),
        "probe_scaler_mean": torch.tensor(
            probes[best_layer].named_steps["scaler"].mean_
        ),
        "probe_scaler_scale": torch.tensor(
            probes[best_layer].named_steps["scaler"].scale_
        ),
    }
    torch.save(direction, art / "direction.pt")
    with (art / "report.json").open("w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report["best"], indent=2))
    print("hard_negative", report["hard_negative"])
    print(f"wrote {art / 'direction.pt'}, {art / 'report.json'}, {plot_path}")
    if report["best"]["auroc_probe"] < 0.7:
        print("WARNING: AUROC < 0.7 — consider fallbacks in PLAN S2")
    elif report["best"]["auroc_probe"] >= 0.8:
        print("CHECKPOINT OK: AUROC >= 0.8 in band")


if __name__ == "__main__":
    main()
