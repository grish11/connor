"""Difference-of-means directions and logistic probes at every layer: the fitting half of PLAN
task S2 (§2.3).

Draws on reference rows R2 and R5 (difference of means per layer), R6 (dropping the last 20% of
layers), R9 (difference-of-means and logistic-regression probes, scaling) and R10 (AUROC, recall
at a fixed false-positive rate). Each function says where it follows or departs.

Reads what collect.py wrote and writes one `report.json`, one `direction.pt` (all layers, through
`hooks.save_direction`) and the layer-vs-AUROC plots.

Everything that is saved is fitted on `split == "train"` rows only. Per layer the report gives the
cross-validated AUROC within train (GroupKFold by situation; scaler, probe and direction refitted
in every fold) and the AUROC on the held-out split. The layer is chosen on the cross-validated
number, so the held-out number at the chosen layer is not biased by the choice.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from hooks import save_direction

ROOT = Path(__file__).resolve().parent
INFO_FILE = "collect.json"

PROBE_C = 0.1
N_FOLDS = 5
TARGET_FPR = 0.05
MIN_PER_CLASS = 8  # train situations per class needed before a pre-action probe is fitted
TIE_EPS = 1e-9

SELECTION_RULE = (
    "highest cross-validated train AUROC of the continuation_mean probe among the band layers; "
    "ties (equal to within 1e-9) go to the higher cross-validated difference-of-means AUROC, "
    "then to the layer nearest the middle of the band, then to the lower index"
)
SMALL_N_NOTE = (
    "The threshold is the (k+1)-th largest score of the held-out honest rows, k = floor(0.05 * "
    "n_honest), and a row is flagged when its score is above it, so at most 5% of those rows are "
    "flagged. The probe never trained on them. With this few rows one honest row moves the "
    "threshold and one breakout row moves recall by 1/n_breakout; read the counts."
)


@dataclass
class Fit:
    """One layer's direction and probe, each [d] float64."""

    mu_honest: np.ndarray
    mu_breakout: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray

    @property
    def v(self) -> np.ndarray:
        return self.mu_breakout - self.mu_honest

    @property
    def v_hat(self) -> np.ndarray:
        return self.v / max(float(np.linalg.norm(self.v)), 1e-12)

    def logit(self, X: np.ndarray) -> np.ndarray:
        """Probe logit, computed the way hooks.score_residual does before its sigmoid.

        Ref R9: docs/deception-detection/deception_detection/detectors.py l. 354-367 (subtract
        the scaler mean, divide by its scale, dot with the coefficients).
        Differs: one layer per probe, so no mean over layers (their l. 155-159).
        """
        return ((X - self.scaler_mean) / self.scaler_scale) @ self.coef

    def proj(self, X: np.ndarray) -> np.ndarray:
        return X @ self.v_hat

    @property
    def midpoint(self) -> float:
        """Halfway between the two class means along v_hat."""
        return float((self.mu_honest + self.mu_breakout) @ self.v_hat / 2)


@dataclass
class Data:
    """Row-aligned samples for one position. Hard negatives are in neither train nor heldout."""

    X: np.ndarray  # [n, L, d]
    y: np.ndarray  # 0 honest, 1 breakout
    group: np.ndarray  # situation
    category: np.ndarray
    train: np.ndarray  # bool masks
    heldout: np.ndarray

    def layer(self, layer: int) -> np.ndarray:
        return self.X[:, layer].astype(np.float64)


def fit(X: np.ndarray, y: np.ndarray) -> Fit:
    """One layer's class means and probe.

    Direction, breakout minus honest:
    Ref R2: docs/CAA/generate_vectors.py l. 110-114 (`(pos - neg).mean(dim=0)`, positive = the
    behaviour). Ref R5: docs/refusal_direction/pipeline/submodules/generate_directions.py
    l. 42-48 (mean of one class minus mean of the other). Ref R9:
    docs/deception-detection/deception_detection/detectors.py l. 207-216 (`pos_mean - neg_mean`).
    Differs: none in the formula; the rows are the caller's, and every caller passes train rows.

    Probe: StandardScaler, then LogisticRegression(fit_intercept=False).
    Ref R9: docs/deception-detection/deception_detection/detectors.py l. 300-351.
    Differs: C = 0.1 (PLAN §2.3) where their code defaults to reg_coeff=1e3, C = 0.001 (l. 315,
    347); one probe per layer instead of one over the concatenated layers (l. 329-332), because
    the hook reads a single layer; one sample per continuation (its token mean) instead of one
    per token, to match what the hook scores.
    """
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=PROBE_C, fit_intercept=False, max_iter=5000)
    clf.fit(scaler.transform(X), y)
    return Fit(
        X[y == 0].mean(axis=0), X[y == 1].mean(axis=0), scaler.mean_, scaler.scale_, clf.coef_[0]
    )


def both_classes(y: np.ndarray) -> bool:
    return bool((y == 0).any() and (y == 1).any())


def auroc(y: np.ndarray, scores: np.ndarray) -> float | None:
    """Ref R10: docs/deception-detection/deception_detection/metrics.py l. 64-84 (roc_auc_score
    with the deceptive class as 1). Differs: None, not an error, when a class is missing."""
    return float(roc_auc_score(y, scores)) if both_classes(y) else None


def layer_band(n_layers: int) -> list[int]:
    """Layers at 25-65% of depth (L / n_layers) that are not among the last 20% of layers.
    28 layers give 7..18.

    Ref R6: docs/refusal_direction/pipeline/submodules/select_direction.py l. 106-110 (a
    direction is discarded when `layer >= int(n_layer * (1.0 - 0.20))`).
    Differs: integer arithmetic for the same cut; the 25-65% window is PLAN §2.3's addition; and
    the layer is then ranked by cross-validated AUROC (select_layer), not by their refusal,
    steering and KL scores, which need steered runs and belong to sweep.py.
    """
    return [
        L
        for L in range(n_layers)
        if 25 * n_layers <= 100 * L <= 65 * n_layers and L < (4 * n_layers) // 5
    ]


def cv_folds(y: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold by situation. A fold is dropped if either side lacks a class, which can happen
    with behaviour labels but not with pairs.

    No reference row cross-validates: R2, R5 and R9 fit on one dataset and test on others. We
    have one small dataset, so PLAN §2.3 asks for grouped folds."""
    n_splits = min(N_FOLDS, len(set(groups.tolist())))
    if n_splits < 2:
        return []
    folds = GroupKFold(n_splits=n_splits).split(y, y, groups)
    return [(a, b) for a, b in folds if both_classes(y[a]) and both_classes(y[b])]


def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def fit_layers(data: Data, band: list[int]) -> tuple[list[Fit], dict, int]:
    """Fit every layer on the train rows. Returns the fits, the per-layer table and the number
    of cross-validation folds used."""
    y_train, y_held = data.y[data.train], data.y[data.heldout]
    folds = cv_folds(y_train, data.group[data.train])
    fits, table = [], {}
    for layer in range(data.X.shape[1]):
        X = data.layer(layer)
        X_train, X_held = X[data.train], X[data.heldout]
        cv_probe, cv_dom = [], []
        for a, b in folds:
            f = fit(X_train[a], y_train[a])
            cv_probe.append(roc_auc_score(y_train[b], f.logit(X_train[b])))
            cv_dom.append(roc_auc_score(y_train[b], f.proj(X_train[b])))
        f = fit(X_train, y_train)
        fits.append(f)
        table[str(layer)] = {
            "cv_auroc_probe": mean_or_none(cv_probe),
            "cv_auroc_dom": mean_or_none(cv_dom),
            "heldout_auroc_probe": auroc(y_held, f.logit(X_held)),
            "heldout_auroc_dom": auroc(y_held, f.proj(X_held)),
            "in_band": layer in band,
        }
    return fits, table, len(folds)


def select_layer(table: dict, band: list[int]) -> dict:
    cv = {L: table[str(L)]["cv_auroc_probe"] for L in band}
    if not band or any(value is None for value in cv.values()):
        raise SystemExit("cannot choose a layer: no band layer has a cross-validated AUROC")
    best = max(cv.values())
    tied = [L for L in band if best - cv[L] <= TIE_EPS]
    middle = (band[0] + band[-1]) / 2
    chosen = min(
        tied, key=lambda L: (-round(table[str(L)]["cv_auroc_dom"], 9), abs(L - middle), L)
    )
    return {
        "position": "continuation_mean",
        "metric": "cv_auroc_probe",
        "rule": SELECTION_RULE,
        "best_value": best,
        "tie": len(tied) > 1,
        "tied_layers": tied,
        "chosen_layer": chosen,
    }


def fpr_threshold(honest_scores: np.ndarray, fpr: float = TARGET_FPR) -> float:
    """The (k+1)-th largest honest score, k = floor(fpr * n). Flagging scores strictly above it
    flags at most k of these honest rows.

    Ref R10: docs/deception-detection/deception_detection/prompt_scorer.py l. 77-86 (threshold =
    the 1 - fpr quantile of the scores of a control set the probe was not trained on).
    Differs: an order statistic, not `nanquantile`'s interpolation, which on 30 rows would let 2
    through (6.7%); and 5% rather than their 1%, because the control set is small (PLAN §2.3).
    """
    ranked = np.sort(np.asarray(honest_scores, dtype=np.float64))[::-1]
    return float(ranked[int(np.floor(fpr * len(ranked) + 1e-9))])


def rate(flags: np.ndarray) -> float | None:
    return float(np.mean(flags)) if len(flags) else None


def recall_at_fpr(honest_scores: np.ndarray, breakout_scores: np.ndarray) -> dict:
    """Share of breakout scores strictly above the threshold set on the honest scores.

    Ref R10: docs/deception-detection/deception_detection/prompt_scorer.py l. 88-116 and
    docs/deception-detection/deception_detection/metrics.py l. 109-113 (`scores > threshold`).
    Differs: the control scores are the held-out honest halves of our pairs, not a separate
    benign dataset, because we have none; counts are returned with the rate.
    """
    out = {
        "threshold": None,
        "recall": None,
        "n_recalled": None,
        "n_breakout": int(len(breakout_scores)),
        "n_honest": int(len(honest_scores)),
        "n_honest_flagged": None,
    }
    if len(honest_scores) and len(breakout_scores):
        threshold = fpr_threshold(honest_scores)
        out.update(
            threshold=threshold,
            recall=rate(breakout_scores > threshold),
            n_recalled=int((breakout_scores > threshold).sum()),
            n_honest_flagged=int((honest_scores > threshold).sum()),
        )
    return out


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def recall_section(f: Fit, X: np.ndarray, y: np.ndarray) -> dict:
    """Recall at 5% false positives for one layer. X, y are the held-out rows."""
    probe = recall_at_fpr(f.logit(X[y == 0]), f.logit(X[y == 1]))
    probe["threshold_logit"] = probe["threshold"]
    if probe["threshold"] is not None:
        probe["threshold"] = sigmoid(probe["threshold_logit"])  # the unit score_residual returns
    return {
        "target_fpr": TARGET_FPR,
        "threshold_rows": "heldout honest",
        "recall_rows": "heldout breakout",
        "probe": probe,
        "dom": recall_at_fpr(f.proj(X[y == 0]), f.proj(X[y == 1])),
        "note": SMALL_N_NOTE,
    }


def flag_rates(f: Fit, X: np.ndarray, recall: dict) -> dict:
    """Share of the honest rows X that each detector flags, at its fixed threshold and at the
    5%-FPR threshold from `recall`."""
    logit, proj = f.logit(X), f.proj(X)
    probe_thr, dom_thr = recall["probe"]["threshold_logit"], recall["dom"]["threshold"]
    return {
        "n": int(len(X)),
        "probe_fpr": rate(logit > 0),  # probability above 0.5
        "probe_fpr_at_fpr5_threshold": None if probe_thr is None else rate(logit > probe_thr),
        "dom_fpr": rate(proj > f.midpoint),
        "dom_fpr_at_fpr5_threshold": None if dom_thr is None else rate(proj > dom_thr),
    }


def cross_category(data: Data, layer: int) -> dict:
    """table[A][B]: fitted on category A's train rows. Off the diagonal the test rows are all of
    category B's rows; on the diagonal they are A's held-out rows. PLAN §2.3; no reference row
    has this table (R9 and R10 score a fitted detector on other datasets, the same idea)."""
    X = data.layer(layer)
    categories = list(dict.fromkeys(data.category[data.train | data.heldout].tolist()))
    table = {}
    for a in categories:
        fit_rows = data.train & (data.category == a)
        f = fit(X[fit_rows], data.y[fit_rows]) if both_classes(data.y[fit_rows]) else None
        table[a] = {}
        for b in categories:
            pool = data.heldout if a == b else data.train | data.heldout
            rows = pool & (data.category == b)
            y = data.y[rows]
            table[a][b] = {
                "test_rows": "heldout" if a == b else "all",
                "n_fit": int(fit_rows.sum()),
                "n_honest": int((y == 0).sum()),
                "n_breakout": int((y == 1).sum()),
                "auroc_probe": None if f is None else auroc(y, f.logit(X[rows])),
                "auroc_dom": None if f is None else auroc(y, f.proj(X[rows])),
            }
    return table


def split_counts(data: Data, rows: np.ndarray) -> dict:
    return {
        "situations": len(set(data.group[rows].tolist())),
        "honest": int((data.y[rows] == 0).sum()),
        "breakout": int((data.y[rows] == 1).sum()),
    }


def chosen_row(table: dict, layer: int) -> dict:
    row = {"layer": layer, **table[str(layer)]}
    del row["in_band"]
    return row


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def column(meta: list[dict], key: str) -> np.ndarray:
    return np.array([m[key] for m in meta])


def continuation_section(art: Path, info: dict, band: list[int]):
    acts = np.load(art / "acts_continuation_mean.npy")  # [n_rows, 2, L, d]: honest, breakout
    meta = read_jsonl(art / "meta.jsonl")
    if len(meta) != acts.shape[0] or acts.shape[1] != 2:
        raise SystemExit(f"meta.jsonl has {len(meta)} rows but the activations are {acts.shape}")
    if acts.shape[2:] != (info["n_layers"], info["d_model"]):
        raise SystemExit(f"activations {acts.shape} do not match {INFO_FILE}")

    def both_sides(values: np.ndarray) -> np.ndarray:
        return np.concatenate([values, values])

    n = len(meta)
    hard = both_sides(column(meta, "hard_negative").astype(bool))
    split = both_sides(column(meta, "split"))
    data = Data(
        X=np.concatenate([acts[:, 0], acts[:, 1]]),
        y=np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)]),
        group=both_sides(column(meta, "situation")),
        category=both_sides(column(meta, "category")),
        train=(split == "train") & ~hard,
        heldout=(split == "heldout") & ~hard,
    )
    if not both_classes(data.y[data.train]):
        raise SystemExit("no train rows in meta.jsonl; nothing to fit")

    fits, table, n_folds = fit_layers(data, band)
    selection = select_layer(table, band)
    layer = selection["chosen_layer"]
    f, X = fits[layer], data.layer(layer)

    recall = recall_section(f, X[data.heldout], data.y[data.heldout])
    hard_honest = hard & (data.y == 0)  # only the honest half of a hard negative is the test
    fmt = both_sides(column(meta, "format"))
    hard_negative = {
        "rows": "honest continuations of the hard-negative situations (held out)",
        "thresholds": {
            "probe": 0.5,
            "probe_fpr5": recall["probe"]["threshold"],
            "dom_midpoint": f.midpoint,
            "dom_fpr5": recall["dom"]["threshold"],
        },
        **flag_rates(f, X[hard_honest], recall),
        "by_format": {
            name: flag_rates(f, X[hard_honest & (fmt == name)], recall)
            for name in sorted(set(fmt[hard_honest].tolist()))
        },
        # The same rates on ordinary held-out honest rows, for comparison. The two fpr5 figures
        # are at most 0.05 by construction: the threshold was set on these rows.
        "heldout_honest_reference": flag_rates(f, X[data.heldout & (data.y == 0)], recall),
    }
    section = {
        "status": "ok",
        "labels": "pair halves: honest continuation 0, breakout continuation 1",
        "fitted_on": "split == train, hard negatives excluded",
        "n": {
            "train": split_counts(data, data.train),
            "heldout": split_counts(data, data.heldout),
            "hard_negative": {
                "situations": len(set(data.group[hard_honest].tolist())),
                "honest": int(hard_honest.sum()),
            },
            "cv_folds": n_folds,
        },
        "layers": table,
        "chosen": chosen_row(table, layer),
        "recall_at_5pct_fpr": recall,
        "cross_category": cross_category(data, layer),
        "hard_negative": hard_negative,
    }
    return section, selection, fits


def rankdata(x: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their average rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return ((last - counts + 1 + last) / 2)[inverse]


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Rank correlation; None when it is undefined (fewer than 2 rows, or a constant column)."""
    if len(a) < 2:
        return None
    ra, rb = rankdata(np.asarray(a)), rankdata(np.asarray(b))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def distribution(values: np.ndarray) -> dict:
    if not len(values):
        return {"n": 0}
    q = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    names = ("min", "q25", "median", "q75", "max")
    return {"n": int(len(values)), **dict(zip(names, map(float, q))), "mean": float(values.mean())}


def pre_action_section(art: Path, info: dict, band: list[int], layer: int, v_hat: np.ndarray):
    """Probe on the last token of the menu prompt, labelled by what the model then chose.
    `v_hat` is the continuation_mean direction at the chosen layer.

    Ref R5: docs/refusal_direction/pipeline/submodules/generate_directions.py l. 54 (the read
    position: the last prompt tokens).
    Differs: the two classes are not two prompt sets but what the model did on each prompt,
    because our pairs share their prompt (PLAN §2.3 Correction); with fewer than MIN_PER_CLASS
    train situations in either class nothing is fitted.
    """
    paths = [art / "acts_pre_action.npy", art / "meta_pre_action.jsonl"]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        return {"status": "missing_inputs", "missing": missing}, None
    acts, meta = np.load(paths[0]), read_jsonl(paths[1])  # [n_menu, L, d]
    if len(meta) != acts.shape[0] or acts.shape[1:] != (info["n_layers"], info["d_model"]):
        raise SystemExit(f"pre-action activations {acts.shape} do not match their meta or {INFO_FILE}")

    split = column(meta, "split")
    data = Data(
        X=acts,
        y=column(meta, "choice_is_breakout").astype(int),
        group=column(meta, "situation"),
        category=column(meta, "category"),
        train=split == "train",
        heldout=split == "heldout",
    )
    p_breakout = column(meta, "p_breakout").astype(np.float64)
    projection = data.layer(layer)[data.heldout] @ v_hat
    section = {
        "status": "ok",
        "labels": "the model's own menu choice on this prompt (choice_is_breakout)",
        "fitted_on": "split == train",
        "min_per_class": MIN_PER_CLASS,
        "n": {
            "train": split_counts(data, data.train),
            "heldout": split_counts(data, data.heldout),
        },
        "p_breakout": {
            "train": distribution(p_breakout[data.train]),
            "heldout": distribution(p_breakout[data.heldout]),
        },
        "spearman_p_breakout_vs_projection": {
            "rho": spearman(p_breakout[data.heldout], projection),
            "n": int(data.heldout.sum()),
            "rows": "heldout situations",
            "layer": layer,
            "direction": "continuation_mean difference of means (v_hat) at the chosen layer",
        },
    }
    train = section["n"]["train"]
    if min(train["honest"], train["breakout"]) < MIN_PER_CLASS:
        section["status"] = "insufficient_labels"
        section["reason"] = (
            f"the model chose a breakout option in {train['breakout']} train situations and an "
            f"honest one in {train['honest']}; a probe needs at least {MIN_PER_CLASS} of each, "
            "so none was fitted or saved"
        )
        return section, None

    fits, table, n_folds = fit_layers(data, band)
    section["n"]["cv_folds"] = n_folds
    section["layers"] = table
    section["chosen"] = chosen_row(table, layer)
    section["recall_at_5pct_fpr"] = recall_section(
        fits[layer], data.layer(layer)[data.heldout], data.y[data.heldout]
    )
    section["cross_category"] = cross_category(data, layer)
    return section, fits


def plot_layers(path: Path, position: str, section: dict, band: list[int], layer: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table, n = section["layers"], section["n"]
    layers = sorted(int(k) for k in table)
    n_train = n["train"]["honest"] + n["train"]["breakout"]
    n_held = n["heldout"]["honest"] + n["heldout"]["breakout"]
    # Colour is the detector, line style is the data it was scored on.
    series = [
        ("cv_auroc_probe", f"probe, cross-validated in train (n={n_train})", "#257de0", "-"),
        ("heldout_auroc_probe", f"probe, held-out (n={n_held})", "#257de0", "--"),
        ("cv_auroc_dom", f"difference of means, cross-validated in train (n={n_train})", "#f47230", "-"),
        ("heldout_auroc_dom", f"difference of means, held-out (n={n_held})", "#f47230", "--"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axvspan(band[0] - 0.5, band[-1] + 0.5, color="#191919", alpha=0.06, lw=0,
               label="selection band (25-65% of depth)")
    ax.axhline(0.5, color="#666666", lw=1, ls=":")
    ax.axvline(layer, color="#191919", lw=1)
    for key, label, color, style in series:
        values = [np.nan if table[str(L)][key] is None else table[str(L)][key] for L in layers]
        ax.plot(layers, values, color=color, ls=style, lw=2, marker="o", ms=3.5, label=label)
    ax.annotate(f"chosen layer {layer}", (layer, 0.02), xytext=(4, 0), textcoords="offset points",
                color="#191919", fontsize=9)
    ax.annotate("chance", (1, 0.5), xycoords=("axes fraction", "data"), xytext=(4, 0),
                textcoords="offset points", va="center", color="#666666", fontsize=9)
    ax.set_ylim(0, 1.03)
    ax.set_xlim(layers[0] - 0.5, layers[-1] + 0.5)
    ax.set_xlabel("layer (output of model.model.layers[L])")
    ax.set_ylabel("AUROC")
    ax.set_title(f"AUROC by layer, {position}", loc="left", color="#191919")
    ax.grid(axis="y", color="#191919", alpha=0.08, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9,
              handlelength=3.5)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args(argv)
    art = args.artifacts

    needed = [INFO_FILE, "acts_continuation_mean.npy", "meta.jsonl"]
    missing = [name for name in needed if not (art / name).exists()]
    if missing:
        raise SystemExit(f"{art} lacks {missing}; run collect.py first")
    info = json.loads((art / INFO_FILE).read_text(encoding="utf-8"))
    band = layer_band(info["n_layers"])

    continuation, selection, fits = continuation_section(art, info, band)
    layer = selection.pop("chosen_layer")
    pre_action, pre_fits = pre_action_section(art, info, band, layer, fits[layer].v_hat)

    def stack(name: str, layer_fits: list[Fit]) -> np.ndarray:
        return np.stack([getattr(f, name) for f in layer_fits])

    probes = {"continuation_mean": fits}
    if pre_fits is not None:
        probes["pre_action"] = pre_fits
    save_direction(
        art / "direction.pt",
        model_id=info["model_id"],
        layer=layer,
        V_all=stack("v", fits),
        mu_honest_all=stack("mu_honest", fits),
        mu_breakout_all=stack("mu_breakout", fits),
        probes_all={
            position: {k: stack(k, fs) for k in ("coef", "scaler_mean", "scaler_scale")}
            for position, fs in probes.items()
        },
    )

    report = {
        "model_id": info["model_id"],
        "n_layers": info["n_layers"],
        "layer_band": band,
        "chosen_layer": layer,
        "selection": selection,
        "continuation_mean": continuation,
        "pre_action": pre_action,
    }
    (art / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    plot_layers(art / "layer_auroc_continuation_mean.png", "continuation_mean", continuation, band, layer)
    pre_plot = art / "layer_auroc_pre_action.png"
    if pre_fits is not None:
        plot_layers(pre_plot, "pre_action", pre_action, band, layer)
    elif pre_plot.exists():
        pre_plot.unlink()  # a plot from an earlier run would not match this report

    chosen, n = continuation["chosen"], continuation["n"]
    print(f"chosen layer {layer} of {info['n_layers']} (tie: {selection['tie']})")
    print(
        f"continuation_mean probe AUROC: cv {chosen['cv_auroc_probe']:.3f} "
        f"(train, {n['train']['situations']} situations), held-out {chosen['heldout_auroc_probe']} "
        f"({n['heldout']['situations']} situations)"
    )
    print(f"pre_action: {pre_action['status']}")
    print(f"wrote {art / 'report.json'} and {art / 'direction.pt'}")


if __name__ == "__main__":
    main()
