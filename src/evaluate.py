"""
Phase 4 — Evaluation, comparison table, plots, bootstrap CIs.

Reads test predictions written by Phase 3:
    results/preds/{rf,cnn,transformer}_{chr,random}.csv   (y_true,y_prob)

Writes:
    results/final_metrics.json        metrics + 95% bootstrap CIs
    results/comparison_table.csv      model x protocol summary
    results/figures/roc_curves.png
    results/figures/pr_curves.png
    results/figures/leakage_gap.png

Usage:
    python src/evaluate.py [--n-boot 1000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, matthews_corrcoef, precision_recall_curve, roc_auc_score,
    roc_curve,
)

from common import RESULTS, SEED, classification_metrics

MODELS = ["rf", "cnn", "transformer"]
PROTOCOLS = ["chr", "random"]
PRETTY = {"rf": "Random Forest", "cnn": "1D CNN", "transformer": "Transformer"}


def bootstrap_ci(y_true, y_prob, n_boot: int, rng: np.random.Generator) -> dict:
    """95% CIs for AUROC / AUPRC / MCC via bootstrap resampling of the test set."""
    n = len(y_true)
    aucs, aps, mccs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if yt.min() == yt.max():
            continue
        aucs.append(roc_auc_score(yt, yp))
        aps.append(average_precision_score(yt, yp))
        mccs.append(matthews_corrcoef(yt, yp >= 0.5))
    ci = {}
    for name, vals in [("auroc", aucs), ("auprc", aps), ("mcc", mccs)]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        ci[name] = [float(lo), float(hi)]
    return ci


def load_preds(model: str, protocol: str):
    path = RESULTS / "preds" / f"{model}_{protocol}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df["y_true"].to_numpy(), df["y_prob"].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    data, final = {}, {}
    for model in MODELS:
        for protocol in PROTOCOLS:
            loaded = load_preds(model, protocol)
            if loaded is None:
                continue
            y_true, y_prob = loaded
            m = classification_metrics(y_true, y_prob)
            m["ci95"] = bootstrap_ci(y_true, y_prob, args.n_boot, rng)
            final[f"{model}_{protocol}"] = m
            data[(model, protocol)] = (y_true, y_prob)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "final_metrics.json").write_text(json.dumps(final, indent=2))

    # ---- comparison table -------------------------------------------------
    rows = []
    for model in MODELS:
        for protocol in PROTOCOLS:
            m = final.get(f"{model}_{protocol}")
            if not m:
                continue
            rows.append({
                "model": PRETTY[model], "protocol": "chromosome-held-out" if protocol == "chr" else "random (naive)",
                "AUROC": round(m["auroc"], 4), "AUROC 95% CI": f"[{m['ci95']['auroc'][0]:.3f}, {m['ci95']['auroc'][1]:.3f}]",
                "AUPRC": round(m["auprc"], 4), "MCC": round(m["mcc"], 4), "F1": round(m["f1"], 4),
                "n_test": len(data[(model, protocol)][0]),
            })
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "comparison_table.csv", index=False)
    print(table.to_string(index=False))

    # ---- leakage gap -------------------------------------------------------
    figdir = RESULTS / "figures"
    figdir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.35
    xs = np.arange(len(MODELS))
    for i, protocol in enumerate(PROTOCOLS):
        vals = [final.get(f"{m}_{protocol}", {}).get("auroc", np.nan) for m in MODELS]
        ax.bar(xs + (i - 0.5) * width, vals, width,
               label="chromosome-held-out (honest)" if protocol == "chr" else "random split (naive)")
    ax.set_xticks(xs, [PRETTY[m] for m in MODELS])
    ax.set_ylabel("Test AUROC")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Leakage inflation: same models, two split protocols")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "leakage_gap.png", dpi=150)

    # ---- ROC & PR curves (honest protocol) ----------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for model in MODELS:
        if (model, "chr") not in data:
            continue
        y_true, y_prob = data[(model, "chr")]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{PRETTY[model]} (AUC {roc_auc_score(y_true, y_prob):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC — chromosome-held-out test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "roc_curves.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for model in MODELS:
        if (model, "chr") not in data:
            continue
        y_true, y_prob = data[(model, "chr")]
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ax.plot(rec, prec, label=f"{PRETTY[model]} (AUPRC {average_precision_score(y_true, y_prob):.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall — chromosome-held-out test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "pr_curves.png", dpi=150)

    print(f"\nsaved -> results/final_metrics.json, comparison_table.csv, figures/")


if __name__ == "__main__":
    main()
