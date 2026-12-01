"""
Audit Phase 5 — probability calibration: Platt scaling and isotonic regression.

For every (model, split-protocol) pair the calibration transform is fit on the
VALIDATION predictions only and applied to the untouched test predictions.

- Platt scaling : logistic regression on the logit of the raw scores.
- Isotonic      : non-parametric monotone mapping (sklearn IsotonicRegression).

Reported per pair and per transform: Brier score, 10-bin ECE, AUROC and AUPRC
(isotonic can change ranking slightly; Platt is strictly monotone and cannot).
Class imbalance caveat: the models are trained with a weighted loss on a balanced
subsample, so raw probabilities are over-confident by construction; a lower ECE
makes the scores better calibrated but NOT clinically validated probabilities.

Reads:
    results/preds/*_{chr,random}.csv          (test predictions)
    results/preds/*_{chr,random}_val.csv      (validation predictions, from
                                               threshold_calibration.py; computed
                                               by inference only if absent)
    results/weights/*                          (only when val preds are missing)

Writes:
    results/calibration/calibration_metrics.json
    results/figures/calibration_comparison.png

Usage:
    python src/calibrate_probs.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from common import RESULTS, load_splits, seed_everything
from threshold_calibration import expected_calibration_error, load_rf, load_torch
from train_torch import one_hot, predict

PAIRS = [("rf", "chr"), ("rf", "random"), ("cnn", "chr"), ("cnn", "random"),
         ("transformer", "chr"), ("transformer", "random")]

PROB_EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, PROB_EPS, 1.0 - PROB_EPS)
    return np.log(p / (1.0 - p))


def ece_10bin(y: np.ndarray, p: np.ndarray) -> float:
    return expected_calibration_error(y, p, n_bins=10)


def main() -> None:
    seed_everything()
    df = load_splits()
    preds_dir = RESULTS / "preds"
    out_rows: list[dict] = []

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8), dpi=150)
    axes = axes.ravel()

    for i, (model_name, split_tag) in enumerate(PAIRS):
        test = pd.read_csv(preds_dir / f"{model_name}_{split_tag}.csv")
        y_te, p_te = test["y_true"].to_numpy(), test["y_prob"].to_numpy()

        val_file = preds_dir / f"{model_name}_{split_tag}_val.csv"
        if val_file.exists():
            val = pd.read_csv(val_file)
            y_va, p_va = val["y_true"].to_numpy(), val["y_prob"].to_numpy()
        else:  # fall back to inference (kept for pipeline independence)
            val = df[df[f"split_{split_tag}"] == "val"].reset_index(drop=True)
            y_va = val["label"].to_numpy()
            if model_name == "rf":
                rf, vec = load_rf(split_tag, df, 30000)
                p_va = rf.predict_proba(
                    vec.transform(val["sequence"].tolist()).toarray())[:, 1]
            else:
                model = load_torch(model_name, split_tag)
                p_va = predict(model, one_hot(val["sequence"].tolist()), y_va)
            np.savetxt(val_file, np.column_stack([y_va, p_va]), delimiter=",",
                       header="y_true,y_prob", comments="", fmt="%.6f")

        # calibration transforms, fit on VALIDATION only
        platt = LogisticRegression(max_iter=1000, random_state=42)
        platt.fit(logit(p_va).reshape(-1, 1), y_va)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_va, y_va)

        variants = {
            "raw": p_te,
            "platt": platt.predict_proba(logit(p_te).reshape(-1, 1))[:, 1],
            "isotonic": np.clip(iso.predict(p_te), 0.0, 1.0),
        }
        for name, p in variants.items():
            out_rows.append({
                "model": model_name, "protocol": split_tag, "transform": name,
                "brier": round(float(brier_score_loss(y_te, p)), 4),
                "ece_10bin": round(ece_10bin(y_te, p), 4),
                "auroc": round(float(roc_auc_score(y_te, p)), 4),
                "auprc": round(float(average_precision_score(y_te, p)), 4),
            })

        # reliability plot (one panel per pair)
        for name, color, marker in [("raw", "#9e9e9e", "o"), ("platt", "#1f6feb", "s"),
                                    ("isotonic", "#2ca02c", "^")]:
            pt, pp = calibration_curve(y_te, variants[name], n_bins=10,
                                       strategy="uniform")
            axes[i].plot(pp, pt, marker=marker, ms=3, lw=1, color=color, label=name)
        axes[i].plot([0, 1], [0, 1], "k--", lw=0.8)
        raw_brier = next(r["brier"] for r in out_rows
                         if r["model"] == model_name and r["protocol"] == split_tag
                         and r["transform"] == "raw")
        axes[i].set_title(f"{model_name}/{split_tag}\nBrier raw={raw_brier:.3f}",
                          fontsize=9)
        axes[i].set_xlabel("mean predicted", fontsize=8)
        axes[i].set_ylabel("observed pathogenic fraction", fontsize=8)

    fig.suptitle("Calibration before/after Platt and isotonic (fit on validation only)")
    fig.tight_layout()
    figdir = RESULTS / "figures"
    figdir.mkdir(exist_ok=True)
    fig.savefig(figdir / "calibration_comparison.png", dpi=150)

    outdir = RESULTS / "calibration"
    outdir.mkdir(exist_ok=True)
    (outdir / "calibration_metrics.json").write_text(json.dumps(out_rows, indent=2))

    table = pd.DataFrame(out_rows)
    print(table.to_string(index=False))
    print("saved -> results/calibration/calibration_metrics.json + "
          "figures/calibration_comparison.png")


if __name__ == "__main__":
    main()
