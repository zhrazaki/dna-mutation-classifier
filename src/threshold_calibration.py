"""
Task 4 — validation-tuned thresholds, calibration, and ranking metrics.

For each of the six original (model, split-protocol) pairs:
  - the decision threshold is selected on the VALIDATION set (max MCC over a
    99-point quantile grid) instead of the fixed 0.5;
  - test MCC / F1 are reported at that threshold alongside the 0.5 numbers;
  - precision@top-1% (fraction of true pathogenic among the highest-scored 1% of
    test rows) and recall at precision >= 0.5 are added for every table row;
  - each test set's pathogenicity prevalence is attached (needed to read AUPRC).

For transformer_chr a 10-bin calibration curve + ECE is produced.

Reads: results/preds/*_{chr,random}.csv, torch weights, rf joblib weights
       (rf_chr is retrained here if its joblib is missing — same recipe/seed).
Writes: results/threshold_metrics.json
        results/figures/calibration_transformer.png
        results/comparison_table.csv (merged metric columns)

Usage:
    python src/threshold_calibration.py [--n-grid 99]
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score, matthews_corrcoef, precision_recall_curve

from common import RESULTS, SEED, load_splits, seed_everything
from train_rf import load_rf_artifact, save_rf_artifact
from train_torch import CNN1D, TinyTransformer, one_hot, predict

PAIRS = [("rf", "chr"), ("rf", "random"), ("cnn", "chr"), ("cnn", "random"),
         ("transformer", "chr"), ("transformer", "random")]


def load_rf(split_tag: str, df, max_per_class: int):
    """Load the standardized RF artifact (model + vectorizer); retrain if absent."""
    path = RESULTS / "weights" / f"rf_{split_tag}.joblib"
    if path.exists():
        blob = load_rf_artifact(path)
        return blob["rf"], blob["vectorizer"]

    train = df[df[f"split_{split_tag}"] == "train"]
    # replicate run_protocol's capping exactly: fresh rng, one draw per label group
    rng = np.random.default_rng(SEED)
    if max_per_class and len(train) > 2 * max_per_class:
        train = pd.concat([
            g.sample(n=max_per_class, random_state=int(rng.integers(1 << 31)))
            for _, g in train.groupby("label")
        ])
    vec = CountVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True,
                          dtype=np.float32)
    x_train = vec.fit_transform(train["sequence"].tolist()).toarray()
    rf = RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED)
    print(f"[rf/{split_tag}] retraining for validation predictions ...")
    rf.fit(x_train, train["label"].to_numpy())
    RESULTS.joinpath("weights").mkdir(exist_ok=True)
    save_rf_artifact(path, rf, vec, {"n_train": int(x_train.shape[0]),
                                     "retrained_by": "threshold_calibration"})
    return rf, vec


def load_torch(model_name: str, split_tag: str):
    model = CNN1D() if model_name == "cnn" else TinyTransformer()
    model.load_state_dict(torch.load(RESULTS / "weights" / f"{model_name}_{split_tag}.pt",
                                     map_location="cpu"))
    model.eval()
    return model


def precision_at_top_k(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.01) -> float:
    n = max(1, int(round(frac * len(y_true))))
    top = np.argsort(y_prob)[::-1][:n]
    return float(y_true[top].mean())


def recall_at_precision(y_true: np.ndarray, y_prob: np.ndarray, target: float = 0.5) -> float:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    mask = prec >= target
    return float(rec[mask].max()) if mask.any() else 0.0


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    binids = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = binids == b
        if not mask.any():
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=30000)
    ap.add_argument("--n-grid", type=int, default=99)
    args = ap.parse_args()

    seed_everything()
    df = load_splits()
    preds_dir = RESULTS / "preds"
    metrics: dict[str, dict] = {}

    for model_name, split_tag in PAIRS:
        test = pd.read_csv(preds_dir / f"{model_name}_{split_tag}.csv")
        y_te = test["y_true"].to_numpy()
        p_te = test["y_prob"].to_numpy()
        val = df[df[f"split_{split_tag}"] == "val"].reset_index(drop=True)
        y_va = val["label"].to_numpy()

        if model_name == "rf":
            rf, vec = load_rf(split_tag, df, args.max_per_class)
            x_va = vec.transform(val["sequence"].tolist()).toarray()
            p_va = rf.predict_proba(x_va)[:, 1]
        else:
            model = load_torch(model_name, split_tag)
            x_va = one_hot(val["sequence"].tolist())
            p_va = predict(model, x_va, y_va)

        grid = np.unique(np.quantile(p_va, np.linspace(0.01, 0.99, args.n_grid)))
        mccs = [matthews_corrcoef(y_va, p_va >= t) for t in grid]
        t_star = float(grid[int(np.argmax(mccs))])

        val_file = preds_dir / f"{model_name}_{split_tag}_val.csv"
        if not val_file.exists():  # reused by calibrate_probs.py (no re-inference)
            np.savetxt(val_file, np.column_stack([y_va, p_va]), delimiter=",",
                       header="y_true,y_prob", comments="", fmt="%.6f")

        row = {
            "threshold": round(t_star, 4),
            "MCC@t*": round(float(matthews_corrcoef(y_te, p_te >= t_star)), 4),
            "F1@t*": round(float(f1_score(y_te, p_te >= t_star)), 4),
            "precision@top1%": round(precision_at_top_k(y_te, p_te), 4),
            "recall@precision=0.5": round(recall_at_precision(y_te, p_te), 4),
            "prevalence": round(float(y_te.mean()), 4),
        }
        metrics[f"{model_name}_{split_tag}"] = row
        print(f"[{model_name}/{split_tag}] t*={t_star:.3f} "
              f"MCC@t*={row['MCC@t*']:.4f} F1@t*={row['F1@t*']:.4f} "
              f"p@1%={row['precision@top1%']:.3f} "
              f"rec@p=.5={row['recall@precision=0.5']:.3f}")

    # ---- calibration + ECE for transformer_chr ------------------------------
    test = pd.read_csv(preds_dir / "transformer_chr.csv")
    y_te, p_te = test["y_true"].to_numpy(), test["y_prob"].to_numpy()
    pt, pp = calibration_curve(y_te, p_te, n_bins=10, strategy="uniform")
    ece = expected_calibration_error(y_te, p_te, n_bins=10)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfectly calibrated")
    ax.plot(pp, pt, "o-", color="tab:blue", label="Transformer (chr test)")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed pathogenic fraction")
    ax.set_title(f"Calibration, 10 bins (ECE = {ece:.4f})")
    ax.legend()
    fig.tight_layout()
    figdir = RESULTS / "figures"
    figdir.mkdir(exist_ok=True)
    fig.savefig(figdir / "calibration_transformer.png", dpi=150)

    metrics["transformer_chr"]["ece_10bin"] = round(ece, 4)
    (RESULTS / "threshold_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"transformer_chr calibration ECE(10 bins) = {ece:.4f}")

    # ---- merge the new columns into the comparison table --------------------
    STEM = {"Random Forest": "rf", "1D CNN": "cnn", "Transformer": "transformer",
            "GC-only LR": "gc_lr", "k-mer LR": "kmer_lr"}
    SUFFIX = {"chromosome-held-out": "chr", "random (naive)": "random",
              "random-train / chr-test": "random_on_chr"}
    table_path = RESULTS / "comparison_table.csv"
    if table_path.exists():
        table = pd.read_csv(table_path)
        merged_rows = []
        for _, r in table.iterrows():
            merged = dict(r)
            stem = STEM.get(r["model"], "")
            suffix = SUFFIX.get(r["protocol"], "")
            if stem and suffix:
                pfile = preds_dir / f"{stem}_{suffix}.csv"
                if pfile.exists():
                    p = pd.read_csv(pfile)
                    y_t, pr = p["y_true"].to_numpy(), p["y_prob"].to_numpy()
                    merged["precision@top1%"] = round(precision_at_top_k(y_t, pr), 4)
                    merged["recall@precision=0.5"] = round(recall_at_precision(y_t, pr), 4)
                    merged["prevalence"] = round(float(y_t.mean()), 4)
            stem_split = f"{stem}_{next((s for s in ('chr', 'random') if SUFFIX.get(r['protocol']) == s), '')}"
            merged.update({k: v for k, v in metrics.get(stem_split, {}).items()
                           if k in ("threshold", "MCC@t*", "F1@t*")})
            merged_rows.append(merged)
        pd.DataFrame(merged_rows).to_csv(table_path, index=False)
    print("saved -> results/threshold_metrics.json, comparison_table.csv, "
          "figures/calibration_transformer.png")


if __name__ == "__main__":
    main()
