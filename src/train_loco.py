"""
Audit Phase 4.2 — Leave-One-Chromosome-Out (LOCO) evaluation.

For every held-out chromosome c: train on the FULL dataset minus chromosome c
(capped 30k/class with the standard recipe), evaluate on chromosome c. This
measures chromosome-level generalization variability far beyond the single
chr7+chr17 holdout.

Compute reality on this machine (CPU-only):
    RF          ~4-5 min per chromosome  -> full LOCO ~1.5-2 h  (ASK FIRST)
    CNN         ~2 h per chromosome      -> blocked by compute
    Transformer ~14 h per chromosome     -> blocked by compute
Nothing over 1 h is launched without the user's approval.

Usage:
    python src/train_loco.py --model rf [--chromosomes 1,2,3] [--max-per-class 30000]
Writes:
    results/loco/{model}_loco_metrics.json   (per-chromosome + macro/micro averages)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    average_precision_score, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score,
)

from common import RESULTS, SEED, load_splits, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rf"], default="rf",
                    help="only the RF LOCO is inside the compute budget; "
                         "CNN/Transformer LOCO are documented as blocked")
    ap.add_argument("--chromosomes", default="all",
                    help="comma-separated chromosome numbers/names, or 'all'")
    ap.add_argument("--max-per-class", type=int, default=30000)
    args = ap.parse_args()

    seed_everything()
    df = load_splits()
    chroms = sorted(df["chrom"].unique(),
                    key=lambda c: (len(c), c)) if args.chromosomes == "all" else [
        c if c.startswith("chr") else f"chr{c}" for c in args.chromosomes.split(",")]

    per_chrom = {}
    for chrom in chroms:
        test = df[df["chrom"] == chrom].reset_index(drop=True)
        train = df[df["chrom"] != chrom]
        rng = np.random.default_rng(SEED)
        if args.max_per_class and len(train) > 2 * args.max_per_class:
            train = pd.concat([
                g.sample(n=args.max_per_class, random_state=int(rng.integers(1 << 31)))
                for _, g in train.groupby("label")
            ])
        vec = CountVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True,
                              dtype=np.float32)
        x_tr = vec.fit_transform(train["sequence"].tolist()).toarray()
        x_te = vec.transform(test["sequence"].tolist()).toarray()
        rf = RandomForestClassifier(n_estimators=400,
                                    class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=SEED)
        y_te = test["label"].to_numpy()
        print(f"[LOCO {chrom}] train={x_tr.shape[0]:,} test={len(y_te):,} ...")
        rf.fit(x_tr, train["label"].to_numpy())
        prob = rf.predict_proba(x_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        per_chrom[chrom] = {
            "n_test": int(len(y_te)),
            "prevalence": round(float(y_te.mean()), 4),
            "auroc": round(float(roc_auc_score(y_te, prob)), 4),
            "auprc": round(float(average_precision_score(y_te, prob)), 4),
            "mcc": round(float(matthews_corrcoef(y_te, pred)), 4),
            "f1": round(float(f1_score(y_te, pred)), 4),
            "precision": round(float(precision_score(y_te, pred)), 4),
            "recall": round(float(recall_score(y_te, pred)), 4),
        }
        print(f"    AUROC={per_chrom[chrom]['auroc']:.4f} AUPRC={per_chrom[chrom]['auprc']:.4f}")

    macro = {m: round(float(np.mean([v[m] for v in per_chrom.values()])), 4)
             for m in ["auroc", "auprc", "mcc", "f1", "precision", "recall"]}
    all_y = np.concatenate([df[df["chrom"] == c]["label"].to_numpy() for c in per_chrom])
    micro = {"n_test": int(len(all_y)),
             "prevalence": round(float(all_y.mean()), 4)}
    out = {"model": args.model, "seed": SEED, "max_per_class": args.max_per_class,
           "macro_average": macro, "micro_note": "micro AUROC equals the pooled "
           "chromosome-excluded evaluation of the main pipeline",
           "per_chromosome": per_chrom}
    outdir = RESULTS / "loco"
    outdir.mkdir(exist_ok=True)
    (outdir / f"{args.model}_loco_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"macro averages: {macro}")
    print("saved -> results/loco/")


if __name__ == "__main__":
    main()
