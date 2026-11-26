"""
Task 2 — control baselines: GC content and a linear k-mer model.

GC fraction of a window is a crude proxy for coding/gene context. If a logistic
regression on GC ALONE reaches respectable AUROC under the naive split, part of the
reported performance is gene-context detection rather than variant-effect detection.

- GC-only LR: single feature (GC fraction), full training split, both protocols.
- k-mer LR: the same k-mer features as the RF (k=3-5, capped 30k/class train) with a
  logistic-regression head, to separate "weak model" from "weak features".

Writes:
    results/preds/gc_lr_{chr,random}.csv      (y_true,y_prob,chrom,pos,ref,alt,gene,gc_content)
    results/preds/kmer_lr_{chr,random}.csv
    results/baselines_metrics.json
    rows appended to results/comparison_table.csv

Usage:
    python src/baselines.py [--max-per-class 30000]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from common import (RESULTS, SEED, classification_metrics, load_splits,
                    seed_everything, upsert_table_rows)

PROTOCOL_LABEL = {"chr": "chromosome-held-out", "random": "random (naive)"}


def gc_fraction(seq: pd.Series) -> pd.Series:
    return (seq.str.count("[GC]") / seq.str.len()).round(4)


def capped_balanced(train: pd.DataFrame, max_per_class: int,
                    rng: np.random.Generator) -> pd.DataFrame:
    if max_per_class and len(train) > 2 * max_per_class:
        return pd.concat([
            g.sample(n=max_per_class, random_state=int(rng.integers(1 << 31)))
            for _, g in train.groupby("label")
        ])
    return train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=30000)
    args = ap.parse_args()

    seed_everything()
    df = load_splits()
    preds_dir = RESULTS / "preds"
    preds_dir.mkdir(exist_ok=True)
    summary: dict[str, dict] = {}
    rows: list[dict] = []

    for protocol in ("chr", "random"):
        train = df[df[f"split_{protocol}"] == "train"]
        test = df[df[f"split_{protocol}"] == "test"]
        y = test["label"].to_numpy()
        meta = pd.DataFrame({
            "y_true": y, "chrom": test["chrom"], "pos": test["pos"],
            "ref": test["ref"], "alt": test["alt"], "gene": test["gene"],
            "gc_content": gc_fraction(test["sequence"]).to_numpy(),
        })

        # ---- GC-only LR (single feature; full training split, no capping)
        lr = LogisticRegression(max_iter=5000, random_state=SEED)
        lr.fit(gc_fraction(train["sequence"]).to_numpy().reshape(-1, 1),
               train["label"].to_numpy())
        prob = lr.predict_proba(meta["gc_content"].to_numpy().reshape(-1, 1))[:, 1]
        m = classification_metrics(y, prob)
        summary[f"gc_lr_{protocol}"] = m
        rows.append({"model": "GC-only LR", "protocol": PROTOCOL_LABEL[protocol],
                     **{k: round(v, 4) for k, v in m.items()}, "n_test": len(y)})
        out = meta.copy()
        out.insert(1, "y_prob", prob.round(6))
        out.to_csv(preds_dir / f"gc_lr_{protocol}.csv", index=False)
        print(f"[gc_lr/{protocol}] AUROC={m['auroc']:.4f} (prevalence {y.mean():.4f})")

        # ---- k-mer LR (same features as the RF, capped 30k/class train)
        rng = np.random.default_rng(SEED)
        tr = capped_balanced(train, args.max_per_class, rng)
        vec = CountVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True,
                              dtype=np.float32)
        x_tr = vec.fit_transform(tr["sequence"].tolist()).toarray()
        x_te = vec.transform(test["sequence"].tolist()).toarray()
        lr = LogisticRegression(max_iter=5000, random_state=SEED)
        lr.fit(x_tr, tr["label"].to_numpy())
        prob = lr.predict_proba(x_te)[:, 1]
        m = classification_metrics(y, prob)
        summary[f"kmer_lr_{protocol}"] = m
        rows.append({"model": "k-mer LR", "protocol": PROTOCOL_LABEL[protocol],
                     **{k: round(v, 4) for k, v in m.items()}, "n_test": len(y)})
        out = meta.copy()
        out.insert(1, "y_prob", prob.round(6))
        out.to_csv(preds_dir / f"kmer_lr_{protocol}.csv", index=False)
        print(f"[kmer_lr/{protocol}] AUROC={m['auroc']:.4f}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baselines_metrics.json").write_text(json.dumps(summary, indent=2))
    upsert_table_rows(rows)
    print("saved -> results/baselines_metrics.json, preds/, comparison_table.csv updated")


if __name__ == "__main__":
    main()
