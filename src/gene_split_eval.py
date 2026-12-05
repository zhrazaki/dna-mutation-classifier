"""
Audit Phase 4.3 — gene-held-out evaluation for the BASELINE models.

The ClinVar GeneSymbol field can list several genes separated by ';'. A row is
assigned to the gene-test split if ANY of its genes belongs to the held-out top-N
most frequent symbols — the row's other genes leave train too, so no held-out gene
ever straddles the split (asserted below). Gene-disjoint does NOT imply genomic
independence — intergenic/nearby regions and segmental duplications still correlate.

Scope: Random Forest and k-mer LR only. The neural models are NOT retrained on
this split (CPU budget; documented as incomplete in the reports).

Writes:
    results/gene_split/rf_gene_metrics.json        (includes k-mer LR metrics)
    results/gene_split/rf_gene_preds.csv
    results/gene_split/split_stats.json

Usage:
    python src/gene_split_eval.py [--max-per-class 30000] [--top-n 20]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from common import (RESULTS, SEED, classification_metrics, load_splits,
                    seed_everything)


def gene_lists(df: pd.DataFrame) -> pd.Series:
    return df["gene"].fillna("").str.split(";")


def top_genes(df: pd.DataFrame, top_n: int) -> set:
    # exclude the empty string so gene-less rows cannot enter the held-out set
    symbols = [g for lst in gene_lists(df) for g in lst if g]
    freq = pd.Series(symbols).value_counts()
    return set(freq.index[:top_n])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=30000)
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    seed_everything()
    df = load_splits()
    top = top_genes(df, args.top_n)
    # Policy: any row touching a held-out gene goes to TEST (the row's other genes
    # leave train too), so no held-out gene symbol can appear in both splits.
    any_in = gene_lists(df).map(lambda lst: any(g in top for g in lst))

    test = df[any_in].reset_index(drop=True)
    train = df[~any_in].reset_index(drop=True)

    # --- hygiene: no held-out gene may appear in train ----------------------
    train_genes = {g for lst in gene_lists(train) for g in lst}
    straddling = top & train_genes
    assert not straddling, f"{len(straddling)} held-out genes leak into train"

    rng = np.random.default_rng(SEED)
    if args.max_per_class and len(train) > 2 * args.max_per_class:
        train = pd.concat([
            g.sample(n=args.max_per_class, random_state=int(rng.integers(1 << 31)))
            for _, g in train.groupby("label")
        ])
    y_te = test["label"].to_numpy()

    vec = CountVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True,
                          dtype=np.float32)
    x_tr = vec.fit_transform(train["sequence"].tolist()).toarray()
    x_te = vec.transform(test["sequence"].tolist()).toarray()

    results: dict[str, dict] = {"policy": {
        "top_n": args.top_n,
        "multi_gene_rule": "row goes to test if ANY of its genes is held out",
        "n_test_rows": int(len(test)), "n_train_rows": int(len(train)),
        "held_out_genes": sorted(top)[:args.top_n],
    }}

    rf = RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED)
    print(f"[rf/gene] training on {x_tr.shape[0]:,} x {x_tr.shape[1]:,} ...")
    rf.fit(x_tr, train["label"].to_numpy())
    prob = rf.predict_proba(x_te)[:, 1]
    results["rf"] = classification_metrics(y_te, prob)
    preds_dir = RESULTS / "gene_split"
    preds_dir.mkdir(exist_ok=True)
    pd.DataFrame({"y_true": y_te, "y_prob": prob.round(6), "gene": test["gene"],
                  "chrom": test["chrom"], "pos": test["pos"]}).to_csv(
        preds_dir / "rf_gene_preds.csv", index=False)
    print(f"[rf/gene] AUROC={results['rf']['auroc']:.4f} AUPRC={results['rf']['auprc']:.4f}")

    lr = LogisticRegression(max_iter=5000, random_state=SEED)
    lr.fit(x_tr, train["label"].to_numpy())
    prob = lr.predict_proba(x_te)[:, 1]
    results["kmer_lr"] = classification_metrics(y_te, prob)
    print(f"[kmer_lr/gene] AUROC={results['kmer_lr']['auroc']:.4f}")

    (preds_dir / "rf_gene_metrics.json").write_text(json.dumps(results, indent=2))
    print("saved -> results/gene_split/")


if __name__ == "__main__":
    main()
