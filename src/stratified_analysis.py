"""
Task 3 — attach metadata to the saved test predictions and stratify performance.

For the six existing preds files (rf/cnn/transformer x chr/random) the test-row
ordering of prep()/run_protocol() reproduces the splits.csv row order exactly, so
metadata is reconstructed by filtering splits.csv in file order. Row counts (and
labels) are verified before anything is written.

Writes:
    results/preds/{name}_with_meta.csv   y_true,y_prob,chrom,pos,ref,alt,gene,gc_content
    results/stratified_analysis.json     AUROC by chromosome, GC quartile, top-10 genes

Usage:
    python src/stratified_analysis.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import RESULTS, load_splits


def gc_fraction(seq: pd.Series) -> pd.Series:
    return (seq.str.count("[GC]") / seq.str.len()).round(4)


def stratified_aurocs(meta: pd.DataFrame) -> dict:
    """AUROC by chromosome, GC quartile, and top-10 most frequent genes."""
    out: dict[str, dict] = {"by_chromosome": {}, "by_gc_quartile": {}, "by_gene": {}}
    y = meta["y_true"].to_numpy()
    p = meta["y_prob"].to_numpy()

    for chrom, sub in meta.groupby("chrom"):
        out["by_chromosome"][chrom] = round(
            float(roc_auc_score(sub["y_true"], sub["y_prob"])), 4)

    quartile = pd.qcut(meta["gc_content"], 4,
                       labels=["Q1(low GC)", "Q2", "Q3", "Q4(high GC)"])
    for q, sub in meta.groupby(quartile, observed=True):
        if sub["y_true"].nunique() == 2:
            out["by_gc_quartile"][str(q)] = round(
                float(roc_auc_score(sub["y_true"], sub["y_prob"])), 4)

    genes = meta["gene"].fillna("")
    top = genes.value_counts().head(10)
    out["gene_coverage"] = round(float(genes.isin(top.index).mean()), 4)
    for gene, sub in meta[genes.isin(top.index)].groupby("gene"):
        if sub["y_true"].nunique() == 2:
            out["by_gene"][gene] = {
                "auroc": round(float(roc_auc_score(sub["y_true"], sub["y_prob"])), 4),
                "n": len(sub),
            }
    return out


def main() -> None:
    df = load_splits()
    preds_dir = RESULTS / "preds"
    analysis: dict[str, dict] = {}

    for name in ["rf_chr", "rf_random", "cnn_chr", "cnn_random",
                 "transformer_chr", "transformer_random"]:
        protocol = name.rsplit("_", 1)[1]
        src = preds_dir / f"{name}.csv"
        if not src.exists():
            print(f"skip {name} (missing)")
            continue
        preds = pd.read_csv(src)
        meta = df[df[f"split_{protocol}"] == "test"].reset_index(drop=True)
        assert len(meta) == len(preds), (
            f"{name}: row-count mismatch ({len(meta)} vs {len(preds)})")
        assert np.allclose(meta["label"].to_numpy(), preds["y_true"].to_numpy()), \
            f"{name}: label order mismatch — reconstruction is not row-aligned"

        out = meta[["chrom", "pos", "ref", "alt", "gene"]].copy()
        out.insert(0, "y_prob", preds["y_prob"])
        out.insert(0, "y_true", preds["y_true"].astype(int))
        out["gc_content"] = gc_fraction(meta["sequence"]).to_numpy()
        out.to_csv(preds_dir / f"{name}_with_meta.csv", index=False)

        analysis[name] = stratified_aurocs(out)
        print(f"[{name}] metadata attached: {len(out):,} rows "
              f"(labels verified against splits.csv)")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "stratified_analysis.json").write_text(json.dumps(analysis, indent=2))
    print("saved -> results/stratified_analysis.json + preds/*_with_meta.csv")


if __name__ == "__main__":
    main()
