"""
Phase 2 — Leakage-aware data splits.

Reads:
    data/processed/dataset.csv            (from Phase 1)

Writes:
    data/processed/splits.csv             chrom,pos,ref,alt,label,sequence,gene,split_chr,split_random
    data/processed/splits_stats.json

Protocol
--------
split_chr    : honest protocol.  test = chr7 & chr17 (never seen in training);
               validation = 10% stratified random from the remaining chromosomes
               (only used for early stopping / model selection);
               the rest = train.

split_random : naive stratified random 80/10/10.  Kept ONLY to quantify how much
               the naive split inflates metrics (the leakage experiment of Phase 4).

split_gene   : gene-held-out split (test = rows of the 20 most frequent gene symbols).
               Built for future work only — no model is trained on it.

Additionally removes exact-duplicate sequences before splitting (drop both rows
when labels conflict).  Note: this is the cheap end of de-duplication; near-duplicate
homology across chromosomes (segmental duplications) is a documented limitation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "processed" / "dataset.csv"
OUT_CSV = ROOT / "data" / "processed" / "splits.csv"
OUT_STATS = ROOT / "data" / "processed" / "splits_stats.json"

TEST_CHR = ["chr7", "chr17"]
VAL_FRACTION = 0.10
TRAIN_FRACTION_RANDOM = 0.80
SEED = 42
GENE_TEST_TOP_N = 20


def dedup_and_conflicts(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop windows whose sequence carries conflicting labels, then exact duplicates.

    Returns (deduplicated dataframe in original row order, number of conflicting
    sequences found). Pure function over the given frame — no I/O.
    """
    lab_nunique = df.groupby("sequence")["label"].nunique()
    conflict_seqs = lab_nunique[lab_nunique > 1].index
    out = df[~df["sequence"].isin(conflict_seqs)].copy()
    return out.drop_duplicates(subset="sequence").reset_index(drop=True), len(conflict_seqs)


def add_gene_split(df: pd.DataFrame, top_n: int = GENE_TEST_TOP_N) -> pd.Series:
    """split_gene: 'test' for any row touching a held-out (top-N) gene symbol.

    ClinVar lists multiple genes separated by ';' (e.g. 'NOC2L;SAMD11'). A row
    whose genes include ANY held-out symbol goes to test — the remaining genes of
    that row are also removed from train — so no held-out gene ever straddles the
    split. Gene frequency is counted per symbol.
    """
    gene_lists = df["gene"].fillna("").str.split(";")
    # exclude the empty string: gene-less rows must not create a "" "symbol"
    # that could enter the held-out top-N set
    freq = pd.Series([g for lst in gene_lists for g in lst if g]).value_counts()
    top = set(freq.index[:top_n])
    split = pd.Series("train", index=df.index, dtype=object)
    any_in_top = gene_lists.map(lambda lst: any(g in top for g in lst))
    split[any_in_top] = "test"
    return split


def stratified_fractions(df: pd.DataFrame, fracs: dict[str, float],
                         seed: int) -> pd.Series:
    """Assign split labels per class with the given fractions (remainder -> train)."""
    out = pd.Series("train", index=df.index, dtype=object)
    for label, sub in df.groupby("label", sort=False):
        idx = sub.sample(frac=1, random_state=seed).index  # shuffle
        n = len(idx)
        start = 0
        for name, f in fracs.items():
            end = start + int(round(f * n))
            out.loc[idx[start:end]] = name
            start = end
    return out


def main() -> None:
    df = pd.read_csv(DATASET, dtype={"chrom": str, "ref": str, "alt": str,
                                     "gene": str, "sequence": str})
    stats: dict[str, object] = {"n_start": len(df)}

    # --- exact-duplicate sequences: drop conflicting-label duplicates entirely ---
    df, n_conflict = dedup_and_conflicts(df)
    stats["n_conflict_seq_dropped"] = n_conflict
    stats["n_after_exact_dedup"] = len(df)

    # --- honest split: chromosome-held-out test + random validation from the rest ---
    df["split_chr"] = "train"
    df.loc[df["chrom"].isin(TEST_CHR), "split_chr"] = "test"
    rest = df["split_chr"] == "train"
    val_idx = (df[rest]
               .groupby("label", sort=False)
               .sample(frac=VAL_FRACTION, random_state=SEED)
               .index)
    df.loc[val_idx, "split_chr"] = "val"

    # --- naive split: stratified random 80/10/10 (leakage experiment only) ---
    df["split_random"] = stratified_fractions(
        df,
        {"test": 1 - TRAIN_FRACTION_RANDOM - VAL_FRACTION,
         "val": VAL_FRACTION},
        SEED,
    )

    # --- gene-held-out split: column built for future work, nothing trained on it ---
    df["split_gene"] = add_gene_split(df)
    gene_counts = df.groupby(["split_gene", "label"]).size().unstack(fill_value=0)
    stats["gene_split_top_n"] = GENE_TEST_TOP_N
    stats["gene_split_counts"] = gene_counts.to_dict("index")

    counts = {s: df.groupby(["split_" + k, "label"]).size().unstack(fill_value=0)
              .to_dict("index")
              for s, k in [("chr_split", "chr"), ("random_split", "random")]}
    stats.update({
        "test_chromosomes": TEST_CHR,
        "seed": SEED,
        "counts": counts,
    })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    OUT_STATS.write_text(json.dumps(stats, indent=2))

    print(f"rows: {len(df):,} -> {OUT_CSV.name}")
    for sname, key in [("chromosome split", "split_chr"), ("random split", "split_random"),
                       ("gene split", "split_gene")]:
        print(f"  {sname}:")
        for part in ["train", "val", "test"]:
            sub = df[df[key] == part]["label"].value_counts()
            if len(sub):
                print(f"    {part:>5}: pathogenic={sub.get(1, 0):>7,}  benign={sub.get(0, 0):>7,}")


if __name__ == "__main__":
    main()
