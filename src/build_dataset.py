"""
Phase 1 — Build the ClinVar SNV pathogenicity dataset.

Reads:
    data/raw/variant_summary.txt.gz   (NCBI ClinVar tab-delimited export)
    data/external/hg38.fa             (UCSC hg38 reference genome)

Writes:
    data/processed/dataset.csv        chrom,pos,ref,alt,label,gene,sequence
    data/processed/dataset_stats.json filter-funnel counts

Usage:
    python src/build_dataset.py [--flank 100] [--max-n-frac 0.10]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from pyfaidx import Fasta
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_CLINVAR = ROOT / "data" / "raw" / "variant_summary.txt.gz"
RAW_GENOME = ROOT / "data" / "external" / "hg38.fa"
OUT_CSV = ROOT / "data" / "processed" / "dataset.csv"
OUT_STATS = ROOT / "data" / "processed" / "dataset_stats.json"

PATHOGENIC = {"pathogenic", "likely pathogenic"}
BENIGN = {"benign", "likely benign"}
KEEP_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX"}


def normalize_label(value: str) -> int | None:
    """Strict label mapping. Anything ambiguous or composite is dropped."""
    parts = {p.strip().lower() for p in str(value).split("/")}
    if parts <= PATHOGENIC:
        return 1
    if parts <= BENIGN:
        return 0
    return None  # VUS, conflicting, drug response, risk factor, ...


def normalize_chrom(value: str) -> str | None:
    c = str(value).strip()
    if not c.startswith("chr"):
        c = "chr" + c
    return c if c in KEEP_CHROMS else None


def load_clinvar() -> pd.DataFrame:
    needed = [
        "Type", "Chromosome", "Start", "Stop", "ReferenceAlleleVCF",
        "AlternateAlleleVCF", "ClinicalSignificance", "Assembly", "GeneSymbol",
    ]
    df = pd.read_csv(
        RAW_CLINVAR, sep="\t", dtype=str,
        usecols=lambda c: c.lstrip("#") in needed,
        low_memory=False,
    )
    df.columns = [c.lstrip("#") for c in df.columns]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(f"ClinVar file is missing expected columns {missing}.\n"
                 f"Available: {list(df.columns)}")
    return df


def extract_sequences(df: pd.DataFrame, flank: int, max_n_frac: float,
                      genome: "Fasta | None" = None) -> tuple[list, dict]:
    """Fetch ±flank windows; drop records whose ref base mismatches the genome.

    Coordinates: ClinVar positions are 1-based; pyfaidx slicing is 0-based
    half-open, so the window for position `pos` is the half-open interval
    [pos-1-flank, pos+flank). Windows truncated at a chromosome edge are padded
    with 'N' to exactly 2*flank+1 characters.
    """
    if genome is None:
        genome = Fasta(str(RAW_GENOME))
    win = 2 * flank + 1
    seqs: list = [None] * len(df)
    n_ref_mismatch = 0
    n_bad_window = 0

    for i, (chrom, pos, ref) in enumerate(
        tqdm(zip(df["chrom"], df["pos"], df["ref"]),
             total=len(df), desc="extracting windows")
    ):
        if chrom not in genome:
            n_bad_window += 1
            continue
        rec = genome[chrom]
        start0 = max(pos - 1 - flank, 0)
        end0 = min(pos + flank, len(rec))
        s = str(rec[start0:end0]).upper()
        # pad windows truncated at a chromosome edge:
        # left  = bases missing before the window  = max(0, flank - (pos - 1))
        # right = bases missing after the window   = max(0, pos + flank - len(rec))
        left_pad = max(0, flank - (pos - 1))
        right_pad = max(0, pos + flank - len(rec))
        if left_pad or right_pad:
            s = "N" * left_pad + s + "N" * right_pad
        if len(s) != win:  # guard: extraction must yield exactly 2*flank+1 bases
            raise AssertionError(
                f"window length {len(s)} != {win} for {chrom}:{pos} "
                f"(start0={start0}, end0={end0}, left_pad={left_pad}, right_pad={right_pad})")

        center = s[flank]  # the variant base itself (always index `flank`)
        if center != ref:
            n_ref_mismatch += 1
            continue
        if s.count("N") / win > max_n_frac:
            n_bad_window += 1
            continue
        seqs[i] = s

    stats = {"n_ref_mismatch_dropped": n_ref_mismatch,
             "n_bad_window_dropped": n_bad_window}
    return seqs, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flank", type=int, default=100,
                    help="bp of context on each side (window = 2*flank+1)")
    ap.add_argument("--max-n-frac", type=float, default=0.10,
                    help="drop windows with more N fraction than this")
    args = ap.parse_args()
    win = 2 * args.flank + 1

    stats: dict[str, object] = {"flank": args.flank, "window": win}
    print(f"[1/4] loading {RAW_CLINVAR.name} ...")
    df = load_clinvar()
    stats["n_rows_total"] = len(df)

    print("[2/4] filtering ...")
    df = df[(df["Assembly"] == "GRCh38")
            & (df["Type"] == "single nucleotide variant")
            & (df["Start"] == df["Stop"])]
    stats["n_snv_grch38"] = len(df)

    df["ref"] = df["ReferenceAlleleVCF"].str.upper()
    df["alt"] = df["AlternateAlleleVCF"].str.upper()
    df = df[df["ref"].str.fullmatch("[ACGT]") & df["alt"].str.fullmatch("[ACGT]")]
    stats["n_acgt_alleles"] = len(df)

    df["chrom"] = df["Chromosome"].map(normalize_chrom)
    df = df[df["chrom"].notna()]
    stats["n_chrom_1_22_x"] = len(df)

    df["pos"] = pd.to_numeric(df["Start"], errors="coerce")
    df = df[df["pos"].notna() & (df["pos"] >= 1)]
    df["pos"] = df["pos"].astype("int64")  # 1-based genomic coordinate
    df["label"] = df["ClinicalSignificance"].map(normalize_label)
    df = df[df["label"].notna()]
    stats["n_strict_labels"] = len(df)

    # de-duplicate: one row per (position, alleles); drop label conflicts outright
    df = df.drop_duplicates(subset=["chrom", "pos", "ref", "alt", "label"])
    df = df[~df.duplicated(subset=["chrom", "pos", "ref", "alt"], keep=False)]
    stats["n_after_dedup"] = len(df)

    df = df.sort_values(["chrom", "pos"], kind="stable").reset_index(drop=True)
    counts = df["label"].value_counts().to_dict()
    stats["n_pathogenic"] = counts.get(1, 0)
    stats["n_benign"] = counts.get(0, 0)

    print(f"[3/4] extracting {win}-bp windows from the reference genome ...")
    seqs, extra = extract_sequences(df, args.flank, args.max_n_frac)
    stats.update(extra)
    df["sequence"] = seqs
    df = df[df["sequence"].notna()]
    stats["n_final"] = len(df)
    final = df["label"].value_counts().to_dict()
    stats["n_final_pathogenic"] = final.get(1, 0)
    stats["n_final_benign"] = final.get(0, 0)

    out = df[["chrom", "pos", "ref", "alt", "label", "GeneSymbol", "sequence"]].rename(
        columns={"GeneSymbol": "gene"})
    assert (out["sequence"].str.len() == win).all(), (
        f"window-length guard failed: all windows must be exactly {win} bases")
    assert (out["chrom"].map(lambda c: c in KEEP_CHROMS)).all(), (
        "chromosome guard failed: unexpected chromosome in output")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    OUT_STATS.write_text(json.dumps(stats, indent=2))

    print("[4/4] done.")
    print(f"      dataset -> {OUT_CSV}")
    print(f"      stats   -> {OUT_STATS}")
    print(f"      pathogenic={final.get(1, 0):>7}  benign={final.get(0, 0):>7}"
          f"  (window={win}bp)")


if __name__ == "__main__":
    main()
