"""
Task 6 — residual leakage audit: quantified, not assumed.

Two SNVs within 200 bp on the same chromosome produce overlapping 201-bp windows.
For each split protocol we measure:

  1. fraction of TEST variants having a TRAIN variant within 200 bp on the same
     chromosome — the residual leakage surface of that protocol. For the
     chromosome-held-out split this is 0.0 by construction (asserted).
  2. within the chr-protocol test set itself: fraction of variants having ANOTHER
     test variant within 200 bp — correlated test rows mean the bootstrap CIs are
     optimistic.

Implementation: positions sorted per chromosome + np.searchsorted (vectorised,
no pairwise loops).

Writes:
    results/leakage_audit.json

Usage:
    python src/leakage_audit.py [--window 200]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import RESULTS, load_splits


def near_train_fraction(train_pos_by_chrom: dict[str, np.ndarray],
                        test: pd.DataFrame, window: int) -> float:
    """Fraction of test rows with any train position within `window` bp (same chrom)."""
    hits = 0
    total = 0
    for chrom, grp in test.groupby("chrom"):
        tp = train_pos_by_chrom.get(chrom)
        qp = grp["pos"].to_numpy()
        if tp is None or len(tp) == 0:
            continue
        idx = np.searchsorted(tp, qp)
        left = tp[np.clip(idx - 1, 0, len(tp) - 1)]
        right = tp[np.clip(idx, 0, len(tp) - 1)]
        near = (np.abs(qp - left) <= window) | (np.abs(right - qp) <= window)
        hits += int(near.sum())
        total += len(qp)
    return hits / total if total else 0.0


def self_near_fraction(test: pd.DataFrame, window: int) -> tuple[float, int]:
    """Fraction of test rows with ANOTHER test variant within `window` bp.

    Positions are unique within a chromosome after Phase-2 de-duplication (asserted
    here), so excluding own position = checking the immediate sorted neighbours.
    """
    hits = 0
    total = 0
    for chrom, grp in test.groupby("chrom"):
        pos = np.sort(grp["pos"].to_numpy())
        assert (np.diff(pos) > 0).all(), f"duplicate positions in test set ({chrom})"
        idx = np.arange(len(pos))
        left_ok = idx > 0
        right_ok = idx < len(pos) - 1
        near = np.zeros(len(pos), dtype=bool)
        near[left_ok] |= (pos[idx[left_ok]] - pos[idx[left_ok] - 1]) <= window
        near[right_ok] |= (pos[idx[right_ok] + 1] - pos[idx[right_ok]]) <= window
        hits += int(near.sum())
        total += len(pos)
    return hits / total if total else 0.0, total


def positions_by_chrom(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {chrom: np.sort(grp["pos"].to_numpy())
            for chrom, grp in df.groupby("chrom")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=200)
    args = ap.parse_args()

    df = load_splits()
    audit: dict[str, object] = {"window_bp": args.window}

    for protocol in ("chr", "random"):
        train = df[df[f"split_{protocol}"] == "train"]
        test = df[df[f"split_{protocol}"] == "test"]
        frac = near_train_fraction(positions_by_chrom(train), test, args.window)
        if protocol == "chr":
            assert frac == 0.0, (
                "chromosome-held-out test has train neighbours within "
                f"{args.window} bp — the split is broken (fraction {frac:.4f})")
        audit[f"{protocol}_test_with_train_within_{args.window}bp"] = round(frac, 6)
        print(f"[{protocol}] test variants with a train variant within "
              f"{args.window} bp: {frac:.6f}")

    chr_test = df[df["split_chr"] == "test"]
    self_frac, n = self_near_fraction(chr_test, args.window)
    audit["chr_test_rows_with_another_test_within_window"] = round(self_frac, 6)
    audit["chr_test_n"] = int(n)
    print(f"[chr] test variants with ANOTHER test variant within "
          f"{args.window} bp: {self_frac:.6f} (of {n:,})")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "leakage_audit.json").write_text(json.dumps(audit, indent=2))
    print("saved -> results/leakage_audit.json")


if __name__ == "__main__":
    main()
