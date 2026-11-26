"""
Unit tests for the pure logic of the pipeline (no heavy I/O).

Covers:
    - normalize_label        (composite / ambiguous ClinVar significance strings)
    - dedup_and_conflicts    (duplicate + label-conflict removal in build_splits)
    - stratified_fractions   (class-stratified split assignment)
    - one_hot                (shape and N handling)
    - a guard test: no identical sequence may appear in both train and test under
      either split column (skipped automatically if splits.csv is not built yet).

Run:
    .venv\\Scripts\\python -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_dataset import normalize_label
from build_splits import dedup_and_conflicts, stratified_fractions
from train_torch import one_hot

SPLITS_CSV = Path(__file__).resolve().parents[1] / "data" / "processed" / "splits.csv"


# ------------------------------------------------------------ normalize_label
@pytest.mark.parametrize("value,expected", [
    ("Pathogenic", 1),
    ("Likely pathogenic", 1),
    ("Pathogenic/Likely pathogenic", 1),
    ("Likely pathogenic/Pathogenic", 1),
    ("Benign", 0),
    ("Likely benign", 0),
    ("Benign/Likely benign", 0),
])
def test_normalize_label_keeps_strict_values(value, expected):
    assert normalize_label(value) == expected


@pytest.mark.parametrize("value", [
    "Pathogenic/risk factor",
    "Uncertain significance",
    "Conflicting classifications of pathogenicity",
    "Pathogenic/Likely pathogenic, low penetrance",
    "drug response",
    "not provided",
    "-",
])
def test_normalize_label_drops_ambiguous(value):
    assert normalize_label(value) is None


def test_normalize_label_is_whitespace_and_case_insensitive():
    assert normalize_label(" Pathogenic / Likely pathogenic ") == 1
    assert normalize_label("benign") == 0


# ------------------------------------------------------------ dedup_and_conflicts
def test_dedup_and_conflicts_drops_duplicates_and_conflicts():
    df = pd.DataFrame({
        "sequence": ["AAA", "AAA", "CCC", "CCC", "GGG", "TTT"],
        "label": [1, 1, 0, 1, 0, 0],   # AAA duplicate-same, CCC conflict, GGG unique
    })
    out, n_conflict = dedup_and_conflicts(df)
    # CCC carried both labels -> both rows dropped
    assert "CCC" not in out["sequence"].tolist()
    assert n_conflict == 1
    # AAA appeared twice with the same label -> exactly one row survives
    assert (out["sequence"] == "AAA").sum() == 1
    # GGG and TTT untouched
    assert set(out["sequence"]) == {"AAA", "GGG", "TTT"}
    assert len(out) == 3


def test_dedup_and_conflicts_preserves_row_order():
    df = pd.DataFrame({
        "sequence": ["TTT", "AAA", "AAA", "GGG"],
        "label": [0, 1, 1, 0],
    })
    out, _ = dedup_and_conflicts(df)
    assert out["sequence"].tolist() == ["TTT", "AAA", "GGG"]


# ------------------------------------------------------------ stratified_fractions
def test_stratified_fractions_respects_fractions_per_class():
    df = pd.DataFrame({
        "label": [0] * 100 + [1] * 100,
    })
    splits = stratified_fractions(df, {"test": 0.1, "val": 0.1}, seed=42)
    for label in (0, 1):
        sub = splits[df["label"] == label]
        assert (sub == "test").sum() == 10
        assert (sub == "val").sum() == 10
        assert (sub == "train").sum() == 80


def test_stratified_fractions_is_deterministic_and_disjoint():
    df = pd.DataFrame({"label": [0, 1] * 50})
    a = stratified_fractions(df, {"test": 0.2, "val": 0.1}, seed=7)
    b = stratified_fractions(df, {"test": 0.2, "val": 0.1}, seed=7)
    assert (a == b).all()
    test_rows = set(df.index[a == "test"])
    val_rows = set(df.index[a == "val"])
    train_rows = set(df.index[a == "train"])
    assert not (test_rows & val_rows) and not (test_rows & train_rows) \
        and not (val_rows & train_rows)


# ------------------------------------------------------------ one_hot
def test_one_hot_shape_and_values():
    seqs = ["ACGT", "A"]
    with pytest.raises(ValueError):
        one_hot(seqs)  # ragged lengths are not supported by design


def test_one_hot_encodes_acgt_and_n():
    seqs = ["ACGTN", "NNNNN"]
    x = one_hot(seqs)
    assert x.shape == (2, 5, 4)
    assert x.dtype == np.float32
    # A -> channel 0 hot, C -> 1, G -> 2, T -> 3
    assert x[0, 0].tolist() == [1, 0, 0, 0]
    assert x[0, 1].tolist() == [0, 1, 0, 0]
    assert x[0, 2].tolist() == [0, 0, 1, 0]
    assert x[0, 3].tolist() == [0, 0, 0, 1]
    # N (and anything non-ACGT) becomes an all-zero vector
    assert x[0, 4].sum() == 0
    assert x[1].sum() == 0
    # each position has at most one hot channel
    assert (x.sum(axis=2) <= 1).all()


# ------------------------------------------------------------ guard: split hygiene
@pytest.mark.skipif(not SPLITS_CSV.exists(), reason="splits.csv not built yet")
def test_no_identical_sequence_in_train_and_test():
    df = pd.read_csv(SPLITS_CSV, usecols=["sequence", "split_chr", "split_random"])
    for col in ("split_chr", "split_random"):
        train_seqs = set(df.loc[df[col] == "train", "sequence"])
        test_seqs = set(df.loc[df[col] == "test", "sequence"])
        leaked = train_seqs & test_seqs
        assert not leaked, (
            f"{len(leaked)} identical sequences appear in both train and test ({col})"
        )
