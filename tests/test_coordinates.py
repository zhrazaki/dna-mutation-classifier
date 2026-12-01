"""
Coordinate-handling tests for `extract_sequences` (Phase 1 of the audit).

Uses a small synthetic 400 bp reference chromosome so every case is deterministic:
    SEQ[p-1] is the reference base at 1-based position p (SEQ is 'ACGT'-repeating).

Boundary cases covered: position 1, near-start, position 100, middle, near-end,
last base, out-of-range position, and an invalid chromosome.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from pyfaidx import Fasta

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_dataset import extract_sequences

SEQ = ("ACGT" * 100)[:400]  # 400 bp synthetic chromosome
FLANK = 100
WIN = 2 * FLANK + 1


@pytest.fixture()
def genome(tmp_path):
    fa = tmp_path / "synthetic.fa"
    lines = "\n".join(SEQ[i:i + 60] for i in range(0, len(SEQ), 60))
    fa.write_text(f">chrT\n{lines}\n")
    return Fasta(str(fa))


def one_row(pos: int, ref: str | None = None, chrom: str = "chrT") -> pd.DataFrame:
    if ref is None:
        ref = SEQ[pos - 1]
    return pd.DataFrame({"chrom": [chrom], "pos": [pos], "ref": [ref]})


def test_position_1_pads_100_left_bases(genome):
    seqs, stats = extract_sequences(one_row(1, ref=SEQ[0]), FLANK, 0.5, genome=genome)
    s = seqs[0]
    assert len(s) == WIN
    assert s[:100] == "N" * 100          # left padding fills the truncated side
    assert s[100] == SEQ[0]              # center = the variant base (index 100)
    assert s[101:] == SEQ[1:101]         # right side untouched, no shift
    assert stats["n_ref_mismatch_dropped"] == 0


def test_position_50_left_padding_matches_truncation(genome):
    seqs, _ = extract_sequences(one_row(50, ref=SEQ[49]), FLANK, 0.5, genome=genome)
    s = seqs[0]
    assert len(s) == WIN
    assert s[:51] == "N" * 51            # positions -50..0 do not exist
    assert s[51] == SEQ[0]               # window starts at position 1
    assert s[100] == SEQ[49]             # center is the variant base
    assert s[101:] == SEQ[50:150]        # right side untouched, no shift


def test_position_100_needs_one_left_base(genome):
    seqs, _ = extract_sequences(one_row(100, ref=SEQ[99]), FLANK, 0.5, genome=genome)
    s = seqs[0]
    assert len(s) == WIN
    assert s[0] == "N"
    assert s[100] == SEQ[99]
    assert s[101:] == SEQ[100:200]


def test_middle_position_has_no_padding(genome):
    seqs, _ = extract_sequences(one_row(150, ref=SEQ[149]), FLANK, 0.10, genome=genome)
    s = seqs[0]
    assert len(s) == WIN
    assert "N" not in s
    assert s == SEQ[49:250]
    assert s[100] == SEQ[149]            # no coordinate shift


def test_near_end_pads_right(genome):
    pos = 350
    seqs, _ = extract_sequences(one_row(pos, ref=SEQ[pos - 1]), FLANK, 0.5, genome=genome)
    s = seqs[0]
    assert len(s) == WIN
    assert s[100] == SEQ[pos - 1]
    assert s[101:151] == SEQ[pos:400]    # real bases up to the chromosome end
    assert s[151:] == "N" * 50           # right padding fills the truncated side


def test_last_base_pads_100_right(genome):
    pos = 400
    seqs, _ = extract_sequences(one_row(pos, ref=SEQ[pos - 1]), FLANK, 0.5, genome=genome)
    s = seqs[0]
    assert len(s) == WIN
    assert s[100] == SEQ[399]
    assert s[101:] == "N" * 100


def test_out_of_range_position_is_ref_mismatch(genome):
    # position 401 does not exist; the extracted window cannot center the variant,
    # so the ref-base QC must drop it (no crash, no wrong sequence)
    seqs, stats = extract_sequences(one_row(401, ref="A"), FLANK, 0.5, genome=genome)
    assert seqs[0] is None
    assert stats["n_ref_mismatch_dropped"] == 1


def test_invalid_chromosome_counts_bad_window(genome):
    seqs, stats = extract_sequences(one_row(150, chrom="chrZ"), FLANK, 0.5, genome=genome)
    assert seqs[0] is None
    assert stats["n_bad_window_dropped"] == 1


def test_production_n_filter_drops_heavily_padded_windows(genome):
    # with the production 10% N budget, position 1 (50% N) is dropped
    seqs, stats = extract_sequences(one_row(1, ref=SEQ[0]), FLANK, 0.10, genome=genome)
    assert seqs[0] is None
    assert stats["n_bad_window_dropped"] == 1
