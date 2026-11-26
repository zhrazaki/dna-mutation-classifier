"""Shared helpers: paths, split loading, seeding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SEED = 42


def load_splits() -> pd.DataFrame:
    return pd.read_csv(DATA / "splits.csv", dtype={
        "chrom": str, "ref": str, "alt": str, "gene": str,
        "sequence": str, "split_chr": str, "split_random": str,
    })


def seed_everything(seed: int = SEED) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """AUROC, AUPRC, MCC and F1 at the default 0.5 threshold."""
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from sklearn.metrics import matthews_corrcoef

    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }


def upsert_table_rows(rows: list[dict]) -> None:
    """Insert/replace rows in results/comparison_table.csv keyed by (model, protocol)."""
    path = RESULTS / "comparison_table.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(table) and len(new):
        key = table["model"].astype(str) + " | " + table["protocol"].astype(str)
        nkey = new["model"].astype(str) + " | " + new["protocol"].astype(str)
        table = table[~key.isin(set(nkey))]
    table = pd.concat([table, new], ignore_index=True)
    table.to_csv(path, index=False)
