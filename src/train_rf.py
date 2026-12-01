"""
Phase 3a — Random Forest baseline on k-mer count features.

Trains one model per split protocol and writes metrics + test predictions:
    results/rf_metrics.json          (metrics for both split protocols)
    results/preds/rf_chr.csv         (test predictions, chromosome-held-out)
    results/preds/rf_random.csv      (test predictions, naive random split)

Usage:
    python src/train_rf.py [--split chr|random|both] [--max-per-class 30000]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer

from common import RESULTS, SEED, classification_metrics, load_splits, seed_everything


def build_features(train_seqs: list[str], *other_seqs: list[str]):
    """k-mer counts (k=3..5), densified for sklearn RF speed.

    Vectorizer is fit on TRAIN only (no vocab leakage). Sparse->dense conversion
    makes RandomForest training roughly an order of magnitude faster on CPU.
    60k x ~1.4k float32 fits comfortably in RAM.
    Returns (x_train, [x_other, ...], vectorizer).
    """
    vec = CountVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True,
                          dtype=np.float32)
    x_train = vec.fit_transform(train_seqs).toarray()
    return x_train, [vec.transform(s).toarray() for s in other_seqs], vec


RF_SCHEMA_VERSION = 1


def save_rf_artifact(path, rf, vec, meta: dict | None = None) -> None:
    """Standardized RF artifact: schema version + fitted model + vectorizer + meta."""
    joblib.dump({"schema_version": RF_SCHEMA_VERSION, "rf": rf,
                 "vectorizer": vec, "meta": meta or {}}, path)


def load_rf_artifact(path) -> dict:
    """Load a standardized RF artifact; reject incomplete/legacy blobs loudly."""
    blob = joblib.load(path)
    if not (isinstance(blob, dict) and {"rf", "vectorizer"} <= set(blob)):
        raise ValueError(
            f"{path}: not a standardized RF artifact (expected a dict with at least "
            f"'rf' and 'vectorizer' keys). Regenerate it with train_rf.py.")
    return blob


def run_protocol(df, split_col: str, max_per_class: int, tag: str) -> dict:
    train = df[df[split_col] == "train"]
    val = df[df[split_col] == "val"]
    test = df[df[split_col] == "test"]

    # balanced cap on the training set only (seeded, per class)
    rng = np.random.default_rng(SEED)
    if max_per_class and len(train) > 2 * max_per_class:
        train = pd.concat([
            g.sample(n=max_per_class, random_state=int(rng.integers(1 << 31)))
            for _, g in train.groupby("label")
        ])

    x_train, y_train = train["sequence"].tolist(), train["label"].to_numpy()
    x_val, y_val = val["sequence"].tolist(), val["label"].to_numpy()
    x_test, y_test = test["sequence"].tolist(), test["label"].to_numpy()

    x_train_f, (x_val_f, x_test_f), vec = build_features(x_train, x_val, x_test)

    rf = RandomForestClassifier(
        n_estimators=400, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED,
    )
    print(f"  [{tag}] training RF on {x_train_f.shape[0]:,} x {x_train_f.shape[1]:,} ...")
    rf.fit(x_train_f, y_train)

    RESULTS.joinpath("weights").mkdir(exist_ok=True)
    save_rf_artifact(RESULTS / "weights" / f"rf_{tag}.joblib", rf, vec, {
        "protocol": tag, "max_per_class": max_per_class,
        "n_train": int(x_train_f.shape[0]), "n_features": int(x_train_f.shape[1]),
        "seed": SEED,
    })

    out: dict = {"n_train": int(x_train_f.shape[0]),
                 "n_features": int(x_train_f.shape[1])}
    for name, (xf, yf) in {"val": (x_val_f, y_val), "test": (x_test_f, y_test)}.items():
        if len(yf) == 0:
            continue
        prob = rf.predict_proba(xf)[:, 1]
        out[name] = classification_metrics(yf, prob)
        if name == "test":
            RESULTS.joinpath("preds").mkdir(exist_ok=True)
            np.savetxt(RESULTS / "preds" / f"rf_{tag}.csv",
                       np.column_stack([y_test, prob]), delimiter=",",
                       header="y_true,y_prob", comments="", fmt="%.6f")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["chr", "random", "both"], default="both")
    ap.add_argument("--max-per-class", type=int, default=30000)
    args = ap.parse_args()

    seed_everything()
    df = load_splits()
    protocols = ["chr", "random"] if args.split == "both" else [args.split]

    metrics = {}
    for tag in protocols:
        print(f"[RF] protocol: {tag}")
        metrics[tag] = run_protocol(df, f"split_{tag}", args.max_per_class, tag)
        print(f"  [{tag}] test metrics:", json.dumps(metrics[tag]["test"], indent=2))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "rf_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved -> results/rf_metrics.json")


if __name__ == "__main__":
    main()
