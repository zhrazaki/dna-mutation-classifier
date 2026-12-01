"""
Task 1 — shared-test-set leakage comparison.

The original Phase-4 gap (chr-trained model on chr test vs random-trained model on
random test) conflates two effects: model quality and test-set composition. Here every
random-split-trained model is evaluated on the SAME rows as the chromosome protocol
(chr7 + chr17 test rows from splits.csv), so the gap is measured on one test set.

- cnn_random / transformer_random: weights exist -> inference only.
- rf_random: no saved weights -> retrained here with the identical recipe
  (seeded, deterministic) and dumped with joblib for reuse.

Writes:
    results/preds/{model}_random_on_chr.csv   y_true,y_prob,chrom,pos,ref,alt,gene,gc_content
    results/weights/rf_random.joblib
    results/shared_test_metrics.json
    rows appended to results/comparison_table.csv (protocol = "random-train / chr-test")

Usage:
    python src/shared_test_eval.py [--max-per-class 30000]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer

from common import RESULTS, SEED, classification_metrics, load_splits, seed_everything, upsert_table_rows
from train_rf import save_rf_artifact
from train_torch import CNN1D, TinyTransformer, one_hot, predict

PROTOCOL_LABEL = "random-train / chr-test"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=30000)
    args = ap.parse_args()

    seed_everything()
    df = load_splits()
    test = df[df["split_chr"] == "test"].reset_index(drop=True)
    gc = test["sequence"].str.count("[GC]") / test["sequence"].str.len()
    meta = pd.DataFrame({
        "y_true": test["label"].to_numpy(),
        "chrom": test["chrom"], "pos": test["pos"],
        "ref": test["ref"], "alt": test["alt"], "gene": test["gene"],
        "gc_content": gc.round(4),
    })
    y = meta["y_true"].to_numpy()
    print(f"shared chr-test rows: {len(y):,} (prevalence {y.mean():.4f})")

    x = one_hot(test["sequence"].tolist())
    preds_dir = RESULTS / "preds"
    preds_dir.mkdir(exist_ok=True)
    wdir = RESULTS / "weights"
    wdir.mkdir(exist_ok=True)

    summary: dict[str, dict] = {}
    rows: list[dict] = []

    # ---- torch models: inference only --------------------------------------
    for name, cls in [("cnn", CNN1D), ("transformer", TinyTransformer)]:
        model = cls()
        model.load_state_dict(torch.load(wdir / f"{name}_random.pt",
                                         map_location="cpu"))
        model.eval()
        prob = predict(model, x, y)
        m = classification_metrics(y, prob)
        summary[name] = m
        rows.append({"model": {"cnn": "1D CNN", "transformer": "Transformer"}[name],
                     "protocol": PROTOCOL_LABEL, "AUROC": round(m["auroc"], 4),
                     "AUPRC": round(m["auprc"], 4), "MCC": round(m["mcc"], 4),
                     "F1": round(m["f1"], 4), "n_test": len(y)})
        out = meta.copy()
        out.insert(1, "y_prob", prob.round(6))
        out.to_csv(preds_dir / f"{name}_random_on_chr.csv", index=False)
        print(f"[{name}] random-train on chr-test: "
              f"AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} MCC={m['mcc']:.4f}")

    # ---- RF: retrain with the identical recipe, dump for reuse --------------
    train = df[df["split_random"] == "train"]
    # replicate run_protocol's capping EXACTLY: a fresh rng per protocol call and
    # ONE draw per label group inside the list comprehension.
    rng = np.random.default_rng(SEED)
    if args.max_per_class and len(train) > 2 * args.max_per_class:
        train = pd.concat([
            g.sample(n=args.max_per_class, random_state=int(rng.integers(1 << 31)))
            for _, g in train.groupby("label")
        ])
    vec = CountVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True,
                          dtype=np.float32)
    x_train = vec.fit_transform(train["sequence"].tolist()).toarray()
    x_test_f = vec.transform(test["sequence"].tolist()).toarray()
    rf = RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED)
    print(f"[rf] retraining on {x_train.shape[0]:,} x {x_train.shape[1]:,} ...")
    rf.fit(x_train, train["label"].to_numpy())
    save_rf_artifact(wdir / "rf_random.joblib", rf, vec, {
        "protocol": "random", "max_per_class": args.max_per_class,
        "n_train": int(x_train.shape[0]), "seed": SEED,
        "retrained_by": "shared_test_eval",
    })

    # sanity check: the retrained model must reproduce the original rf_random preds
    orig = pd.read_csv(RESULTS / "preds" / "rf_random.csv")
    rand_test = df[df["split_random"] == "test"]
    if len(rand_test) == len(orig):
        x_rt = vec.transform(rand_test["sequence"].tolist()).toarray()
        rep = rf.predict_proba(x_rt)[:, 1]
        max_diff = float(np.max(np.abs(rep - orig["y_prob"].to_numpy())))
        print(f"[rf] reproduction check vs original rf_random.csv: "
              f"max |dprob| = {max_diff:.2e}")
        summary["rf_reproduction_max_abs_diff"] = max_diff

    prob = rf.predict_proba(x_test_f)[:, 1]
    m = classification_metrics(y, prob)
    summary["rf"] = m
    rows.append({"model": "Random Forest", "protocol": PROTOCOL_LABEL,
                 **{k: round(v, 4) for k, v in m.items()}, "n_test": len(y)})
    out = meta.copy()
    out.insert(1, "y_prob", prob.round(6))
    out.to_csv(preds_dir / "rf_random_on_chr.csv", index=False)
    print(f"[rf] random-train on chr-test: "
          f"AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} MCC={m['mcc']:.4f}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "shared_test_metrics.json").write_text(json.dumps(summary, indent=2))
    upsert_table_rows(rows)
    print("saved -> results/shared_test_metrics.json, preds/*_random_on_chr.csv, "
          "comparison_table.csv updated")


if __name__ == "__main__":
    main()
