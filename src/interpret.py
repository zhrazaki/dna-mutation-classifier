"""
Phase 5 — Interpretability: where does the model look?

Two complementary analyses on the honest (chromosome-held-out) models:

1. In-silico mutagenesis (ISM): for each position j and each alternative base b,
   replace position j with b and measure the change in the pathogenicity logit.
   Aggregated |delta| by position gives a "where does the model look" profile.
   (Caveat: model sensitivity to an input position is NOT evidence of biological
   causality — see README Limitations.)

2. Saliency (gradient x input): per-position gradient magnitude, averaged over samples.

3. Random Forest k-mer feature importance:
   which sequence words drive the classical baseline (top 25 shown).
   A small RF (100 trees) is retrained here from train_rf helpers.

Writes (per model, suffixed filenames):
    results/figures/ism_profile_{model}.png
    results/figures/saliency_profile_{model}.png
    results/figures/rf_top_features.png
    results/interpretability.json   (schema: {"cnn": {...}, "transformer": {...},
                                     "rf_top_kmers": {...}})

Usage:
    python src/interpret.py [--model cnn|transformer] [--n-samples 500]
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from common import RESULTS, SEED, load_splits, seed_everything
from train_torch import CNN1D, TinyTransformer, one_hot

FLANK = 100


def load_model(name: str):
    if name == "cnn":
        model = CNN1D()
    else:
        model = TinyTransformer()
    model.load_state_dict(torch.load(RESULTS / "weights" / f"{name}_chr.pt",
                                     map_location="cpu"))
    model.eval()
    return model


@torch.no_grad()
def ism_profile(model: CNN1D, x: torch.Tensor) -> np.ndarray:
    """Mean |delta logit| per position across samples and alternative bases."""
    n, L, _ = x.shape
    base_logit = model(x.transpose(1, 2)).squeeze(-1)              # (N,)
    acc = np.zeros(L, dtype=np.float64)
    for j in range(L):
        for b in range(4):
            orig = x[:, j, b] == 1
            x_mut = x.clone()
            x_mut[:, j, :] = 0
            x_mut[:, j, b] = 1
            mut = model(x_mut.transpose(1, 2)).squeeze(-1)
            delta = (mut - base_logit).abs()
            delta[orig] = 0.0  # replacing a base with itself is a no-op
            acc[j] += float(delta.sum())
    return acc / (n * 3)


def saliency_profile(model: CNN1D, x: torch.Tensor) -> np.ndarray:
    """Mean |grad x input| per position."""
    x = x.clone().requires_grad_(True)
    logit = model(x.transpose(1, 2)).squeeze(-1)
    logit.sum().backward()
    grad_x_input = (x.grad * x).abs().sum(dim=2)                   # (N, L)
    return grad_x_input.detach().numpy().mean(axis=0)


def rf_top_features(n_top: int = 25) -> tuple[list[str], list[float]]:
    """Retrain a light RF (100 trees) on the honest split and rank k-mer features."""
    from sklearn.feature_extraction.text import CountVectorizer

    df = load_splits()
    train = df[df["split_chr"] == "train"]
    rng = np.random.default_rng(SEED)
    if len(train) > 60000:
        train = pd_sample_balanced(train, 30000, rng)
    vec = CountVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=True,
                          dtype=np.float32)
    x_train = vec.fit_transform(train["sequence"].tolist())
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED)
    rf.fit(x_train, train["label"].to_numpy())
    names = vec.get_feature_names_out()
    order = np.argsort(rf.feature_importances_)[::-1][:n_top]
    kmers = [f"{names[i]} (k={len(names[i])})" for i in order]
    return kmers, [float(rf.feature_importances_[i]) for i in order]


def pd_sample_balanced(train, max_per_class, rng):
    import pandas as pd

    return pd.concat([
        g.sample(n=max_per_class, random_state=int(rng.integers(1 << 31)))
        for _, g in train.groupby("label")
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transformer"], default="cnn")
    ap.add_argument("--n-samples", type=int, default=500)
    args = ap.parse_args()

    seed_everything()
    figdir = RESULTS / "figures"
    figdir.mkdir(exist_ok=True)

    # ---- model analyses on a stratified sample of the honest test set -------
    df = load_splits()
    test = df[df["split_chr"] == "test"]
    sub = (test.groupby("label", sort=False)
           .sample(n=args.n_samples // 2, random_state=SEED))
    x = torch.from_numpy(one_hot(sub["sequence"].tolist()))
    model = load_model(args.model)

    offsets = np.arange(-FLANK, FLANK + 1)
    ism = ism_profile(model, x)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(offsets, ism, lw=1.5)
    ax.axvline(0, color="crimson", ls="--", lw=1, label="variant position")
    ax.set_xlabel("offset relative to variant (bp)")
    ax.set_ylabel("mean |delta-logit| (in-silico mutagenesis)")
    ax.set_title(f"{args.model}: positions that change the pathogenicity logit")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / f"ism_profile_{args.model}.png", dpi=150)

    sal = saliency_profile(model, x)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(offsets, sal, lw=1.5, color="darkorange")
    ax.axvline(0, color="crimson", ls="--", lw=1)
    ax.set_xlabel("offset relative to variant (bp)")
    ax.set_ylabel("mean |gradient x input|")
    ax.set_title(f"{args.model} saliency profile")
    fig.tight_layout()
    fig.savefig(figdir / f"saliency_profile_{args.model}.png", dpi=150)

    entry = {
        "ism_peak_offset": int(offsets[np.argmax(ism)]),
        "ism_mean_abs_delta_center": float(ism[FLANK]),
        "ism_mean_abs_delta_flank": float(ism[np.abs(offsets) >= 50].mean()),
    }
    path = RESULTS / "interpretability.json"
    interp = json.loads(path.read_text()) if path.exists() else {}
    interp[args.model] = entry
    path.write_text(json.dumps(interp, indent=2))
    print(f"[{args.model}] ISM peak at offset {offsets[np.argmax(ism)]} bp "
          f"(center |delta-logit|={ism[FLANK]:.3f} "
          f"vs flank {entry['ism_mean_abs_delta_flank']:.3f})")

    # ---- RF k-mer feature importance ----------------------------------------
    print("retraining light RF (100 trees) for feature importance ...")
    kmers, importances = rf_top_features(25)
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.barh(range(len(kmers))[::-1], importances)
    ax.set_yticks(range(len(kmers))[::-1], kmers, fontsize=8)
    ax.set_xlabel("RF feature importance")
    ax.set_title("Top 25 k-mer features (Random Forest)")
    fig.tight_layout()
    fig.savefig(figdir / "rf_top_features.png", dpi=150)

    interp = json.loads((RESULTS / "interpretability.json").read_text())
    interp["rf_top_kmers"] = dict(zip(kmers, importances))
    (RESULTS / "interpretability.json").write_text(json.dumps(interp, indent=2))
    print("saved -> results/interpretability.json + figures/")


if __name__ == "__main__":
    main()
