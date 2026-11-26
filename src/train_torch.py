"""
Phase 3b — 1D CNN and small Transformer on one-hot sequences (CPU, PyTorch).

Trains one (model, split-protocol) pair per invocation and appends metrics:
    results/torch_metrics.json
    results/preds/{model}_{tag}.csv      (test predictions)
    results/weights/{model}_{tag}.pt     (best state dict by val AUROC)

Usage:
    python src/train_torch.py --model cnn --split chr
    python src/train_torch.py --model transformer --split random
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from common import RESULTS, SEED, classification_metrics, load_splits, seed_everything

BASE_IDX = {ord("A"): 0, ord("C"): 1, ord("G"): 2, ord("T"): 3}


# ---------------------------------------------------------------- data
def one_hot(seqs: list[str]) -> np.ndarray:
    """(N, L, 4) float32 one-hot; N and any non-ACGT become all-zero vectors."""
    L = len(seqs[0])
    arr = np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), L)
    x = np.zeros((len(seqs), L, 4), dtype=np.float32)
    for b, ch in [(0, "A"), (1, "C"), (2, "G"), (3, "T")]:
        x[:, :, b] = arr == ord(ch)
    return x


def prep(df, split_col: str, max_per_class: int):
    train = df[df[split_col] == "train"]
    val = df[df[split_col] == "val"]
    test = df[df[split_col] == "test"]

    rng = np.random.default_rng(SEED)
    if max_per_class and len(train) > 2 * max_per_class:
        train = pd_concat_balanced(train, max_per_class, rng)

    out = []
    for sub in (train, val, test):
        y = sub["label"].to_numpy(dtype=np.float32)
        x = one_hot(sub["sequence"].tolist())
        out.append((x, y))
    return out  # (x_train, y_train), (x_val, y_val), (x_test, y_test)


def pd_concat_balanced(train, max_per_class, rng):
    import pandas as pd

    return pd.concat([
        g.sample(n=max_per_class, random_state=int(rng.integers(1 << 31)))
        for _, g in train.groupby("label")
    ])


# ---------------------------------------------------------------- models
class CNN1D(nn.Module):
    """4-layer 1D CNN (~90k params) for local motif extraction."""

    def __init__(self, length: int = 201):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, 32, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(64, 1),
        )

    def forward(self, x):          # x: (B, 4, L) -> (B, 1)
        return self.net(x)


class TinyTransformer(nn.Module):
    """2-layer Transformer encoder, d_model 96, 4 heads (~180k params)."""

    def __init__(self, length: int = 201, d_model: int = 96, nhead: int = 4,
                 layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(4, d_model)
        self.pos = nn.Parameter(torch.zeros(length, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):          # x: (B, 4, L) -> (B, 1)
        h = self.proj(x.transpose(1, 2)) + self.pos[None, :, :]  # (B, L, d)
        h = self.encoder(h)
        return self.head(h.mean(dim=1))


# ---------------------------------------------------------------- training
def iterate(x, y, batch_size, shuffle, rng=None):
    idx = np.arange(len(y))
    if shuffle:
        rng.shuffle(idx)
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        xb = torch.from_numpy(x[b]).transpose(1, 2).contiguous()  # (B,4,L)
        yield xb, torch.from_numpy(y[b])


@torch.no_grad()
def predict(model, x, y, batch_size=1024):
    model.eval()
    probs = []
    for s in range(0, len(y), batch_size):
        xb = torch.from_numpy(x[s:s + batch_size]).transpose(1, 2)
        probs.append(torch.sigmoid(model(xb).squeeze(-1)).numpy())
    return np.concatenate(probs)


def run(model_name: str, split_tag: str, df, args) -> dict:
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = prep(df, f"split_{split_tag}",
                                                    args.max_per_class)
    model = CNN1D() if model_name == "cnn" else TinyTransformer()
    n_pos, n_neg = float(y_tr.sum()), float((y_tr == 0).sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)

    sched = None
    if getattr(args, "schedule", "none") == "cosine_warmup":
        import math

        warmup = 2  # epochs

        def lr_lambda(done: int) -> float:
            if done < warmup:
                return (done + 1) / warmup
            progress = (done - warmup) / max(1, args.epochs - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_auc, best_state, bad = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for xb, yb in iterate(x_tr, y_tr, args.batch_size, shuffle=True, rng=rng):
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(yb)
        val_prob = predict(model, x_va, y_va)
        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(y_va, val_prob)
        print(f"  epoch {epoch:>2}: loss={running/len(y_tr):.4f} "
              f"val_auroc={val_auc:.4f} ({time.time()-t0:.0f}s)")
        if val_auc > best_auc:
            best_auc, bad = val_auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stopping (patience {args.patience})")
                break
        if sched is not None:
            sched.step()

    model.load_state_dict(best_state)
    val_prob = predict(model, x_va, y_va)
    test_prob = predict(model, x_te, y_te)  # computed once, reused below
    out = {"n_train": int(len(y_tr)), "best_val_auroc": best_auc,
           "val": classification_metrics(y_va, val_prob),
           "test": classification_metrics(y_te, test_prob)}

    RESULTS.joinpath("preds").mkdir(exist_ok=True)
    RESULTS.joinpath("weights").mkdir(exist_ok=True)
    np.savetxt(RESULTS / "preds" / f"{model_name}_{split_tag}.csv",
               np.column_stack([y_te, test_prob]),
               delimiter=",", header="y_true,y_prob", comments="", fmt="%.6f")
    torch.save(best_state, RESULTS / "weights" / f"{model_name}_{split_tag}.pt")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transformer"], required=True)
    ap.add_argument("--split", choices=["chr", "random"], required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-per-class", type=int, default=30000)
    ap.add_argument("--schedule", choices=["none", "cosine_warmup"], default="none",
                    help="optional per-epoch LR schedule (implemented but NOT used "
                         "for any reported run)")
    args = ap.parse_args()

    seed_everything()
    df = load_splits()
    print(f"[{args.model}] protocol: {args.split}")
    metrics = run(args.model, args.split, df, args)
    print(f"  test:", json.dumps(metrics["test"], indent=2))

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "torch_metrics.json"
    all_metrics = json.loads(path.read_text()) if path.exists() else {}
    all_metrics.setdefault(args.model, {})[args.split] = metrics
    path.write_text(json.dumps(all_metrics, indent=2))
    print("saved -> results/torch_metrics.json")


if __name__ == "__main__":
    main()
