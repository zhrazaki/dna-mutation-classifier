# Dataset and reproduction guide

End-to-end reproduction on a CPU-only machine (verified on: Intel i5-13420H,
8 cores / 12 threads, 16 GB RAM, Python 3.14, torch 2.15.0+cpu).

## 0. Environment

```bash
uv venv .venv --python 3.14
uv pip install -p .venv -r requirements.txt
.venv\Scripts\python -m pytest tests -q   # optional: unit tests (34 tests)
```

## 1. Data download (~1.4 GB)

See [data/README.md](../data/README.md). Exact sources:

| File | Source | Size |
|---|---|---|
| `variant_summary.txt.gz` | https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz (2026-11-23) | 437 MB |
| `hg38.fa.gz` | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz | 938 MB |

Expected directory layout: see [data/README.md](../data/README.md).

## 2. Dataset build (~6 min)

```bash
.venv\Scripts\python src\build_dataset.py     # dataset.csv + dataset_stats.json
.venv\Scripts\python src\build_splits.py      # splits.csv (split_chr / split_random / split_gene)
```

Determinism: identical inputs → byte-identical `dataset.csv` and `splits.csv`
(verified by MD5 across two independent builds).

## 3. Model training

| Command | Wall time (this machine) |
|---|---|
| `.venv\Scripts\python src\train_rf.py` | ~10 min (both protocols) |
| `.venv\Scripts\python src\train_torch.py --model cnn --split chr` | ~25 min |
| `.venv\Scripts\python src\train_torch.py --model cnn --split random` | ~25 min |
| `.venv\Scripts\python src\train_torch.py --model transformer --split chr` | ~14 h (15 epochs × ~55 min) |
| `.venv\Scripts\python src\train_torch.py --model transformer --split random` | ~13 h |

Optional (audit Phase 4.2, RF only, ~2 h): `python src/train_loco.py --model rf`.

## 4. Evaluation and reports

```bash
.venv\Scripts\python src\evaluate.py                # cluster-block bootstrap CIs, ROC/PR/leakage figures
.venv\Scripts\python src\shared_test_eval.py        # naive-split models on the shared chr rows
.venv\Scripts\python src\baselines.py               # GC-only LR + k-mer LR controls
.venv\Scripts\python src\stratified_analysis.py     # AUROC by chromosome / GC quartile / gene
.venv\Scripts\python src\threshold_calibration.py   # val-tuned thresholds, ECE, ranking metrics
.venv\Scripts\python src\calibrate_probs.py         # Platt / isotonic calibration (val-only fit)
.venv\Scripts\python src\leakage_audit.py           # 200 bp proximity audit
.venv\Scripts\python src\gene_split_eval.py         # gene-held-out baselines
.venv\Scripts\python src\interpret.py --model cnn          # ISM + saliency
.venv\Scripts\python src\interpret.py --model transformer
```

Total evaluation chain: ~50-60 min (CPU). Model weights live in `results/weights/`
(torch `.pt` files are committed; RF `.joblib` artifacts are rebuilt by training).

## 5. Notebook

`notebooks/results_summary.ipynb` is executed in place after the evaluation chain so
all outputs are embedded and render statically on GitHub:

```bash
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\results_summary.ipynb
```

It is read-only over `results/` and depends on no other data.

## 6. What is NOT reproducible from this repository alone

- The exact ClinVar release changes over time; re-running the build with a newer
  export can shift counts by a small amount. Statistics quoted in the README refer to
  the 2026-11-23 release.
- Bit-exact torch training reproducibility is only claimed on the same hardware /
  library versions; seeds are fixed but CPU floating-point scheduling is not
  bit-guaranteed across machines.
