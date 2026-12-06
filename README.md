# DNA Mutation Classifier — Leakage-Aware Pathogenicity Prediction from Raw Sequence

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15_CPU-8B5CF6?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Data](https://img.shields.io/badge/Data-ClinVar%20·%20hg38-6D28D9?style=flat-square)](https://www.ncbi.nlm.nih.gov/clinvar/)
[![License](https://img.shields.io/badge/License-MIT-4F46E5?style=flat-square)](LICENSE)

**A leakage-aware benchmark of Random Forest, 1D-CNN, and Transformer models on CPU —
classifying ClinVar variant *loci* as Pathogenic vs Benign from raw ±100 bp sequence
context, with the train/test split protocol treated as the main experimental variable.**

Given only ±100 bp of reference-genome sequence around a variant locus, we classify
ClinVar germline variant loci as **Pathogenic** vs **Benign**, and compare three model
families under an evaluation protocol designed to *prevent and quantify* data leakage.
Design caveat, stated up front: the input is the **reference** sequence — the model sees
*where* a variant sits, not *what* it changes — so this is a locus/context-level
classifier, **not** a variant-effect predictor and **not** a clinically validated tool.

> 📓 **Visual companion:** [`notebooks/results_summary.ipynb`](notebooks/results_summary.ipynb) —
> an executed, chart-driven summary of every result in this README.

---

## 🏆 What This Project Achieved

### 1. It proved that naive splits inflate performance — and that the inflation is model-dependent

With a naive random 80/10/10 split the Random Forest reports **+0.10 AUROC**
(0.546 → 0.645) over its honest chromosome-held-out score. Evaluated on the *same*
chr7+chr17 rows, the naive-split RF scores **0.720 vs 0.546 (+0.174)** — the gap
persists purely from the training set containing the test chromosomes and their
near-duplicates. A linear model on the *same* k-mer features shows only a +0.02 gap:
the RF's inflation requires tree capacity to memorize, not just leakage exposure.

![Leakage gap](results/figures/leakage_gap.png)

### 2. It showed that architecture — not just data — decides whether raw sequence generalizes

A small 2-layer Transformer (243K parameters) reaches **AUROC 0.822 on held-out
chromosomes** (chr7 + chr17) from raw ±100 bp sequence — vs 0.55–0.57 for k-mer RF
and a 1D-CNN. It shows **no leakage gap** on the shared test set (naive-split model:
0.826): the patterns it uses transfer across chromosomes. A GC-only logistic
regression is near chance (0.526–0.534), arguing against a pure GC/gene-context
artifact.

![ROC curves](results/figures/roc_curves.png)

### 3. It demonstrated that strong models attend to the causal position

In-silico mutagenesis puts the Transformer's |Δlogit| peak exactly at the variant
(offset 0: **0.999** vs 0.046 flank — **22× enrichment**). The weak CNN shows no
center peak at all (center 0.011 < flank 0.060): models that fail to generalize do
not attend to the causal site.

| Transformer (generalizes) | CNN (does not) |
|---|---|
| ![Transformer ISM](results/figures/ism_profile_transformer.png) | ![CNN ISM](results/figures/ism_profile_cnn.png) |

---

## 📊 Results

All metrics on the respective held-out test sets; **95% CIs from a 500-replicate
cluster-block bootstrap (1 Mb genomic blocks)** — rows inside a block are spatially
correlated, so blocks are the resampling unit. A row-wise bootstrap exists as an
optional secondary reference (`evaluate.py --rowwise`, off by default) and is therefore
**not** present in the current `final_metrics.json`.
`prevalence` = pathogenic fraction of that test set (needed to read AUPRC).
`random-train / chr-test` rows evaluate the naive-split-trained model on the *same*
chr7+chr17 rows the honest model uses — the apples-to-apples leakage comparison.

| Model | Protocol | AUROC [95% CI] | AUPRC | MCC@0.5 | F1@0.5 | prev. | p@top-1% | rec@p≤0.5 |
|---|---|---|---|---|---|---|---|---|
| Random Forest | chromosome-held-out | 0.546 [0.542-0.551] | 0.135 | 0.031 | 0.194 | 0.122 | 0.124 | 0.000 |
| Random Forest | random (naive) | 0.645 [0.640-0.650] | 0.252 | 0.140 | 0.270 | 0.120 | 0.532 | 0.081 |
| Random Forest | random-train / chr-test | **0.720** | 0.385 | 0.211 | 0.317 | 0.122 | 0.743 | 0.337 |
| 1D CNN | chromosome-held-out | 0.574 [0.570-0.578] | 0.148 | 0.063 | 0.225 | 0.122 | 0.170 | 0.000 |
| 1D CNN | random (naive) | 0.585 [0.580-0.589] | 0.153 | 0.082 | 0.233 | 0.120 | 0.213 | 0.000 |
| 1D CNN | random-train / chr-test | 0.586 | 0.155 | 0.077 | 0.235 | 0.122 | 0.210 | 0.000 |
| **Transformer** | **chromosome-held-out** | **0.822 [0.818-0.825]** | **0.437** | **0.333** | **0.400** | 0.122 | **0.737** | 0.363 |
| Transformer | random (naive) | 0.819 [0.816-0.822] | 0.439 | 0.346 | 0.421 | 0.120 | 0.772 | 0.365 |
| Transformer | random-train / chr-test | 0.826 | 0.453 | 0.362 | 0.435 | 0.122 | 0.794 | 0.387 |
| GC-only LR | chromosome-held-out | 0.526 | 0.129 | 0+ | 0+ | 0.122 | 0.082 | 0.000 |
| GC-only LR | random (naive) | 0.534 | 0.127 | 0+ | 0+ | 0.120 | 0.080 | 0.000 |
| k-mer LR | chromosome-held-out | 0.556 | 0.142 | 0.050+ | 0.220+ | 0.122 | 0.166 | 0.000 |
| k-mer LR | random (naive) | 0.573 | 0.149 | 0.066+ | 0.227+ | 0.120 | 0.196 | 0.000 |

+ LR probabilities are prevalence-calibrated, so MCC/F1 at the 0.5 threshold are ≈0;
AUROC is the comparable column for these controls.

![Precision-recall curves](results/figures/pr_curves.png)

**Thresholds tuned on validation (max-MCC).** The 0.5 threshold is the wrong operating
point for a 12%-prevalence problem. With validation-tuned thresholds: Transformer chr
t*=0.776 → test MCC 0.374, F1 0.455 (vs 0.333/0.400 at 0.5); RF random t*=0.598 → MCC
0.204. The RF chromosome model has *no* useful threshold (MCC@t* ≈ 0) — consistent with
its near-chance AUROC. Full numbers: `results/threshold_metrics.json`.

**Calibration.** Transformer_chr probabilities are strongly over-confident (10-bin
ECE = 0.289) — expected from the class-weighted loss on a balanced training subsample
vs 12% test prevalence. Ranking metrics are unaffected; use the val-tuned threshold
for decisions. Random Forest probabilities are severely miscalibrated (ECE 0.346)
and Platt scaling repairs them to ECE 0.019.

![Calibration](results/figures/calibration_transformer.png)

**Stratified performance.** The Transformer is consistent across the two test
chromosomes (chr7 0.820 / chr17 0.823) and improves on GC-higher windows
(Q1 0.804 → Q4 0.862), but varies widely across genes: 0.74–0.88 for nine of the
top-10 most frequent genes, yet 0.53 (chance) for MET (n=1,546). Per-gene
heterogeneity is large and worth investigating before clinical reading of the AUROC.

## 🧪 Methods

### Data

- **Source:** NCBI ClinVar `variant_summary.txt.gz` (tab-delimited aggregate germline
  classification export), downloaded **2026-11-23** (437 MB; 9,355,006 records).
- **Reference:** UCSC hg38 (`hg38.fa.gz`, downloaded 2026-11-23), accessed with `pyfaidx`.
- **Filters (in order):** GRCh38 assembly → `single nucleotide variant` → Start = Stop →
  reference/alternate alleles in {A,C,G,T} (from the VCF columns) → chr1-22 & chrX →
  strict labels (`Pathogenic`, `Likely pathogenic` → 1; `Benign`, `Likely benign` → 0;
  anything else — VUS, conflicting, drug response, risk factor — dropped) →
  one row per (chrom, pos, ref, alt); positions carrying both labels dropped entirely.
- **Reference-base QC:** the genome base at each variant position must equal the
  ClinVar reference allele — 8 build/coordinate mismatches found and dropped.
- **Windows:** ±100 bp around the variant (201 bp); windows with >10% `N` dropped;
  edge windows padded with `N`.
- **Final dataset:** 1,542,357 SNVs (198,159 pathogenic / 1,344,198 benign) →
  `data/processed/dataset.csv`.

### Splits

| Split | train | val | test |
|---|---|---|---|
| **chromosome-held-out** (`split_chr`) | 135,101 P + 994,793 B | 15,011 P + 110,533 B | **chr7 + chr17**: 18,324 P + 131,990 B (150,314) |
| **random** (`split_random`, leakage experiment only) | 80% | 10% | 10% (140,576) |

Validation is stratified-sampled (10%) from the training chromosomes and used only for
early stopping / model selection. Exact-duplicate 201-bp windows are removed before
splitting (136,605 rows); windows with conflicting labels are dropped entirely.
All sampling uses seed 42. Training sets are then capped at 30,000 per class (seeded)
for CPU budget; validation and test sets are untouched.

### Features

- **Neural models:** one-hot encoding of the 201-bp window, 4 channels (A/C/G/T);
  `N` and any non-ACGT character → all-zero vector. Shape per sample: 4 × 201.
- **Random Forest:** character k-mer counts (k = 3, 4, 5) via `CountVectorizer`
  (analyzer=char), fit **on the training split only**; ~1,344 features, densified.

### Architectures

- **1D CNN — 77,025 parameters:** Conv1d(4→32, k7, pad3) + ReLU + MaxPool(2) →
  Conv1d(32→64, k5) + ReLU + MaxPool(2) → Conv1d(64→128, k5) + ReLU + MaxPool(2) →
  Conv1d(128→64, k3) + ReLU → global max-pool → Dropout(0.3) → Linear(64→1).
- **Transformer — 243,553 parameters:** Linear(4→96) projection + learned positional
  embedding (201×96) → 2 × TransformerEncoderLayer(d_model=96, nhead=4,
  dim_feedforward=384, dropout=0.1, batch_first=True) → mean-pool over positions →
  Linear(96→1).

### Training

- Loss: `BCEWithLogitsLoss` with `pos_weight = n_benign / n_pathogenic` (class imbalance).
- Optimizer: AdamW, lr 1e-3, weight decay 1e-4; batch size 256.
- Early stopping on validation AUROC, patience 3, max 15 epochs; the best-validation
  state dict is restored and evaluated once on the held-out test set.
- Every (model, split-protocol) pair is trained with the same recipe and seed 42.
- Metrics: AUROC, AUPRC, MCC and F1 at the 0.5 threshold; 95% CIs by a
  **cluster-block bootstrap** (resampling 1 Mb genomic blocks; 500 replicates). A
  row-wise bootstrap variant exists behind `evaluate.py --rowwise` (optional, off by
  default).

### Hardware & runtime

CPU-only: Intel i5-13420H (8 cores / 12 threads), 16 GB RAM, torch 2.15.0+cpu.
Random Forest ≈ minutes; CNN ≈ 2 min/epoch; Transformer ≈ 55 min/epoch
(≈ 14 h for the full 15-epoch chromosome run). No GPU was used anywhere.

---

## 🛡️ Anti-Leakage Protocol

1. **Chromosome-held-out split** — test = chr7 & chr17, never seen in training.
2. **Deduplication** before splitting (identical windows; conflicting labels dropped).
3. **Leakage quantification** — every model is additionally trained/evaluated on a naive
   stratified random split with identical hyperparameters; the reported gap is the leakage.
   On the *shared* chr7+chr17 test rows the naive-split RF scores 0.720 vs the honest
   0.546 (+0.174), and a residual-leakage audit (`src/leakage_audit.py`) shows **95.9%**
   of random-split test variants have a train variant within 200 bp on the same
   chromosome — vs **0.0%** for the chromosome-held-out split (asserted).
4. Vectorizer/vocabularies are fit on training data only; no test statistics leak into
   preprocessing.

---

## 🔎 Interpretability

- **In-silico mutagenesis:** each of the 201 positions mutated to each of the 3
  alternative bases (the original base is skipped), 500 stratified test samples
  (250 per class); the per-offset mean |Δlogit| profile is reported.
- **Saliency:** mean |gradient × input| per position.
- **RF k-mer importance:** 100-tree Random Forest refit on the same training data;
  top 25 k-mers by impurity importance.

![RF top features](results/figures/rf_top_features.png)

---

## ⚠️ Limitations (honest ones)

- The Transformer hit the 15-epoch cap while still improving — its ceiling is higher
  (left as future work, not claimed here).
- **Locus-level, not variant-effect-level.** Windows are the reference-genome sequence:
  the alternate allele is never encoded at the centre, so the models see *where* a
  variant sits, not *what* it changes. Same-position/different-alt alternatives are
  indistinguishable by design and end up de-duplicated (identical windows → conflicting
  labels dropped). Encoding the alt allele at the centre is the natural extension and
  would require retraining.
- **Not clinically validated.** This is a research benchmark on a public database;
  ClinVar labels inherit curator disagreement and **ascertainment bias** (well-studied
  genes and phenotypes are over-represented, and the class balance reflects ClinVar,
  not the genome). There is **no independent external validation** (e.g. no held-out
  disease cohort); classification metrics are not clinical utility.
- De-duplication removes exact duplicates only; near-duplicate homology across
  chromosomes (segmental duplications) is not clustered out.
- **Correlated test rows.** 96.8% of chr-test variants have another chr-test variant
  within 200 bp (see `results/leakage_audit.json`), so test rows are not independent;
  the cluster-block bootstrap accounts for spatial correlation but still quantifies
  ranking stability, not full population uncertainty.
- ClinVar labels inherit curator noise; strict label filtering mitigates but does not
  eliminate it.
- No gene/exon/splice annotations are used — deliberately: the question is what raw
  sequence alone supports, and how evaluation protocol changes the answer.
- Single seed for splits; no repeated-split variance is reported.
- Future work: a gene-held-out split column (`split_gene`, test = the 20 most frequent
  gene symbols) is already built in `splits.csv`; RF/LR gene-held-out numbers are in
  `results/gene_split/` (see `reports/final_scientific_audit.md`); neural models on the
  gene split remain untrained (compute).

---

## 📁 Repo Layout

```text
data/raw           raw ClinVar download             [not committed]
data/external      reference genome (hg38)          [not committed]
data/processed     built dataset + split tables     [not committed]
src/               one script per phase
results/           metrics, comparison table, predictions, model weights
results/figures/   plots
```

## 🔁 Reproduce

```bash
uv venv .venv --python 3.14
uv pip install -p .venv -r requirements.txt

# Phase 1: dataset (place variant_summary.txt.gz in data/raw and hg38.fa in data/external)
.venv\Scripts\python src\build_dataset.py

# Phase 2: splits
.venv\Scripts\python src\build_splits.py

# Phase 3: models
.venv\Scripts\python src\train_rf.py
.venv\Scripts\python src\train_torch.py --model cnn --split chr
.venv\Scripts\python src\train_torch.py --model cnn --split random
.venv\Scripts\python src\train_torch.py --model transformer --split chr
.venv\Scripts\python src\train_torch.py --model transformer --split random

# Phase 4: tables, CIs, figures
.venv\Scripts\python src\evaluate.py

# Extensions: shared-test-set comparison, GC/k-mer LR controls,
# stratified analysis, threshold tuning + calibration, residual-leakage audit
.venv\Scripts\python src\shared_test_eval.py
.venv\Scripts\python src\baselines.py
.venv\Scripts\python src\stratified_analysis.py
.venv\Scripts\python src\threshold_calibration.py
.venv\Scripts\python src\leakage_audit.py

# Phase 5: interpretability
.venv\Scripts\python src\interpret.py --model cnn
.venv\Scripts\python src\interpret.py --model transformer

# Tests
.venv\Scripts\python -m pytest tests -q
```

## 🗺️ Roadmap

See [ROADMAP.md](ROADMAP.md) for the phase-by-phase process log.
