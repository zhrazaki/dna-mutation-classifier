# dna-mutation-classifier

**Pathogenicity prediction of germline SNVs from raw sequence context — a leakage-aware benchmark of Random Forest, 1D-CNN, and Transformer models on CPU.**

Given only ±100 bp of genomic sequence around a variant, we classify ClinVar germline
single-nucleotide variants as **Pathogenic** vs **Benign**, and compare three model
families under an evaluation protocol designed to *prevent and quantify* data leakage.

## Key findings

1. **Random splits inflate performance — and the inflation is model-dependent.**
   Under a naive random 80/10/10 split the Random Forest gains **+0.10 AUROC**
   (0.546 → 0.645) purely from homology leakage; the same model on chromosomes it
   never saw is near chance. A leakage-aware evaluation is not optional detail —
   it changes the conclusion.
2. **Architecture determines whether sequence alone generalizes.**
   A small 2-layer Transformer reaches **AUROC 0.822 on held-out chromosomes**
   (chr7 + chr17) from raw ±100 bp sequence — vs 0.55–0.57 for k-mer RF and a 1D-CNN.
   It shows **no leakage gap** (random split: 0.819): it learns sequence grammar that
   transfers across chromosomes rather than memorizing gene-context signatures.
3. **Strong models attend to the causal position.**
   In-silico mutagenesis puts the Transformer's |Δlogit| peak exactly at the variant
   (offset 0: **0.999** vs 0.046 flank — 22× enrichment). The weak CNN shows no center
   peak at all (center 0.011 < flank 0.060): models that fail to generalize do not
   attend to the causal site.

## Results

All metrics on the respective held-out test sets; 95% CIs from 1000 bootstrap resamples.

| Model | Protocol | AUROC [95% CI] | AUPRC | MCC | F1 |
|---|---|---|---|---|---|
| Random Forest | chromosome-held-out | 0.546 [0.542–0.551] | 0.135 | 0.031 | 0.194 |
| Random Forest | random (naive) | 0.645 [0.640–0.650] | 0.252 | 0.140 | 0.270 |
| 1D CNN | chromosome-held-out | 0.574 [0.570–0.578] | 0.148 | 0.063 | 0.225 |
| 1D CNN | random (naive) | 0.585 [0.580–0.589] | 0.153 | 0.077 | 0.233 |
| **Transformer** | **chromosome-held-out** | **0.822 [0.818–0.825]** | **0.437** | **0.333** | **0.400** |
| Transformer | random (naive) | 0.819 [0.816–0.822] | 0.439 | 0.346 | 0.421 |

Figures: `results/figures/` — `roc_curves.png`, `pr_curves.png`, `leakage_gap.png`,
`ism_profile_transformer.png`, `ism_profile_cnn.png`, `rf_top_features.png`.

## Methods

### Data

- **Source:** NCBI ClinVar `variant_summary.txt.gz` (tab-delimited aggregate germline
  classification export), downloaded **2026-11-23** (437 MB; 9,355,006 records).
- **Reference:** UCSC hg38 (`hg38.fa.gz`, downloaded 2026-11-23), accessed with `pyfaidx`.
- **Filters (in order):** GRCh38 assembly · `single nucleotide variant` · Start = Stop ·
  reference/alternate alleles in {A,C,G,T} (from the VCF columns) · chr1–22 & chrX ·
  strict labels (`Pathogenic`, `Likely pathogenic` → 1; `Benign`, `Likely benign` → 0;
  anything else — VUS, conflicting, drug response, risk factor — dropped) ·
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
- Metrics: AUROC, AUPRC, MCC and F1 at the 0.5 threshold; 95% CIs by bootstrap
  resampling (1,000 draws) of each test set.

### Hardware & runtime

CPU-only: Intel i5-13420H (8 cores / 12 threads), 16 GB RAM, torch 2.15.0+cpu.
Random Forest ≈ minutes; CNN ≈ 2 min/epoch; Transformer ≈ 55 min/epoch
(≈ 14 h for the full 15-epoch chromosome run). No GPU was used anywhere.

## Anti-leakage protocol

1. **Chromosome-held-out split** — test = chr7 & chr17, never seen in training.
2. **Deduplication** before splitting (identical windows; conflicting labels dropped).
3. **Leakage quantification** — every model is additionally trained/evaluated on a naive
   stratified random split with identical hyperparameters; the reported gap is the leakage.
4. Vectorizer/vocabularies are fit on training data only; no test statistics leak into
   preprocessing.

## Interpretability (`src/interpret.py`)

- **In-silico mutagenesis:** each of the 201 positions mutated to each of the 3
  alternative bases (the original base is skipped), 500 stratified test samples
  (250 per class); the per-offset mean |Δlogit| profile is reported.
- **Saliency:** mean |gradient × input| per position.
- **RF k-mer importance:** 100-tree Random Forest refit on the same training data;
  top 25 k-mers by impurity importance.

## Limitations (honest ones)

- The Transformer hit the 15-epoch cap while still improving — its ceiling is higher
  (left as future work, not claimed here).
- De-duplication removes exact duplicates only; near-duplicate homology across
  chromosomes (segmental duplications) is not clustered out.
- ClinVar labels inherit curator noise; strict label filtering mitigates but does not
  eliminate it.
- No gene/exon/splice annotations are used — deliberately: the question is what raw
  sequence alone supports, and how evaluation protocol changes the answer.
- Single seed for splits; no repeated-split variance is reported.

## Repo layout

```
data/raw           raw ClinVar download             [not committed]
data/external      reference genome (hg38)          [not committed]
data/processed     built dataset + split tables     [not committed]
src/               one script per phase
results/           metrics, comparison table, predictions, model weights
results/figures/   plots
```

## Reproduce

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

# Phase 5: interpretability
.venv\Scripts\python src\interpret.py --model cnn
.venv\Scripts\python src\interpret.py --model transformer
```

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the phase-by-phase process log.
