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
   peak at all: models that fail to generalize do not attend to the causal site.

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

## Dataset

- **Labels:** [NCBI ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) `variant_summary.txt.gz`
  (9.36M records), GRCh38 SNVs on chr1–22/X only, strict
  `Pathogenic / Likely pathogenic` vs `Benign / Likely benign`. VUS, conflicting
  classifications, and drug-response records are excluded.
- **Input:** ±100 bp sequence context (201 bp windows) from the UCSC hg38 reference genome.
- **QC funnel:** 9,355,006 raw → 4,292,184 GRCh38 SNVs → 4,286,146 chr1–22/X →
  1,542,367 strict labels → reference-base verification (8 build/coordinate mismatches
  dropped) → **1,542,357 records** (198,159 pathogenic / 1,344,198 benign).
- **De-duplication:** exact-duplicate windows and label conflicts removed (136,605 dropped).

## Anti-leakage protocol

1. **Chromosome-held-out split** — test = chr7 & chr17, never seen in training;
   validation (10%, for early stopping) drawn from the remaining chromosomes.
2. **Deduplication** before splitting (identical windows; conflicting labels dropped).
3. **Leakage quantification** — every model is additionally trained/evaluated on a naive
   stratified random split with identical hyperparameters; the reported gap is the leakage.
4. Train sets are capped at 30k/class (seeded) for CPU budget; validation/test untouched.

## Models

| Model | Input | Params | Role |
|---|---|---|---|
| Random Forest (400 trees) | k-mer counts k = 3–5 (vectorizer fit on train only) | — | Classical baseline |
| 1D CNN (4×Conv + global max-pool) | one-hot sequence (A/C/G/T; N → zeros) | ~90k | Local motif extraction |
| Transformer (2 layers, d=96, 4 heads, learned positions) | one-hot sequence | ~180k | Long-range dependencies |

Trained on a **CPU-only laptop** (i5-13420H, 8 cores, 16 GB RAM — no GPU):
weighted BCE loss for class imbalance, AdamW, early stopping on validation AUROC
(patience 3, max 15 epochs), fixed seeds throughout.

## Interpretability (`src/interpret.py`)

- **In-silico mutagenesis:** every position mutated to every alternative base;
  |Δlogit| aggregated per offset (500 stratified test samples per class).
- **Saliency:** mean |gradient × input| per position.
- **RF k-mer importance:** top 25 sequence words of the classical baseline.

## Limitations (honest ones)

- The Transformer hit the 15-epoch cap while still improving — its ceiling is higher
  (left as future work, not claimed here).
- De-duplication removes exact duplicates only; near-duplicate homology across
  chromosomes (segmental duplications) is not clustered out.
- ClinVar labels inherit curator noise; strict label filtering mitigates but does not
  eliminate it.
- No gene/exon/splice annotations are used — deliberately: the question is what raw
  sequence alone supports, and how evaluation protocol changes the answer.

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
