# ROADMAP — dna-mutation-classifier

Status tracker. Checkboxes are updated as phases complete.

- [x] **Phase 0 — Environment & scaffolding**
  - [x] Project structure (`src/`, `notebooks/`, `data/`, `results/figures/`)
  - [x] Virtual environment (uv + Python 3.14, CPU-only torch)
  - [x] README / ROADMAP / .gitignore / requirements.txt
- [x] **Phase 1 — Data acquisition & dataset construction** (2026-11-23)
  - [x] Download ClinVar `variant_summary.txt.gz` (9.36M records)
  - [x] Download UCSC hg38 reference genome
  - [x] Filter: SNVs, GRCh38, strict Pathogenic/Benign labels → 1,542,367
  - [x] Reference-base QC (only 8 build/coordinate mismatches found and dropped)
  - [x] Extract ±100 bp sequence context (201 bp windows)
  - [x] Output: `data/processed/dataset.csv` (198,159 pathogenic / 1,344,198 benign)
- [x] **Phase 2 — Leakage-aware data module** (2026-11-24)
  - [x] Exact-duplicate sequence removal (136,605 dropped) + label-conflict removal
  - [x] Chromosome-held-out split (test: chr7 & chr17 → 18,324 P / 131,990 B)
  - [x] Random-split (80/10/10) kept for the leakage experiment
  - [x] Encodings: one-hot sequences (torch scripts), k-mer counts k=3–5 (RF)
- [x] **Phase 3 — Model training** (train capped at 30k/class on CPU, max 15 epochs) (2026-11-25/26)
  - [x] Random Forest baseline — chr AUROC 0.546 vs random AUROC 0.645 → **+0.10 leakage inflation**
  - [x] 1D CNN (PyTorch, CPU) — chr AUROC 0.574 vs random AUROC 0.585 → +0.01
  - [x] Transformer chr — **test AUROC 0.822** (15-epoch cap reached, still improving)
  - [x] Transformer random — **test AUROC 0.819** → **−0.00 gap: the transformer generalizes without exploiting homology**
- [x] **Phase 4 — Evaluation & comparison** (2026-11-26)
  - [x] AUROC / AUPRC / MCC / F1 with 1000-bootstrap CIs
  - [x] ROC & PR plots, final comparison table, leakage-gap chart
- [x] **Phase 5 — Interpretability** (2026-11-26)
  - [x] In-silico mutagenesis + saliency: Transformer peak at offset 0 (|delta-logit| 0.999 vs 0.046 flank); CNN shows no center peak
  - [x] RF top k-mer features
- [x] **Phase 6 — Packaging**
  - [x] Final README with results table & figures
  - [x] Freeze requirements, clean repo

## Changelog

- **2026-11-26 (v2 — review pass, all post-hoc / inference-only):**
  - Shared-test-set leakage comparison: the naive-split-trained models evaluated on the
    chr7+chr17 rows. RF reproduced bit-exactly (`max|dprob| = 0`); gap on the shared
    test set = **+0.174 AUROC** (0.546 → 0.720). Transformer: 0.822 → 0.826 (no gap).
  - Control baselines: GC-only LR 0.526–0.534 (below the 0.65 confound flag);
    k-mer LR 0.556–0.573 (RF's weakness is features + memorization capacity).
  - Metadata-enriched prediction files (`*_with_meta.csv`, row counts + labels verified)
    and stratified AUROCs: Transformer consistent across chr7/chr17, varies 0.53–0.88
    across genes (MET at chance).
  - Validation-tuned thresholds (max-MCC), precision@top-1%, recall@p≥0.5, prevalence
    added to `results/comparison_table.csv`; calibration + 10-bin ECE = 0.289 for
    transformer_chr (`results/figures/calibration_transformer.png`).
  - Residual-leakage audit: random-split test 95.9% within 200 bp of a train variant;
    chr split 0.0 (asserted); chr-test self-proximity 96.8% → bootstrap CIs optimistic.
  - Engineering: `requirements.txt` rewritten as UTF-8 (was UTF-16), single
    test-prediction pass in `train_torch.py`, optional `--schedule` flag (unused),
    joblib RF weights, `split_gene` column (future work), pytest suite (22 tests),
    README wording fixed to locus-level classification.
- 2026-11-26 (v2.1): `notebooks/results_summary.ipynb` — executed, chart-driven visual
  companion (14 charts + styled table), built read-only from `results/` artifacts.
