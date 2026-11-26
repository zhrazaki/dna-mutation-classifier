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
