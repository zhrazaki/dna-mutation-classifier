# Pre-Repair Audit — dna-mutation-classifier

Date: 2026-11-30 · Auditor scope: full repository review before repair (v2.1 state, commits up to `d9a52c5`).

## 1. Project architecture and workflow

Linear pipeline of standalone scripts (`src/`, one per phase), orchestrated manually:

```
ClinVar variant_summary.txt.gz ─┐
                                ├─ build_dataset.py ─▶ data/processed/dataset.csv (1.54M SNV, 201bp ref windows)
UCSC hg38 reference ────────────┘
        └─▶ build_splits.py ─▶ splits.csv (split_chr / split_random / split_gene)
              ├─▶ train_rf.py        (RF, k-mer 3–5 features, joblib)
              ├─▶ train_torch.py     (CNN 77k params, Transformer 244k params, .pt weights)
              ├─▶ shared_test_eval.py (naive-split models on the shared chr7+chr17 rows)
              ├─▶ evaluate.py        (final_metrics.json, comparison_table.csv, ROC/PR/leakage-gap figures)
              ├─▶ baselines.py       (GC-only LR, k-mer LR)
              ├─▶ stratified_analysis.py (AUROC by chr/GC-quartile/gene, *_with_meta.csv)
              ├─▶ threshold_calibration.py (val-tuned thresholds, ECE, calibration figure)
              ├─▶ leakage_audit.py   (200 bp proximity audit)
              └─▶ interpret.py       (ISM + saliency figures, interpretability.json)
notebooks/results_summary.ipynb  ▶ read-only visual companion over results/
tests/test_core.py               ▶ 22 unit tests (pytest)
```

The workflow is sound and matches the documentation.

## 2. Dataset construction methodology

`build_dataset.py`: ClinVar `variant_summary.txt.gz` → GRCh38 SNVs → ACGT alleles (VCF columns) →
chr1–22/X → strict Pathogenic/Benign labels → (chrom,pos,ref,alt) dedup + label-conflict removal →
201-bp reference windows via pyfaidx → reference-base QC → N-fraction filter.
**Confirmed statistics:** 9,355,006 raw → 4,292,184 SNV/GRCh38 → 1,542,367 strict labels →
**1,542,357 final** (198,159 P / 1,344,198 B). Both numbers are legitimate *funnel stages*
(see §10), not a contradiction.

**Confirmed bug (Phase-1 repair target):** the left-padding expression
`left_pad = start0 - max(pos - 1 - flank, 0)` evaluates to **0 for all positions** because
`start0` already clamps to 0. Variants at positions **1–100** therefore produced short windows
(len < 201) whose index-100 base is *position 101*, so they failed the reference-base QC and were
silently dropped as "ref mismatch" (8 such drops recorded; subset may be false positives).
Empirically verified: pos=1 → left_pad 0 (correct: 100); pos=100 → 0 (correct: 1).

## 3. Train/validation/test split methodology

`build_splits.py`: exact-duplicate sequence removal (136,605 rows) + conflict-sequence removal →
`split_chr` (test = chr7+chr17, val = 10% stratified of the remainder) + `split_random`
(stratified 80/10/10) + `split_gene` (top-20 frequent genes as test; built, unused).
Deterministic (seed 42); verified by identical regeneration.

## 4. Model architectures and training procedures

- RF: 400 trees, `balanced_subsample`, k-mer 3–5 counts (vectorizer fit on capped 30k/class train only), dense.
- CNN: 4×Conv1d + global max-pool, 77,025 params. Transformer: 2×encoder layers, d=96, 244k params.
- BCE with `pos_weight`, AdamW lr 1e-3, wd 1e-4, batch 256, early stopping on val AUROC (patience 3, max 15 epochs).
- Seeds: python/numPy/torch via `seed_everything(42)`. CPU-only (no CUDA anywhere).
- Transformer hit the 15-epoch cap while still improving (undertrained; documented).

## 5. Evaluation methodology

- Test metrics: AUROC/AUPRC/MCC/F1@0.5 + 1000-replicate **row-wise** bootstrap CIs (see §6 weakness).
- Shared-test-set comparison (naive-split models on the chr rows) — RF reproduced bit-exactly (max|dprob|=0).
- Val-tuned thresholds (max-MCC over a 99-point quantile grid), p@top-1%, recall@p≥0.5, prevalence.
- Calibration: 10-bin ECE + reliability diagram for transformer_chr (ECE 0.289).
- Cluster-aware bootstrap: **missing** (Phase-4 repair target).

## 6. Existing data leakage safeguards (verified in code, not just docs)

| Safeguard | Status |
|---|---|
| chr7+chr17 excluded from chr-split training | ✅ verified in `build_splits.py` + audit (0.0% proximity) |
| train/val/test disjoint | ✅ verified (`tests/test_core.py` + audit) |
| identical sequences never cross splits | ✅ guard test passes |
| conflicting labels dropped | ✅ `dedup_and_conflicts` |
| vectorizer fit on train only | ✅ `build_features` (train_seqs only) |
| early stopping / model selection on val only | ✅ `train_torch.run` |
| threshold selection on val only | ✅ `threshold_calibration.main` |
| test labels unused for any selection | ✅ code inspection |
| residual homology across chromosomes | ⚠️ documented limitation (not clustered) |

## 7. Previously identified bugs — confirmation status

| Claim | Verdict |
|---|---|
| Left-padding bug in `build_dataset.py` | ✅ **CONFIRMED** (affects pos ≤ 100; see §2) |
| RF serialization mismatch (`joblib.dump(rf)` vs `blob["rf"]`) | ✅ **CONFIRMED** (latent: on-disk artifacts are dict-format, but `train_rf.py` would write bare-model format on its next run) |
| `interpretability.json` duplicated CNN values (top level + nested) | ✅ **CONFIRMED** (legacy top-level keys alongside the `cnn` key) |
| "ZIP lacks full preds / `preds_sample`" | ❌ **NOT APPLICABLE** — no `preds_sample` exists; full preds are committed |
| README 1,542,357 vs ROADMAP 1,542,367 discrepancy | ⚠️ **MISLABELLED, NOT WRONG** — two funnel stages (post-QC vs post-label-filter); docs will label both explicitly |

## 8. Missing artifacts and reproducibility limitations

- Raw inputs present locally (`data/raw/variant_summary.txt.gz`, `data/external/hg38.fa`) → full dataset rebuild possible.
- Not committed to git (by design): `data/**` — a fresh clone must download ~1.4 GB (instructions exist in README; to be expanded in `docs/`).
- `results/weights/rf_*.joblib` gitignored (size); `.pt` weights committed.
- Determinism: same-machine exact reproduction verified for RF; torch CPU runs are reproducible in practice but not bit-guaranteed across hardware (documented).
- Historical artifacts (preds/weights) were produced from the **pre-padding-fix** dataset (v1). Post-fix delta to be measured in Phase 1.

## 9. Differences between README / ROADMAP / notebook / code / results

- Notebook and README claim table/figures match `results/` (verified spot checks: OK).
- ROADMAP Phase-1 line "→ 1,542,367" lacks the "pre-QC" label (§7, row 5).
- `interpret.py` docstring still says figures are written without the `_model` suffix (files now suffixed) — stale docstring.
- `shared_test_eval.py` contains one dead line (`x_t = torch.from_numpy(x)` unused).
- Notebook title says "classify ClinVar germline SNVs" — input-design caveat (locus-level task) must be reflected (Phase 7).

## 10. Prioritized repair plan

| # | Priority | Action | Est. compute |
|---|---|---|---|
| 1 | P0 | Fix left-padding; make window extraction testable; boundary unit tests (synthetic FASTA) | — |
| 2 | P0 | Rebuild dataset + splits with fixed extraction; diff old↔new; decide downstream impact | ~6 min |
| 3 | P0 | Standardize RF artifact schema (`{"rf", "vectorizer", "config", "schema_version"}`) + loader + tests | — |
| 4 | P1 | Cluster-block bootstrap (1 Mb) as primary CI; row-wise kept as secondary; re-run evaluate | ~20–25 min |
| 5 | P1 | Platt/Isotonic calibration on val-only; Brier + ECE before/after (`calibrate_probs.py`) | ~15 min |
| 6 | P1 | Normalize `interpretability.json` schema (drop legacy top-level keys) | — |
| 7 | P2 | Gene-split evaluation with RF/LR (multi-gene policy); document neural-model gap | ~10 min |
| 8 | P2 | LOCO script ready; **ASK USER** before any >1 h run | — |
| 9 | P2 | Claims audit (locus-level wording, no clinical claims), title update, docs consistency | — |
| 10 | P2 | `reports/`, `docs/`, `data/README.md`; professionalism grep; final verification | — |

Items 4–7 stay within the <1 h/model budget; any Transformer retraining/LOCO run goes to the user first.
