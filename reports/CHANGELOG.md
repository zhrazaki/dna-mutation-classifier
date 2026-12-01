# CHANGELOG — audit & repair pass (2026-11-30 → 2026-12-01)

Every file modified in the scientific audit, with reason, bug addressed, and effect on
historical results. Baseline for this pass: commits up to `d9a52c5`.

## Source code

| File | Change | Reason / bug | Affects historical results? |
|---|---|---|---|
| `src/build_dataset.py` | Fixed left/right padding math; length guard; `extract_sequences(..., genome=None)` parameter | Left-padding bug (positions 1–100 got <201-bp windows and failed reference QC) | **No** — rebuilt dataset is byte-identical (MD5 verified) |
| `src/build_splits.py` | `add_gene_split` policy → "any row touching a held-out gene goes to test" (per-symbol frequency; multi-gene `;` handling) | Multi-gene rows leaked held-out genes into train (15 straddling genes caught by assertion) | Only the unused `split_gene` column; chr/random columns byte-identical |
| `src/train_rf.py` | `build_features` now returns the vectorizer; standardized artifact (`schema_version`/`rf`/`vectorizer`/`meta`); `save_rf_artifact`/`load_rf_artifact`; removed unused `DATA` import | RF artifact format split-brain (bare model vs dict) | No retraining needed; future artifacts standardized |
| `src/threshold_calibration.py` | Uses `load_rf_artifact`/`save_rf_artifact`; **persists validation predictions** (`preds/*_val.csv`); removed unused `import joblib` | Artifact-format mismatch; enable calibration without re-inference | None (same thresholds/metrics reproduced) |
| `src/shared_test_eval.py` | Standardized artifact; removed dead `x_t` line; row dicts use canonical capitalized keys | Dead code + table schema inconsistency | None (RF still reproduces bit-exactly) |
| `src/baselines.py` | Row dicts use canonical keys; `max_iter` 1000→5000 (convergence) | Schema inconsistency; ConvergenceWarning | Point estimates unchanged |
| `src/evaluate.py` | **Cluster-block bootstrap (1 Mb, 500 reps) as primary CI**; row-wise bootstrap behind `--rowwise` (secondary); alignment asserts vs `splits.csv`; upsert instead of table overwrite | Row-wise bootstrap treated correlated rows as independent | CI bounds change (wider); point estimates unchanged |
| `src/calibrate_probs.py` | **NEW** — Platt + isotonic calibration fit on validation only; Brier/ECE before/after; reliability figure | ECE 0.289 showed raw probabilities were not usable as confidences | New artifact; raw predictions untouched |
| `src/gene_split_eval.py` | **NEW** — gene-held-out RF/LR baselines with asserted non-straddling policy | split_gene column was built but never evaluated | New artifact |
| `src/train_loco.py` | **NEW** — Leave-One-Chromosome-Out driver (RF within budget; CNN/Transformer documented blocked) | LOCO requested by the audit | Not run yet (awaiting user approval, ~2 h) |
| `src/interpret.py` | Docstring updated to the actual suffixed-file schema + sensitivity≠causality caveat | Stale documentation | None |
| `src/common.py` | `upsert_table_rows` helper (table schema consistency across scripts) | Merged columns were lost when `evaluate.py` rebuilt the table | None |
| `results/interpretability.json` | Legacy duplicated top-level keys removed (schema `{cnn, transformer, rf_top_kmers}`) | Duplicated CNN values | None (nested keys unchanged) |

## Data artifacts

| File | Change | Note |
|---|---|---|
| `data/processed/dataset.csv` | Rebuilt with the padding fix — **byte-identical** to the pre-fix file (MD5 equal) | Padding bug affected zero ClinVar variants; models remain valid |
| `data/processed/splits.csv` | Rebuilt (byte-identical on chr/random; `split_gene` updated to the corrected policy) | — |
| `data/processed/dataset_v1_padding_bug.csv`, `splits_v1_padding_bug.csv` | **NEW** — frozen pre-fix snapshots for the audit trail | Historical preservation |
| `results/final_metrics.json` | Regenerated: cluster-block CIs + bootstrap metadata | CI bounds widen; point estimates unchanged |
| `results/comparison_table.csv` | Regenerated (13 rows, canonical schema, `CI method` column) | — |
| `results/threshold_metrics.json`, `results/baselines_metrics.json`, `results/shared_test_metrics.json`, `results/stratified_analysis.json`, `results/leakage_audit.json` | Re-verified/regenerated | Identical to previous values (dataset unchanged) |
| `results/calibration/calibration_metrics.json`, `results/figures/calibration_comparison.png` | **NEW** — Platt/isotonic calibration | Transformer chr: Brier 0.195→0.086, ECE 0.289→0.003 |
| `results/gene_split/*` | **NEW** — gene-held-out RF/LR metrics + preds | — |
| `results/preds/*_val.csv` | **NEW** — persisted validation predictions | Enables calibration without re-inference |
| `results/loco/` | Directory ready; empty until the user approves the ~2 h RF-LOCO run | — |

## Tests

| File | Change |
|---|---|
| `tests/test_coordinates.py` | **NEW** — 9 boundary tests (positions 1/50/100/150/350/400, out-of-range, invalid chromosome, N-filter) on a synthetic reference |
| `tests/test_serialization.py` | **NEW** — artifact round-trip, rejection of bare/incomplete/missing artifacts |
| `tests/test_core.py` | unchanged — 22 tests still passing |

**Test status: 34/34 passed** (0 failed, 0 skipped) as of 2026-12-01.

## Documentation

| File | Change |
|---|---|
| `README.md` | Title → "Leakage-Aware Prediction of ClinVar Pathogenicity Labels from Genomic Sequence Context"; locus-level + not-clinically-validated framing; cluster-block CI wording; limitations extended (external validation, ascertainment bias, isotonic AUPRC note, gene-held-out status) |
| `ROADMAP.md` | Phase statuses marked completed / partial / blocked; audit-pass changelog |
| `notebooks/results_summary.ipynb` | Re-executed with regenerated artifacts; title/wording aligned (locus-level, cluster CI, calibration note) |
| `data/README.md`, `docs/dataset_and_reproduction.md` | **NEW** — provenance, downloads, full reproduction guide with runtimes |
| `reports/pre_repair_audit.md`, `reports/final_scientific_audit.md`, `reports/leakage_audit.md`, `reports/reproducibility_report.md` | **NEW** — audit deliverables |

## Experiments rerun in this pass

- Dataset + splits rebuilds (verified byte-identical; no model retraining required).
- Full evaluation chain re-run on the verified artifacts: cluster-bootstrap CIs,
  shared-test comparison (RF bit-exact), GC/k-mer LR controls, stratified analysis,
  threshold calibration, **new** Platt/isotonic calibration, leakage audit, **new**
  gene-held-out baselines.
- Unit tests: 34/34 passed.

## Deliberately NOT done (blocked / awaiting approval)

- **GitHub push** — withheld by the user's instruction until they review this audit.
- Transformer extended training (14–28 h) — awaiting approval (Phase 6).
- RF-LOCO (~2 h) — implemented, awaiting approval (Phase 4.2). CNN/Transformer LOCO —
  blocked by compute (~days–weeks).
- Neural models on the gene-held-out split — blocked by compute.
