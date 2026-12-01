# Final scientific audit — dna-mutation-classifier

Date: 2026-11-30 / 2026-12-01 · Scope: full audit + repair pass (see
`reports/pre_repair_audit.md` for the starting point and `reports/CHANGELOG.md`
for every file touched).

## A. Bugs fixed

| Bug | Where | Fix | Effect on historical results |
|---|---|---|---|
| **Left-padding defect** — `left_pad = start0 - max(pos-1-flank, 0)` was always 0 because `start0` had already clamped to 0; variants at positions 1–100 produced <201-bp windows and failed reference QC | `src/build_dataset.py` | `left_pad = max(0, flank-(pos-1))`, `right_pad = max(0, pos+flank-len(rec))`, plus a hard length guard (every window must be exactly 201 bases) | **None — verified empirically**: the rebuilt dataset is byte-identical to the one all models were trained on (MD5 equal); no ClinVar SNV sits in the first 100 bp of any chromosome. All model metrics remain valid for the corrected pipeline. |
| **RF artifact-format split-brain** — `train_rf.py` dumped the bare model while `threshold_calibration.py`/`shared_test_eval.py` expected `{"rf", "vectorizer"}` | `src/train_rf.py`, `src/threshold_calibration.py`, `src/shared_test_eval.py` | standardized artifact `{"schema_version", "rf", "vectorizer", "meta"}` via `save_rf_artifact`/`load_rf_artifact` with loud rejection of incomplete blobs | None (on-disk artifacts were already dict-format; standardized for future runs) |
| **`interpretability.json` duplicated CNN values** (legacy top-level keys + nested `cnn` key) | `results/interpretability.json` | legacy keys removed; schema now `{cnn, transformer, rf_top_kmers}` | None (consumers read the nested keys) |
| **Gene-split policy flaw** — multi-gene rows (`A;B`) fell into train and put held-out genes on both sides (15 straddling genes caught by the new assertion) | `src/build_splits.py`, `src/gene_split_eval.py` | policy: any row touching a held-out top-20 gene goes to test; assertion now checks that no held-out gene appears in train | Only the unused `split_gene` column and the gene-held-out baselines |
| Row-wise-only bootstrap ignoring spatial correlation | `src/evaluate.py` | primary CIs now from a **cluster-block bootstrap (1 Mb genomic blocks, 500 replicates)**; row-wise kept as a clearly-labelled secondary option (`--rowwise`) | CI bounds widen appropriately (e.g. Transformer chr 0.822 → CI [0.811, 0.833] vs row-wise [0.818, 0.825]) |

## B. Scientific improvements

1. **Cluster-block bootstrap** as the primary uncertainty estimate (1 Mb genomic blocks;
   spatially correlated variants move together; `n=500` replicates documented per row in
   `final_metrics.json`). Row-wise CI retained only as a labelled secondary.
2. **Probability calibration** (`src/calibrate_probs.py`): Platt scaling and isotonic
   regression, **fit on validation only**, evaluated on the untouched test set.
   Transformer/chr: Brier 0.195 → **0.086** and 10-bin ECE 0.289 → **0.003** under Platt,
   with AUROC unchanged (0.8215) — rank metrics are preserved, only confidence improves.
   Better calibration is still *not* clinical validity (see §C).
3. **Validation predictions are now persisted** (`preds/*_val.csv`) so threshold and
   calibration work never re-runs model inference.
4. **Gene-held-out baselines** (`src/gene_split_eval.py`): RF + k-mer LR trained/evaluated
   gene-disjointly (any-row-touching-a-held-out-gene policy, invariant asserted);
   neural models on the gene split are documented as **blocked by compute**.
5. **LOCO infrastructure** (`src/train_loco.py`): full leave-one-chromosome-out driver
   with per-chromosome + macro/micro reporting; RF-LOCO ≈ 2 h — **requires user
   approval**; CNN/Transformer LOCO ≈ days — blocked by compute.
6. **Coordinate-handling test suite** (`tests/test_coordinates.py`): 9 deterministic
   boundary tests on a synthetic reference (position 1, near-start, position 100,
   middle, near-end, last base, out-of-range, invalid chromosome, production N-filter).

## C. Data leakage verdict

- **Direct train/test leakage (naive random split): CONFIRMED and quantified.** 95.9%
  of random-split test variants have a train variant within 200 bp on the same
  chromosome, and the naive-split RF scores **0.720 vs the honest 0.546 (+0.174)**
  on the *same* chr7+chr17 rows. The naive-split Transformer shows no gap (0.826 vs
  0.822).
- **Chromosome-held-out split: structurally immune** to the window-overlap channel
  (0.0% proximity, asserted) — but not a guarantee of biological independence:
  paralogous sequence and gene families still span chromosomes.
- **Remaining bias sources (documented, unresolved by design):** ClinVar label noise and
  ascertainment bias; 96.8% of chr-test variants have another *test* variant within
  200 bp (cluster-block bootstrap mitigates the CI optimism this causes); segmental
  duplications not clustered; single seed.

## D. Final experimental results (verified 2026-11-30/12-01)

Honest protocol (chr7+chr17 test, cluster-block 95% CI):

| Model | AUROC [CI] | AUPRC | MCC@0.5 | F1@0.5 | Brier (raw → Platt) | ECE (raw → Platt) |
|---|---|---|---|---|---|---|
| Random Forest | 0.546 [0.526–0.571] | 0.135 | 0.031 | 0.194 | see calibration_metrics.json | — |
| 1D CNN | 0.574 [0.557–0.591] | 0.148 | 0.063 | 0.225 | see calibration_metrics.json | — |
| **Transformer** | **0.822 [0.811–0.833]** | **0.437** | **0.333** | **0.400** | 0.195 → **0.086** | 0.289 → **0.003** |

Shared-test-set leakage comparison (same chr7+chr17 rows): RF 0.546 vs **0.720** (+0.174);
CNN 0.574 vs 0.586; Transformer 0.822 vs 0.826 (no gap). Point estimates are unchanged
from the historical pass (the dataset rebuild was byte-identical); CIs are now
cluster-aware and wider.

## E. Reproducibility status

A new user can reproduce the full pipeline from `docs/dataset_and_reproduction.md` +
README (download → build → train → evaluate); dataset and split builds are
byte-deterministic (verified), RF is bit-reproducible, torch training is seeded and
practically reproducible on comparable CPU hardware. The only non-reproducible input is
the moving ClinVar release (statistics quoted refer to the 2026-11-23 export).

## F. GitHub readiness

**Ready after minor changes** — the repository is clean (no AI-tool references, no
personal absolute paths, real commit identity), fully documented, and tested (34 unit
tests pass). It becomes **ready for public release** once the user reviews this pass and
approves the push (push is deliberately withheld per the user's instruction).

## G. Remaining limitations

1. Transformer was capped at 15 epochs while still improving (undertrained ceiling;
   a longer run ≈ 14–28 h awaits user approval).
2. RF-LOCO (~2 h) implemented but awaiting user approval; CNN/Transformer LOCO blocked
   by compute (documented).
3. Neural models not trained on the gene-held-out split (compute).
4. Isotonic calibration slightly degrades AUPRC (0.437 → 0.429) — reported, not hidden;
   Platt is the recommended transform (AUROC-neutral).
5. No external validation cohort; ascertainment bias and label noise remain.
