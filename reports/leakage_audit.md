# Leakage audit — dna-mutation-classifier

Date: 2026-11-30 · Source of numbers: `results/leakage_audit.json`,
`results/shared_test_metrics.json`, `results/stratified_analysis.json`.

## What was audited and how

1. **Split construction** (`build_splits.py`): the chromosome-held-out (chr) split
   assigns test = chr7 ∪ chr17 and never trains on those chromosomes; validation is
   drawn only from the remaining chromosomes; all three sets are disjoint; identical
   201-bp windows and label-conflicting windows never cross splits (unit-tested).
2. **Residual proximity audit** (`leakage_audit.py`): using sorted per-chromosome
   position arrays and `np.searchsorted` (vectorised, no pairwise loops), we measure
   the fraction of test variants with a train variant within 200 bp on the same
   chromosome (two 201-bp windows centred ≤200 bp apart overlap).

## Results (window = 200 bp)

| Quantity | Value | Reading |
|---|---|---|
| random-split test variants with a **train** variant within 200 bp | **95.9%** | the naive split trains on near-copies of most test variants |
| chr-split test variants with a **train** variant within 200 bp | **0.0%** (asserted) | by construction — different chromosomes |
| chr-test variants with **another chr-test** variant within 200 bp | **96.8%** | test rows are spatially clustered |

## What these measurements establish

- The random-vs-chromosome AUROC gap (RF: 0.546 → 0.720 on the *shared* chr test rows,
  +0.174) is attributable to the naive training set containing the test chromosomes and
  near-copies of their variants — direct evidence of train/test homology leakage for the
  RF under the naive protocol.
- The chromosome split is structurally immune to this particular leakage channel.

## What they do NOT establish

- **No guarantee of biological independence.** Different chromosomes still share gene
  families, paralogous sequence, and identical local motifs; chromosome separation is a
  leakage *mitigation*, not a proof of biological generalization.
- **Near-duplicate homology below the 200 bp window-overlap scale** (e.g. segmental
  duplications, paralogous genes on different chromosomes) is not clustered out.
- **Correlated test rows.** With 96.8% of chr-test variants having another chr-test
  variant within 200 bp, the test set is not a set of independent samples; the reported
  bootstrap CIs (row-wise and cluster-block) quantify ranking stability, not the full
  population uncertainty.
- **Label noise and ascertainment bias are untouched** by any split strategy: ClinVar
  pathogenicity labels inherit curator disagreement, and well-studied genes are
  over-represented (ascertainment bias) — the class balance in the test set reflects
  ClinVar, not the genome.
