# Statistical analysis

All statistics are computed from persisted per-image predictions
(`predictions/<model>_test.csv`: `sample_id, true_label, raw_score, raw_prob, calibrated_prob,
prediction, threshold, model_id, run_id`). Nothing is computed from aggregate tables, except the
published-number audit, which by construction can only use what the article printed.

## Per-model metrics (`evaluation/metrics.py`)

TN/FP/FN/TP; accuracy; precision (PPV); sensitivity; specificity; F1 for the TB class and macro
F1; FPR; FNR; NPV; balanced accuracy; LR+ = sens/(1-spec); LR- = (1-sens)/spec; MCC; AUROC and
average precision on raw probabilities; Brier score and ECE (10 equal-width bins) on raw and
calibrated probabilities. Any ratio with a zero denominator is reported as `null` with the
reason, never 0.

## Confidence intervals (`evaluation/wilson.py`)

Wilson score 95% intervals with the correct denominator: all images for accuracy, positives for
sensitivity, negatives for specificity. Verified against `scipy.stats.binomtest(...)
.proportion_ci(method="wilson")` to 1e-12, including k=0 and k=n. A Wilson interval describes
one proportion; two models' intervals overlapping or not is **not** a test of difference.

## Paired comparisons (`evaluation/paired_tests.py`, `evaluation/bootstrap.py`)

Planned family: fusion versus each of the five single-source models (5 comparisons), on the
identical, aligned test images (the code refuses misaligned ids).

- **Exact McNemar** on discordant correctness counts (b = fusion right only, c = comparator
  right only), two-sided binomial test with p = 0.5.
- **DeLong** test for the difference of correlated AUROCs (fast algorithm of Sun & Xu 2014),
  checked against scikit-learn AUROC and against identical inputs (p = 1).
- **Paired class-stratified bootstrap** (2,000 resamples by default) for differences in accuracy,
  sensitivity, specificity, AUROC, average precision and Brier; percentile 95% CIs. A cluster
  option resamples whole groups when patient ids exist.
- **Holm** step-down adjustment, separately for the McNemar and DeLong families; raw and
  adjusted p-values are both reported.

Images are assumed independent; without patient ids this cannot be checked, and image-level
p-values may be optimistic if patients contribute several images.

## Calibration and operating point

Reliability bins before and after isotonic calibration (fitted on the `calib` partition), ECE
and Brier. The threshold is chosen on `calib` as the highest-sensitivity threshold meeting the
specificity target (0.90), ties to the highest threshold, and frozen before testing. Test-set
sensitivity/specificity trade-off curves are exploratory and never change the threshold.

## Source-stratified analysis (extension)

Because the public dataset draws Normal and TB images largely from different collections, each
run reports metrics separately per upstream source and the accuracy of a source-only rule that
never looks at pixels. Only the Shenzhen/Montgomery subset contains both classes, so its AUROC is
the closest available measure of within-source disease discrimination.

## Published-number audit (`evaluation/paper_audit.py`)

Uses only printed numbers: count-derived metrics from the confusion matrices; Table 2 versus
those; prose versus those; attainability of each percentage as k/n; the identity
accuracy = (sensitivity + specificity)/2 on a 700/700 test set; F1 as the harmonic mean of
precision and sensitivity; precision implied by sensitivity and specificity on a balanced set;
Wilson intervals recomputed from the stated points; duplicated rows.
