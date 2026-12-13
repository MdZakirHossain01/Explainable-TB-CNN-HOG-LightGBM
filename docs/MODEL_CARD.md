# Model card: CNN + HOG -> LightGBM tuberculosis screening (reconstruction)

**Status: research prototype. Not a medical device. Not validated for clinical use.**

| Field | Value |
|---|---|
| Task | Binary classification of frontal chest radiographs: TB vs Normal |
| Architecture | Stock CNN pre-logits embedding (default ConvNeXt V2 tiny) concatenated with a 3,780-d HOG descriptor, classified by LightGBM; isotonic calibration; fixed threshold |
| Baselines | HOG-only, ConvNeXt V2, NFNet-F0, EdgeNeXt-Small, Inception V3, each with the same LightGBM head |
| Training data | Kaggle TB Chest Radiography Database v3 (3,500 Normal, 700 TB), leakage-safe partitions |
| Intended use | Methods research, reproducibility study, teaching |
| Out of scope | Diagnosis, triage of real patients, any population other than the training sources, multi-class differential diagnosis, pediatric or HIV-positive cohorts |
| Explanations | Grad-CAM on the CNN branch only; does not explain the LightGBM decision |

## Evaluation

Reported in each run's `reports/run_report.md`, with Wilson CIs, paired tests against the
baselines, calibration and per-source results. Smoke runs on synthetic images are software tests
and carry no performance information.

Reduced-compute reproduction run `kaggle_reduced-7e0e953b43c7` (840 test originals: 700 Normal,
140 TB; threshold frozen on the calibration split for specificity ≥ 0.90): fusion accuracy
94.76%, sensitivity 100.00%, specificity 93.71%, AUROC 0.9999. EdgeNeXt-Small alone was
significantly more accurate (97.62%, McNemar Holm p = 0.004), and HOG columns carry 0.002% of
the fusion booster's gain. A pixel-free source rule reaches 89.17% accuracy on the same test set.
Full tables: `results/kaggle_reduced-7e0e953b43c7/`.

## Known risks

- **Source confounding**: Normal images come mostly from the RSNA collection and TB images
  partly from the Belarus portal; high accuracy can reflect recognition of the collection.
  Per-source metrics and a source-only baseline are reported to expose this.
- **Augmentation bias**: the minority TB class is heavily augmented in training.
- **No patient-level separation** can be guaranteed (no patient ids).
- **No external validation** on an independent site.
- **Label quality**: image-level labels without microbiological confirmation.
- **Operating point** is chosen on development data of the same distribution; referral rates
  will differ under a different TB prevalence or scanner mix.
