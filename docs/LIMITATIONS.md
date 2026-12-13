# Limitations

## Of the published study (as stated by its authors and found by this audit)

1. **Single curated public source, binary TB/Normal labels**, limited microbiological
   confirmation (article Section 4.1).
2. **Augmentation bias**: TB development images are 490 originals plus 2,810 synthetic variants
   (5.7 per original), acknowledged in Sections 2.4 and 4.1.
3. **Split infeasible on the cited release**: 1,190 TB originals are required (Table 1) but the
   cited Kaggle release contains 700. The 660-image original-only TB validation set described in
   Section 2.4 cannot come from 490 TB development originals.
4. **Internally inconsistent results**: in Table 2, 15 of 18 accuracy/sensitivity/specificity
   values are not attainable as k/1400 or k/700, every row violates
   accuracy = (sensitivity + specificity)/2 that a 700/700 test set imposes, and the Inception V3
   row repeats the EdgeNeXt row for five values and three intervals. The fusion model's
   Fig. 4 counts (6 FP, 2 FN) imply 99.43 / 99.71 / 99.14 (accuracy / sensitivity /
   specificity), not the 99.45 / 99.10 / 99.84 printed in the abstract and Table 2. The
   confusion counts and the baseline prose agree with one another; Table 2 does not agree with
   either. See `outputs/audit/audit_report.md`.
5. **Source confounding not discussed**: most Normal images come from RSNA and a large share of TB
   images from the Belarus portal (see `DATASET_CARD.md`).
6. **No patient-level split, no external validation, no subgroup analysis**, no released code,
   weights or split files.
7. **Unverifiable claims**: calibration improvement (ECE 0.038 -> 0.011, Brier 0.031 -> 0.018)
   and AUROC = 1.00 cannot be checked without per-image scores.

## Of this reconstruction

1. It is a reconstruction, not the original code; the article omits CNN sizes and schedules,
   the fusion backbone, CLAHE and BM3D parameters, HOG cell size and orientation count, and how
   GOSS was combined with bagging. Choices are documented, not recovered.
2. The reproduction run uses a reduced compute budget (`configs/kaggle_reduced.yaml`):
   224 px, 3 CNN epochs, faster BM3D profile, 10 LightGBM trials per variant. Better-resourced
   runs may score differently.
3. The leakage-safe test set is smaller than the article's (20% of originals per class), so its
   intervals are wider, especially for TB.
4. Image-level statistical tests cannot account for patients contributing several images.
5. Grad-CAM explains the CNN branch, not the LightGBM decision; no faithfulness tests were run.
6. Results here, like the article's, are in-distribution only.
