# Source-to-implementation matrix

Status: **specified** = the article gives enough to implement; **partial** = some settings missing
(see `REPRODUCTION_DECISIONS.md`); **conflict** = the article contradicts itself;
**not reproducible** = depends on unpublished material.

| Article element | Page | Status | Implementation | Tests |
|---|---|---|---|---|
| Dataset: Kaggle TB CXR, Normal + TB | 4, 24 | partial (version, inventory) | `data/download.py`, `data/manifest.py` | `test_data.py` |
| Table 1 split counts | 5 | conflict / infeasible on cited release | `data/split.py: PAPER_TARGETS, paper_split_feasibility` | `test_paper_audit.py`, `test_data.py` |
| Test set fixed first, originals only | 4-5, 14 | specified | `make_leakage_safe_split` (test first), `assert_no_leakage` | `test_data.py` |
| Validation original-only vs augmented 80/20 split | 5, 6-7 | conflict | original-only val + calib; augmentation train-only | `test_data.py` |
| Resize -> BM3D -> CLAHE -> normalise | 5-6 | partial (parameters) | `data/preprocess.py` | `test_preprocess_features.py` |
| BM3D Eqs. 1-3 | 6 | specified (library) | `bm3d` package, two-stage | `test_bm3d_reduces_noise_and_validates_range` |
| Fig. 2 "denoise (median)" | 9 | conflict with Section 2.3 | BM3D used; no median | documented |
| Augmentation ranges, no flips/elastic | 6-7 | partial (exact values) | `data/augment.py` | `test_augmentation_*` |
| HOG 64x128, L2-Hys 0.2, 16x16 blocks | 10-11 | partial (cells/bins) | `features/hog.py` | `test_hog_*` |
| CNN backbones (4) partial fine-tuning, pre-logits | 10, 13 | partial (sizes, schedule) | `models/*.py`, `models/backbone_factory.py`, `training/cnn_train.py`, `features/cnn.py` | `test_backbone_shapes_embeddings_and_gradcam` (slow) |
| Fusion backbone identity | 12-13 | not stated | `fusion_cnn` config | `test_cnn_for` |
| Concatenation fusion | 11-12 | specified | `features/fusion.py` | `test_fusion_alignment_and_standardizer` |
| LightGBM Eqs. 4-7, search ranges, class weights, early stopping | 7-8 | partial (GOSS vs bagging) | `models/lightgbm_head.py`, `training/model_selection.py` | `test_goss_bagging_conflict_and_leaf_cap`, `test_fit_save_load_roundtrip` |
| Eq. 6 split gain | 8 | printed incorrectly | LightGBM's own (correct) gain | audit `METHOD_ISSUES` |
| Isotonic calibration on validation | 8 | specified | `evaluation/calibration.py` (fit on `calib`) | `test_isotonic_*` |
| Fixed threshold for a specificity target | 8, 13 | specified | `evaluation/thresholds.py` | `test_threshold_*` |
| Grad-CAM Eqs. 8-10 at last conv block | 9-10 | specified (Z misdefined) | `explainability/gradcam.py` | slow Grad-CAM tests |
| Eqs. 17-19 (Grad-CAM++-style higher derivatives) | 11-12 | described, not used by the pipeline | not implemented: Section 2.6 uses plain Grad-CAM | documented |
| Wilson CIs (Table 2) | 14-15 | specified | `evaluation/wilson.py` | `test_wilson_matches_scipy` |
| ECE/Brier before/after calibration | 14 | not reproducible (values) | `evaluation/metrics.py` | `test_ece_and_brier` |
| Confusion matrices Figs. 4-9 | 17-19 | values transcribed | `references/published/confusion_counts_reported.csv` | `test_transcription_matches_pdf_values` |
| Learning curves Figs. 4-9 | 17-19 | not reproducible (logs); HOG "epochs" undefined | `visualization/learning_curves.py` (CNN epochs vs boosting rounds) | integration |
| ROC Fig. 11, AUC 1.00 | 21 | not reproducible (scores) | `visualization/roc_pr.py` | integration |
| Grad-CAM montage Fig. 10 | 20 | qualitative | `visualization/gallery.py: gradcam_montage` | integration |
| Figs. 1-3 diagrams | 7, 9, 12 | schematic | `visualization/architecture.py` (drawn in code) | `diagrams` command |
