# Reproduction decisions

Written before any full training run. Every setting the article leaves open is listed with the
value chosen, the reason, and where it is configured. "RECON" in the YAML marks these values.
Nothing in this list was tuned on test data.

## Data and splitting

| # | Topic | Article says | Decision | Where |
|---|---|---|---|---|
| D1 | Dataset version | "TB Chest Radiography Database (Normal and TB subsets), Kaggle" [21] | Kaggle `tawsifurrahman/tuberculosis-tb-chest-xray-dataset` v3, fetched from the official API endpoint; fingerprint = SHA-256 over sorted (path, file hash) | `data/download.py`, `data_status.json` |
| D2 | Image inventory | Test 700 TB + development 490 TB originals (Table 1) = 1,190 TB | The public release contains **700 TB** (dataset description; 2,800 more need a NIAID agreement). The published split cannot be rebuilt from the cited source. | `docs/DATASET_CARD.md` |
| D3 | Test set | 700 Normal + 700 TB originals, fixed first | Leakage-safe protocol reserves 20% of originals per class first (test counts mode is available but infeasible on this inventory for TB) | `configs/leakage_safe.yaml: split.test` |
| D4 | Validation composition | Section 2.1: 80/20 split of the augmented, balanced pool. Section 2.4: validation "strictly original" | Contradictory and infeasible (660 original TB validation images vs 490 TB originals). Validation and calibration are original-only; augmentation is train-only | `data/split.py` |
| D5 | Patient grouping | Not discussed | No patient ids exist in the release. Splits are grouped by exact hash and confirmed near-duplicates (256-bit dHash <= 20 bits **and** 32x32 thumbnail r >= 0.98). Patient disjointness is reported as NOT ESTABLISHED | `data/duplicates.py` |
| D6 | Calibration / threshold data | "on the validation fold" | Separate `calib` partition (15% of development originals) so the threshold is not chosen on the early-stopping data | `split.calib_fraction` |
| D7 | Augmentation amount | Development pool balanced to 3300/3300 | Training originals are balanced to the majority class by offline children (parent id + seed recorded) plus on-the-fly augmentation during CNN training | `split.augment_train_to_balance` |

## Preprocessing

| # | Topic | Article | Decision |
|---|---|---|---|
| P1 | Order | resize -> BM3D -> CLAHE -> normalize (Sections 2.2-2.3) | Same order, enforced by test |
| P2 | Denoiser | BM3D in text; Figure 2 says "median" | BM3D only; no median substitute |
| P3 | Base resolution | "network input" | Common base 256 px (aspect-preserving pad), then resized to each backbone's input; the reduced-compute run uses 224 px |
| P4 | BM3D sigma | "estimated once from flat regions" | `skimage.restoration.estimate_sigma` median over up to 64 training originals at base size, then fixed |
| P5 | CLAHE | clip limit and tile grid "selected once on validation" | clip 2.0, 8x8 tiles (common CXR defaults); not tuned, documented |
| P6 | Normalisation | "intensity normalization" | fixed uint8 -> [0, 1], then the backbone's ImageNet mean/std at model input; no data statistics |
| P7 | Augmentation ranges | rotation ±5-7°, scale 0.95-1.05, translation <= 5%, shear <= 5°, brightness/contrast ±10-15%, mild gamma, no flips, no elastic | rotation ±6°, brightness ±12%, contrast ±12%, gamma 0.9-1.1, crop >= 92% of each side with jitter limited to half the slack |

## Features and models

| # | Topic | Article | Decision |
|---|---|---|---|
| F1 | HOG geometry | 64x128 working size, 16x16 blocks, L2-Hys clip 0.2 | 8x8 cells, 2x2-cell blocks (=16x16 px), 9 unsigned orientations, stride one cell -> 3,780-d |
| F2 | HOG extra normalisation | Eqs. 14-16 | `block_norm='L2-Hys'` implements Eqs. 14-16 per block; optional global L2 off by default |
| F3 | Backbone sizes | ConvNeXt V2, NFNet F0, EdgeNeXt Small, Inception V3 | `convnextv2_tiny`, `dm_nfnet_f0`, `edgenext_small`, `inception_v3` (timm). Exact weight tags are resolved at run time and recorded |
| F4 | Fusion backbone | never named | `fusion_cnn: convnextv2`, chosen because it is the strongest baseline in the article's own Table 2, before any run; never selected on test data |
| F5 | Partial fine-tuning | "consistent partial fine tuning" | AdamW, lr 1e-4, wd 0.05, last 30% of parameter tensors + new 2-class head trainable, early stopping on validation loss (patience 3), identical for all backbones |
| F6 | Embedding | penultimate representation | `forward_head(forward_features(x), pre_logits=True)` |
| F7 | LightGBM sampling | GOSS **and** bagging fractions 0.7-0.9 | Mutually exclusive in LightGBM >= 4; GOSS with bagging disabled (bagging remains selectable) |
| F8 | Search | stratified 5-fold CV, ranges in Section 2.5 | Same ranges, 20 random trials (seeded) per variant; selection on the held-out validation split by log loss (CV mode available). Training features come from a CNN fit on those same images, which would make CV on them optimistic |
| F9 | Class weights | inverse frequency | `scale_pos_weight = n_neg / n_pos` on the (balanced) training rows |
| F10 | Calibration | optional isotonic | isotonic on the `calib` partition, stored as JSON breakpoints |
| F11 | Threshold | prespecified, e.g. 90% specificity | max sensitivity subject to specificity >= 0.90 on `calib`; ties -> highest threshold; frozen before test prediction |
| F12 | Learning curves | Figs. 4-9 show "epochs" for every model | CNN epochs are plotted for CNN fine-tuning; LightGBM is plotted against boosting rounds. HOG-only has no epochs |

## Statistics (extensions, not in the article)

Exact McNemar, fast DeLong, paired class-stratified bootstrap (2,000 resamples), Holm over the
five planned fusion-vs-baseline comparisons, ECE with 10 equal-width bins. See
`docs/STATISTICAL_ANALYSIS.md`.

## Compute

The development machine is a laptop (8-core CPU, RTX 3050 6 GB). BM3D preprocessing, HOG and
LightGBM ran on the CPU; CNN fine-tuning and embedding extraction ran on the GPU with CUDA PyTorch
(`.venv-cuda`, same pinned versions otherwise; CPU-only fine-tuning was measured at more than
25 minutes per epoch per backbone). The reproduction run uses the reduced-compute config
`configs/kaggle_reduced.yaml` (224 px, 3 CNN epochs, 10 search trials, BM3D step 8 / search window
15 instead of the reference 3 / 39). This is a compute deviation, not a method change, and is
stated next to every result it produced.

Measured facts behind the BM3D choice (four Kaggle images at 224 px):

- The noise level estimated on 64 training originals is sigma = 0.0031 on a [0, 1] scale, i.e.
  below one 8-bit grey level. At this level BM3D changes about 8-12% of pixels by at most
  3 grey levels relative to the input.
- Reference profile (step 3, window 39) costs about 6 s per image on this CPU; step 5 / window 21
  about 2.3 s; step 8 / window 15 about 1.5 s. Relative to the reference output, step 8 /
  window 15 differs on 3-4% of pixels by at most 3 grey levels.
- At 4,200 images the reference profile would take roughly 7 hours on this machine.
