# Run report: kaggle_reduced-7e0e953b43c7

> Reproduction run on the public dataset under the leakage-safe protocol. These are new results, not the published ones; see the three-way table.

- Source type: `reproduction_run`
- Config hash: `7e0e953b43c7`; created 2026-12-13T08:15:33+00:00
- Dataset fingerprint: `ecd53a1e279899a0`; originals {'Normal': 3500, 'Tuberculosis': 700}; excluded files 0; exact duplicate pairs 3; near-duplicate pairs 10
- Patient disjointness: NOT ESTABLISHED: the dataset exposes no patient identifiers; splits are disjoint by image hash and perceptual duplicate group only.
- Environment: Python 3.11.9 on Windows AMD64, torch 2.4.1+cu121, timm 1.0.32, lightgbm 4.7.0, CUDA available True

## Table 1: partition counts, reported vs this run

| partition | reported_normal | reported_tb | actual_normal | actual_tb | actual_original_normal | actual_original_tb |
|---|---|---|---|---|---|---|
| train | 2640 | 2640 | 1960 | 1960 | 1960 | 392 |
| val | 660 | 660 | 420 | 84 | 420 | 84 |
| test | 700 | 700 | 700 | 140 | 700 | 140 |
| calib (not in paper) | — | — | 420 | 84 | 420 | 84 |

## Table 2: published vs count-derived vs this run (percent)

| model | metric | published_table2 | derived_from_published_counts | this_run |
|---|---|---|---|---|
| CNN+HOG fusion (proposed) | accuracy | 99.4500 | 99.4300 | 94.7600 |
| CNN+HOG fusion (proposed) | sensitivity | 99.1000 | 99.7100 | 100 |
| CNN+HOG fusion (proposed) | specificity | 99.8400 | 99.1400 | 93.7100 |
| CNN+HOG fusion (proposed) | precision | 99.4500 | 99.1500 | 76.0900 |
| CNN+HOG fusion (proposed) | f1 | 99.3500 | 99.4300 | 86.4200 |
| HOG | accuracy | 98.4300 | 98.4300 | 92.5000 |
| HOG | sensitivity | 98.1700 | 99.5700 | 97.1400 |
| HOG | specificity | 99.7000 | 97.2900 | 91.5700 |
| HOG | precision | 98.4300 | 97.3500 | 69.7400 |
| HOG | f1 | 98.4300 | 98.4500 | 81.1900 |
| ConvNeXt V2 | accuracy | 98.7100 | 98.7100 | 94.0500 |
| ConvNeXt V2 | sensitivity | 98.5200 | 99.1400 | 100 |
| ConvNeXt V2 | specificity | 99.6900 | 98.2900 | 92.8600 |
| ConvNeXt V2 | precision | 98.8400 | 98.3000 | 73.6800 |
| ConvNeXt V2 | f1 | 98.7000 | 98.7200 | 84.8500 |
| NFNet-F0 | accuracy | 97.6400 | 97.6400 | 93.2100 |
| NFNet-F0 | sensitivity | 97.3600 | 97.5700 | 100 |
| NFNet-F0 | specificity | 99.4000 | 97.7100 | 91.8600 |
| NFNet-F0 | precision | 97.6300 | 97.7100 | 71.0700 |
| NFNet-F0 | f1 | 97.5700 | 97.6400 | 83.0900 |
| EdgeNeXt-Small | accuracy | 97.8000 | 97.7900 | 97.6200 |
| EdgeNeXt-Small | sensitivity | 97.2600 | 97.5700 | 100 |
| EdgeNeXt-Small | specificity | 99.4000 | 98 | 97.1400 |
| EdgeNeXt-Small | precision | 98.0400 | 97.9900 | 87.5000 |
| EdgeNeXt-Small | f1 | 97.5800 | 97.7800 | 93.3300 |
| Inception V3 | accuracy | 96.1100 | 96.1400 | 92.2600 |
| Inception V3 | sensitivity | 97.2600 | 96.2900 | 99.2900 |
| Inception V3 | specificity | 99.4000 | 96 | 90.8600 |
| Inception V3 | precision | 96.4800 | 96.0100 | 68.4700 |
| Inception V3 | f1 | 97.5800 | 96.1500 | 81.0500 |

## Extended diagnostic metrics (test set)

| model | TN | FP | FN | TP | accuracy | accuracy_95ci | sensitivity | sensitivity_95ci | specificity | specificity_95ci | precision | npv | f1 | f1_macro | balanced_accuracy | lr_positive | lr_negative | mcc | auroc | average_precision | brier_raw | brier_calibrated | ece_raw | ece_calibrated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CNN+HOG fusion (proposed) | 656 | 44 | 0 | 140 | 94.7600 | [93.04, 96.08] | 100 | [97.33, 100.00] | 93.7100 | [91.67, 95.28] | 76.0900 | 100 | 86.4200 | 91.5900 | 96.8600 | 15.9091 | 0.0000 | 0.8444 | 0.9999 | 0.9994 | 0.0058 | 0.0035 | 0.0069 | 0.0024 |
| HOG | 641 | 59 | 4 | 136 | 92.5000 | [90.52, 94.09] | 97.1400 | [92.88, 98.88] | 91.5700 | [89.28, 93.41] | 69.7400 | 99.3800 | 81.1900 | 88.2600 | 94.3600 | 11.5254 | 0.0312 | 0.7831 | 0.9847 | 0.9594 | 0.0318 | 0.0297 | 0.0280 | 0.0174 |
| ConvNeXt V2 | 650 | 50 | 0 | 140 | 94.0500 | [92.24, 95.46] | 100 | [97.33, 100.00] | 92.8600 | [90.71, 94.54] | 73.6800 | 100 | 84.8500 | 90.5700 | 96.4300 | 14.0000 | 0.0000 | 0.8272 | 0.9999 | 0.9993 | 0.0058 | 0.0035 | 0.0069 | 0.0021 |
| NFNet-F0 | 643 | 57 | 0 | 140 | 93.2100 | [91.31, 94.73] | 100 | [97.33, 100.00] | 91.8600 | [89.60, 93.66] | 71.0700 | 100 | 83.0900 | 89.4200 | 95.9300 | 12.2807 | 0.0000 | 0.8080 | 0.9997 | 0.9989 | 0.0031 | 0.0048 | 0.0038 | 0.0112 |
| EdgeNeXt-Small | 680 | 20 | 0 | 140 | 97.6200 | [96.35, 98.45] | 100 | [97.33, 100.00] | 97.1400 | [95.63, 98.14] | 87.5000 | 100 | 93.3300 | 95.9400 | 98.5700 | 35.0000 | 0.0000 | 0.9220 | 0.9998 | 0.9992 | 0.0047 | 0.0061 | 0.0048 | 0.0086 |
| Inception V3 | 636 | 64 | 1 | 139 | 92.2600 | [90.26, 93.88] | 99.2900 | [96.07, 99.87] | 90.8600 | [88.49, 92.78] | 68.4700 | 99.8400 | 81.0500 | 88.0900 | 95.0700 | 10.8594 | 0.0079 | 0.7847 | 0.9961 | 0.9879 | 0.0132 | 0.0124 | 0.0125 | 0.0089 |

## Paired comparisons (fusion vs baselines)

| comparison | mcnemar_b | mcnemar_c | mcnemar_p | mcnemar_p_holm | delong_auc_diff | delong_p | delong_p_holm | acc_diff_pp | acc_diff_95ci_pp | auroc_diff_95ci |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN+HOG fusion (proposed) vs HOG | 53 | 34 | 0.0530 | 0.1590 | 0.0152 | 0.0117 | 0.0586 | 2.2619 | [0.24, 4.40] | [0.0051, 0.0278] |
| CNN+HOG fusion (proposed) vs ConvNeXt V2 | 8 | 2 | 0.1094 | 0.2188 | 0.0000 | 0.3419 | 1 | 0.7143 | [0.00, 1.43] | [-0.0000, 0.0002] |
| CNN+HOG fusion (proposed) vs NFNet-F0 | 44 | 31 | 0.1654 | 0.2188 | 0.0002 | 0.5104 | 1 | 1.5476 | [-0.48, 3.57] | [-0.0027, 0.0000] |
| CNN+HOG fusion (proposed) vs EdgeNeXt-Small | 12 | 36 | 0.0007 | 0.0036 | 0.0000 | 0.7374 | 1 | -2.8571 | [-4.40, -1.31] | [-0.0020, 0.0029] |
| CNN+HOG fusion (proposed) vs Inception V3 | 47 | 26 | 0.0186 | 0.0745 | 0.0038 | 0.0910 | 0.3642 | 2.5000 | [0.48, 4.29] | [-0.0006, 0.0157] |

## LightGBM hyperparameters and frozen thresholds

| model | n_features | sampling | learning_rate | max_depth | num_leaves | min_data_in_leaf | feature_fraction | lambda_l2 | max_rounds | best_iteration | scale_pos_weight | threshold | threshold_target_met |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CNN+HOG fusion (proposed) | 4548 | goss | 0.0853 | 11 | 40 | 51 | 0.8680 | 0.0960 | 1005 | 154 | 1 | 0.0606 | True |
| HOG | 3780 | goss | 0.0514 | 9 | 48 | 43 | 0.7520 | 3.8590 | 1068 | 490 | 1 | 0.1333 | True |
| ConvNeXt V2 | 768 | goss | 0.0853 | 11 | 40 | 51 | 0.8680 | 0.0960 | 1005 | 200 | 1 | 0.0541 | True |
| NFNet-F0 | 3072 | goss | 0.0595 | 11 | 61 | 78 | 0.7490 | 1.7050 | 842 | 359 | 1 | 0.0588 | True |
| EdgeNeXt-Small | 304 | goss | 0.0658 | 8 | 47 | 55 | 0.8060 | 2.8060 | 773 | 275 | 1 | 0.2000 | True |
| Inception V3 | 2048 | goss | 0.0742 | 11 | 57 | 48 | 0.8220 | 2.6510 | 440 | 117 | 1 | 0.1000 | True |

## CNN backbones

| backbone | timm_name | pretrained | input_px | embedding_dim | trainable_params | total_params | epochs_run | best_epoch | train_seconds | gradcam_layer |
|---|---|---|---|---|---|---|---|---|---|---|
| ConvNeXt V2 | convnextv2_tiny.fcmae_ft_in22k_in1k | True | 224 | 768 | 18489218 | 27868034 | 3 | 3 | 228.5000 | stages.3 |
| EdgeNeXt-Small | edgenext_small.usi_in1k | True | 224 | 304 | 3155986 | 5282442 | 3 | 1 | 226.1600 | stages.3 |
| Inception V3 | inception_v3.tv_in1k | True | 224 | 2048 | 13488898 | 21789666 | 3 | 3 | 231.2300 | Mixed_7c |
| NFNet-F0 | dm_nfnet_f0.dm_in1k | True | 224 | 3072 | 31018757 | 68422430 | 3 | 1 | 361.9400 | final_conv |

## Exemplar and error case ids (deterministic selection)

| model | TN | TP | FP | FN |
|---|---|---|---|---|
| CNN+HOG fusion (proposed) | orig:TB_Chest_Radiography_Database/Normal/Normal-1002.png | orig:TB_Chest_Radiography_Database/Tuberculosis/Tuberculosis-106.png | orig:TB_Chest_Radiography_Database/Normal/Normal-1010.png | - |
| HOG | orig:TB_Chest_Radiography_Database/Normal/Normal-1002.png | orig:TB_Chest_Radiography_Database/Tuberculosis/Tuberculosis-106.png | orig:TB_Chest_Radiography_Database/Normal/Normal-1034.png | orig:TB_Chest_Radiography_Database/Tuberculosis/Tuberculosis-116.png |
| ConvNeXt V2 | orig:TB_Chest_Radiography_Database/Normal/Normal-1002.png | orig:TB_Chest_Radiography_Database/Tuberculosis/Tuberculosis-106.png | orig:TB_Chest_Radiography_Database/Normal/Normal-1010.png | - |
| NFNet-F0 | orig:TB_Chest_Radiography_Database/Normal/Normal-1002.png | orig:TB_Chest_Radiography_Database/Tuberculosis/Tuberculosis-106.png | orig:TB_Chest_Radiography_Database/Normal/Normal-1034.png | - |
| EdgeNeXt-Small | orig:TB_Chest_Radiography_Database/Normal/Normal-1002.png | orig:TB_Chest_Radiography_Database/Tuberculosis/Tuberculosis-106.png | orig:TB_Chest_Radiography_Database/Normal/Normal-1034.png | - |
| Inception V3 | orig:TB_Chest_Radiography_Database/Normal/Normal-1002.png | orig:TB_Chest_Radiography_Database/Tuberculosis/Tuberculosis-106.png | orig:TB_Chest_Radiography_Database/Normal/Normal-1010.png | orig:TB_Chest_Radiography_Database/Tuberculosis/Tuberculosis-528.png |

## Test metrics by upstream source

| model | source | n | n_tb | accuracy | sensitivity | specificity | auroc |
|---|---|---|---|---|---|---|---|
| CNN+HOG fusion (proposed) | Belarus TB portal | 60 | 60 | 100 | 100 | — | — |
| CNN+HOG fusion (proposed) | RSNA pneumonia challenge | 609 | 0 | 93.6000 | — | 93.6000 | — |
| CNN+HOG fusion (proposed) | Shenzhen/Montgomery (Jaeger 2014) | 171 | 80 | 97.0800 | 100 | 94.5100 | 1 |
| HOG | Belarus TB portal | 60 | 60 | 95 | 95 | — | — |
| HOG | RSNA pneumonia challenge | 609 | 0 | 91.7900 | — | 91.7900 | — |
| HOG | Shenzhen/Montgomery (Jaeger 2014) | 171 | 80 | 94.1500 | 98.7500 | 90.1100 | 0.9909 |
| ConvNeXt V2 | Belarus TB portal | 60 | 60 | 100 | 100 | — | — |
| ConvNeXt V2 | RSNA pneumonia challenge | 609 | 0 | 92.7800 | — | 92.7800 | — |
| ConvNeXt V2 | Shenzhen/Montgomery (Jaeger 2014) | 171 | 80 | 96.4900 | 100 | 93.4100 | 1 |
| NFNet-F0 | Belarus TB portal | 60 | 60 | 100 | 100 | — | — |
| NFNet-F0 | RSNA pneumonia challenge | 609 | 0 | 91.6300 | — | 91.6300 | — |
| NFNet-F0 | Shenzhen/Montgomery (Jaeger 2014) | 171 | 80 | 96.4900 | 100 | 93.4100 | 0.9997 |
| EdgeNeXt-Small | Belarus TB portal | 60 | 60 | 100 | 100 | — | — |
| EdgeNeXt-Small | RSNA pneumonia challenge | 609 | 0 | 97.0400 | — | 97.0400 | — |
| EdgeNeXt-Small | Shenzhen/Montgomery (Jaeger 2014) | 171 | 80 | 98.8300 | 100 | 97.8000 | 0.9999 |
| Inception V3 | Belarus TB portal | 60 | 60 | 100 | 100 | — | — |
| Inception V3 | RSNA pneumonia challenge | 609 | 0 | 90.3100 | — | 90.3100 | — |
| Inception V3 | Shenzhen/Montgomery (Jaeger 2014) | 171 | 80 | 96.4900 | 98.7500 | 94.5100 | 0.9966 |

## Source-only shortcut baseline (no pixels used)

| rule | accuracy | sensitivity | specificity | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|
| TB iff the source's training images are majority TB | 89.1700 | 100 | 87 | 609 | 91 | 0 | 140 |
