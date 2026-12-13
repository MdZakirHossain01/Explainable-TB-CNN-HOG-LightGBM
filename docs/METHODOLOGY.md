# Methodology

Research use only. Section numbers refer to the article (Discover Artificial Intelligence 6:409).

## Pipeline

```
radiograph (grayscale)
  -> resize + pad to a square base size           (Section 2.1)
  -> BM3D denoising, sigma estimated on training   (Section 2.3, Eqs. 1-3)
  -> CLAHE                                         (Section 2.2)
  -> [training only] anatomy-preserving augmentation (Section 2.4)
  -> intensity normalisation to [0, 1]
  -> CNN branch: stock timm backbone, partial fine-tuning with a 2-class neural head,
                 pre-logits embedding                                   (Sections 2.7, 2.9)
  -> HOG branch: 64x128 (WxH), 9 orientations, 8x8 cells, 2x2-cell blocks, L2-Hys -> 3780-d
                                                                         (Section 2.7, Eqs. 11-16)
  -> concatenate [CNN || HOG]                                            (Section 2.8)
  -> LightGBM: binary logistic, histogram splits, EFB, GOSS, leaf-wise growth with depth cap,
               early stopping                                            (Section 2.5, Eqs. 4-7)
  -> isotonic calibration on a held-out development partition
  -> fixed threshold chosen to meet a specificity target, frozen before test prediction
  -> Grad-CAM from the CNN branch for explanation only                   (Section 2.6, Eqs. 8-9)
```

## Six variants (Table 2)

| id | Features | Classifier |
|---|---|---|
| `fusion` | CNN (`fusion_cnn`, default ConvNeXt V2) + HOG | LightGBM |
| `hog` | HOG | LightGBM |
| `convnextv2` | ConvNeXt V2 embedding | LightGBM |
| `nfnet_f0` | NFNet-F0 embedding | LightGBM |
| `edgenext_small` | EdgeNeXt-Small embedding | LightGBM |
| `inceptionv3` | Inception V3 embedding | LightGBM |

Every variant uses the same preprocessing, partitions, search budget, early stopping,
calibration and threshold rule, so differences are attributable to the representation.

## Partitions (leakage-safe protocol)

1. Inventory originals; drop unreadable files and label-conflicting duplicate groups.
2. Group by exact hash and confirmed near duplicates (patient id would be used if available).
3. Reserve the test set first (stratified, by group), then validation and calibration
   partitions, then training; all from originals.
4. Offline augmentation creates training children (parent id, seed) to balance classes;
   on-the-fly augmentation is added during CNN fine-tuning.
5. Assert that no sample id, file hash, duplicate group, patient id or augmentation parent
   crosses partitions and that validation, calibration and test contain originals only.

Roles: **train** fits the CNN and LightGBM; **val** early-stops both and selects LightGBM
hyperparameters; **calib** fits the isotonic calibrator and chooses the threshold; **test** is
used once, by frozen models.

## What "frozen" means

`models/<id>/frozen.json` records SHA-256 hashes of the booster, calibrator and threshold, the
hashes of the feature tables used, and the manifest hash. `evaluate` recomputes all of them and
refuses to predict if anything changed, if a model is missing, or if predictions do not cover
every test image exactly once.

## Explanations

Grad-CAM uses gradients of the CNN's own neural class logit at the last spatial block
(`stages.3` for ConvNeXt V2 and EdgeNeXt, `final_conv` for NFNet-F0, `Mixed_7c` for Inception V3).
LightGBM is not differentiable, so the maps explain CNN-branch evidence, not the boosted
decision. The HOG-only column shows HOG orientation energy and is labelled as not Grad-CAM.
TreeSHAP for the boosted head and faithfulness tests are future work, as in the article.
