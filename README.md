# Explainable TB screening: CNN + HOG texture + LightGBM (reproduction and validation)

A Python research reproduction and validation repository for the published CNN–HOG–LightGBM tuberculosis screening study, intended for maintenance by Md Zakir Hossain (Grand Canyon University). The repository emphasizes statistical validation, ROC and calibration analysis, figure and table consistency, and transparent implementation of the proposed pipeline and comparison models. These materials are a new reconstruction from the publication unless original artifacts are supplied and verified.

**Article.** Islam M.M., Zerine I., Hossain M.Z., Khan M.A.U., Shekhor K.C., Islam M., Wata C.
*Combining semantic CNN and HOG texture with LightGBM for explainable tuberculosis detection.*
Discover Artificial Intelligence **6**, 409 (2026). [doi:10.1007/s44163-026-01109-2](https://doi.org/10.1007/s44163-026-01109-2)

> **Research use only.** Not a medical device. Nothing here has been validated for clinical use.

## Md Zakir Hossain — published research contributions

The article's author-contribution statement (p. 24) credits Md Zakir Hossain **jointly with
Kallol Chakraborty Shekhor and Mazharul Islam** with peer-review-stage statistical validation
(Wilson confidence intervals), ROC and calibration analyses (ECE/Brier), figure/table consistency
checks, equation/typographical corrections and manuscript restructuring to address reviewer
comments. The CNN-HOG design, preprocessing and core experiments are credited to Md Mainul Islam;
data curation, HOG and Grad-CAM to Ismoth Zerine; LightGBM optimisation, calibration and
ablations to Mohammad Aman Ullah Khan; supervision to Chala Wata (corresponding author).
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the full statement and for what this repository
newly contains.

![Proposed architecture](docs/figures/diagram_proposed_architecture.png)

## What is in the repository

| Component | Where |
|---|---|
| Full pipeline: BM3D -> CLAHE -> normalisation, HOG, four stock CNN backbones, concatenation fusion, LightGBM (GOSS, EFB, leaf-wise), isotonic calibration, frozen threshold, Grad-CAM | `src/tb_screening/` |
| Leakage-safe data protocol: duplicate audit, group-aware splits, train-only augmentation with lineage, leakage assertions | `src/tb_screening/data/` |
| Published-number audit (runs with no data) | `tb-screening audit-paper` |
| Statistics: Wilson CIs, exact McNemar, DeLong, paired bootstrap, Holm, ECE/Brier, per-source analysis | `src/tb_screening/evaluation/` |
| Figures, architecture diagrams, CSV/JSON/LaTeX tables, Markdown and LaTeX reports, artifact hashes | `src/tb_screening/visualization/`, `src/tb_screening/reporting/` |
| Documentation | `docs/` (methodology, dataset and model cards, decisions, traceability, statistics, limitations) |

### The six models (article Table 2)

| id | Representation | Classifier |
|---|---|---|
| `fusion` (proposed) | CNN pre-logits ‖ HOG (3,780-d) | LightGBM |
| `hog` | HOG only | LightGBM |
| `convnextv2` | ConvNeXt V2 (tiny) | LightGBM |
| `nfnet_f0` | NFNet-F0 | LightGBM |
| `edgenext_small` | EdgeNeXt-Small | LightGBM |
| `inceptionv3` | Inception V3 | LightGBM |

## Installation

Python 3.10-3.12. Install PyTorch first for your platform, then the package:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
# exact versions used for the reported runs: requirements.lock
# GPU (used for CNN fine-tuning in the reported run; driver CUDA 12.2):
#   pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
```

## Quick start

```bash
# 1. Audit the published numbers (no data, seconds)
python -m tb_screening.cli audit-paper --out outputs/audit

# 2. End-to-end CPU smoke test on SYNTHETIC images (no downloads, random-init backbones)
python -m tb_screening.cli smoke --config configs/smoke.yaml

# 3. Real data: official Kaggle endpoint (credentials: KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle)
python -m tb_screening.cli download-data --data-dir data/raw
python scripts/run_experiments.py --config configs/leakage_safe.yaml --data-dir data/raw
#   or step by step:
python -m tb_screening.cli prepare-data --config configs/leakage_safe.yaml --data-dir data/raw
python -m tb_screening.cli train --config configs/leakage_safe.yaml --models all
python -m tb_screening.cli evaluate --run-dir outputs/<run_id>
python -m tb_screening.cli figures  --run-dir outputs/<run_id>
python -m tb_screening.cli tables   --run-dir outputs/<run_id>
python scripts/post_hoc_analysis.py --run-dir outputs/<run_id>   # fusion feature-group share, 0.5-cutoff view
#   the reported run used: --config configs/kaggle_reduced.yaml
python -m tb_screening.cli report   --run-dir outputs/<run_id>

# Architecture diagrams from instantiated models
python -m tb_screening.cli diagrams --config configs/leakage_safe.yaml --out docs/figures

# Quality gates
ruff check . && ruff format --check .
pytest --cov=tb_screening --cov-report=term-missing
```

`evaluate` refuses to run if a model is not frozen, if any frozen file, feature table or the
manifest changed after freezing, or if predictions do not cover every test image exactly once.

## Dataset and split caveat

Kaggle *TB Chest Radiography Database* v3: **3,500 Normal + 700 TB** public images (2,800 more TB
images require a NIAID agreement). Details in [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

1. **The published split cannot be rebuilt from this release.** Table 1 needs 700 TB test images
   plus 490 TB development originals (1,190 TB). The release has 700.
2. **The published validation split cannot have been original-only** (Section 2.4): 660 TB
   validation images cannot come from 490 TB originals; Section 2.1 says the augmented pool was
   split 80/20, so augmented siblings could sit in training and validation.
3. **Strong source confounding.** 3,094 of 3,500 Normal images come from the RSNA pneumonia
   challenge (no TB); 306 of 700 TB images come from the Belarus portal (no Normal). Only the
   Shenzhen/Montgomery collection holds both classes. Every run reports per-source metrics and a
   source-only baseline that never looks at pixels.
4. **No patient ids.** Splits are grouped by exact and confirmed near duplicates (3 exact and
   10 near-duplicate TB pairs found); patient disjointness cannot be established.

The `leakage_safe` protocol reserves an original-only test set first (20% per class, by group),
then validation and calibration partitions, augments training only, and asserts no leakage.
`paper_reconstruction` replays the authors' split only if their manifest is supplied; without it
the split is recorded as unrecoverable.

## Published-number audit (source type: `derived_from_published_counts`)

`audit-paper` recomputes everything that can be recomputed from the printed numbers:

| Check | Result |
|---|---|
| Table 2 cells that disagree with the published confusion matrices (Figs. 4-9) | **27 of 30** |
| Table 2 accuracy / sensitivity / specificity values not attainable as k/1400 or k/700 | **15 of 18** |
| Table 2 rows violating accuracy = (sensitivity + specificity)/2, required on a 700/700 test set | **6 of 6** |
| Rows whose F1 is not the harmonic mean of the printed precision and sensitivity | **6 of 6** |
| Inception V3 row identical to EdgeNeXt-Small row (sensitivity, F1, specificity and their CIs) | **yes** |
| Baseline prose metrics (Sections 3.2-3.6) consistent with the confusion counts | **60 of 60** |
| Fusion headline metrics (abstract, Section 3.1) consistent with Fig. 4 counts | **0 of 5** |
| Wilson intervals recomputed from the printed point estimates | **18 of 18 reproduce** |

Fusion model, Fig. 4 counts (TN 694, FP 6, FN 2, TP 698) versus printed values:

| Metric | Printed (abstract, Table 2) | From Fig. 4 counts |
|---|---:|---:|
| Accuracy | 99.45 | 99.43 |
| Precision | 99.45 | 99.15 |
| Sensitivity | 99.10 | 99.71 |
| Specificity | 99.84 | 99.14 |
| F1 | 99.35 | 99.43 |

The Wilson interval arithmetic in Table 2 is correct for the point estimates it was applied to;
the inconsistency lies in the point estimates. ECE/Brier improvements and AUROC = 1.00 cannot be
checked without per-image scores. Method-description issues found while implementing (Eq. 6 sign,
Eq. 8 definition of Z, Figure 2 "median" vs BM3D, unnamed fusion backbone, "epochs" for the
HOG-only model) are listed in the generated `outputs/audit/audit_report.md`.

## Reproduction run results (source type: `reproduction_run`)

One run on the public Kaggle dataset (v3: 3,500 Normal, 700 TB) under the `leakage_safe`
protocol with the reduced compute budget in `configs/kaggle_reduced.yaml` (224 px, 3 CNN epochs,
10 LightGBM trials per variant, faster BM3D profile; RTX 3050 6 GB; the train step took 46 min
once preprocessing and HOG were cached). Every artifact is in [`results/kaggle_reduced-7e0e953b43c7/`](results/kaggle_reduced-7e0e953b43c7/)
and is regenerated by `scripts/run_experiments.py` plus `scripts/post_hoc_analysis.py`.
**These are new results on a different split and smaller test set; they are not the published
numbers and do not validate them.**

Test set: 840 untouched originals (700 Normal, 140 TB). Primary operating point: the threshold
frozen on the separate calibration split as the highest sensitivity with specificity ≥ 0.90 (a
screening rule, so it trades specificity for sensitivity).

| Model | TP | FN | FP | TN | Accuracy | Sensitivity | Specificity | F1 (TB) | MCC | AUROC | ECE (calibrated) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN+HOG fusion (proposed, ConvNeXt V2 branch) | 140 | 0 | 44 | 656 | 94.76 | 100.00 | 93.71 | 86.42 | 0.844 | 0.9999 | 0.0024 |
| HOG + LightGBM | 136 | 4 | 59 | 641 | 92.50 | 97.14 | 91.57 | 81.19 | 0.783 | 0.9847 | 0.0174 |
| ConvNeXt V2 + LightGBM | 140 | 0 | 50 | 650 | 94.05 | 100.00 | 92.86 | 84.85 | 0.827 | 0.9999 | 0.0021 |
| NFNet-F0 + LightGBM | 140 | 0 | 57 | 643 | 93.21 | 100.00 | 91.86 | 83.09 | 0.808 | 0.9997 | 0.0112 |
| EdgeNeXt-Small + LightGBM | 140 | 0 | 20 | 680 | **97.62** | 100.00 | **97.14** | **93.33** | **0.922** | 0.9998 | 0.0086 |
| Inception V3 + LightGBM | 139 | 1 | 64 | 636 | 92.26 | 99.29 | 90.86 | 81.05 | 0.785 | 0.9961 | 0.0089 |

Percentages; AUROC from the raw LightGBM score. Wilson intervals for every proportion are in
`results/.../tables/extended_metrics.csv`.

Paired tests, fusion versus each baseline on the same 840 images (Holm-adjusted over five):

| Comparator | Δ accuracy (bootstrap 95% CI) | McNemar (fusion-only / comparator-only correct) | p (Holm) | DeLong Δ AUROC | p (Holm) |
|---|---|---|---:|---:|---:|
| HOG | +2.26 [+0.24, +4.40] | 53 / 34 | 0.159 | +0.0152 | 0.059 |
| ConvNeXt V2 | +0.71 [0.00, +1.43] | 8 / 2 | 0.219 | +0.0000 | 1.000 |
| NFNet-F0 | +1.55 [−0.48, +3.57] | 44 / 31 | 0.219 | +0.0002 | 1.000 |
| EdgeNeXt-Small | **−2.86 [−4.40, −1.31]** | 12 / 36 | **0.004** | +0.0000 | 1.000 |
| Inception V3 | +2.50 [+0.48, +4.29] | 47 / 26 | 0.075 | +0.0038 | 0.364 |

What the run shows:

1. **The fusion advantage is not reproduced.** At the frozen operating point the CNN-only
   EdgeNeXt model is significantly more accurate than the fusion model (McNemar, Holm p = 0.004);
   no comparison favours fusion after Holm correction.
2. **HOG contributes almost nothing to the fused model.** In the frozen fusion booster the 3,780
   HOG columns carry 0.002% of the split gain (5 of 457 splits); the 768 ConvNeXt V2 columns carry
   the rest (`reports/post_hoc.json`). Fusion and ConvNeXt V2 differ on 10 of 840 test decisions.
3. **Ranking is near perfect; the operating point drives the errors.** AUROC is ≥ 0.996 for every
   CNN model. At a pre-specified 0.5 cutoff on the calibrated probability (descriptive only, not
   tuned on test) fusion scores TP 138 / FN 2 / FP 1 / TN 699 (accuracy 99.64%), identical to
   ConvNeXt V2 alone.
4. **The task is confounded by image source.** A rule that never looks at pixels ("TB iff the
   image's source collection is mostly TB in training") reaches accuracy 89.17%, sensitivity
   100% and specificity 87.00% on the same test set (`tables/source_shortcut.csv`). Only the
   Shenzhen/Montgomery collection holds both classes; on its 171 test images fusion reaches
   97.08% accuracy (sensitivity 100%, specificity 94.51%). In the Grad-CAM montage generated
   locally (not committed because it embeds dataset images), the ConvNeXt V2 map for the example
   TB film peaks on a corner film marker rather than the lungs: one image, no faithfulness test,
   but consistent with a shortcut.

![Accuracy, sensitivity and specificity with Wilson intervals](results/kaggle_reduced-7e0e953b43c7/figures/metric_bars_wilson.png)

![ROC curves, all six models](results/kaggle_reduced-7e0e953b43c7/figures/roc_all_models.png)

## Statistical validation

Per model: confusion counts, accuracy, precision, sensitivity, specificity, F1 (TB and macro),
FPR, FNR, NPV, balanced accuracy, LR+, LR−, MCC, AUROC, average precision, Brier and ECE before
and after isotonic calibration, all with Wilson 95% intervals where they apply. Fusion versus
each baseline: exact McNemar, DeLong, paired class-stratified bootstrap CIs for differences, and
Holm correction over the five planned comparisons. Details:
[docs/STATISTICAL_ANALYSIS.md](docs/STATISTICAL_ANALYSIS.md).

## Figures and tables

Every figure is generated from saved artifacts; see
[docs/FIGURE_TABLE_MAP.md](docs/FIGURE_TABLE_MAP.md) for the mapping to the article.

| | |
|---|---|
| ![Pipeline](docs/figures/diagram_pipeline.png) | ![Leaf-wise growth](docs/figures/diagram_leafwise_vs_levelwise.png) |
| ![HOG](docs/figures/diagram_hog_pipeline.png) | ![ConvNeXt V2](docs/figures/diagram_backbone_convnextv2.png) |

## Documentation

[Methodology](docs/METHODOLOGY.md) · [Reproduction decisions](docs/REPRODUCTION_DECISIONS.md) ·
[Source traceability](docs/SOURCE_TRACEABILITY.md) · [Dataset card](docs/DATASET_CARD.md) ·
[Model card](docs/MODEL_CARD.md) · [Statistical analysis](docs/STATISTICAL_ANALYSIS.md) ·
[Limitations](docs/LIMITATIONS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) ·
[Security](SECURITY.md)

## Limitations

Single public source with heavy source confounding, binary TB/Normal labels without
microbiological confirmation, no patient ids, no external validation, heavy minority-class
augmentation, and Grad-CAM that explains the CNN branch rather than the LightGBM decision.
The reconstruction fills settings the article leaves unstated; the reproduction run used a
reduced compute budget (`configs/kaggle_reduced.yaml`). See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Citation

Please cite the article (also in [CITATION.cff](CITATION.cff) and [references.bib](references.bib)):

```bibtex
@article{islam2026cnn_hog_tb,
  author  = {Islam, Md Mainul and Zerine, Ismoth and Hossain, Md Zakir and
             Khan, Mohammad Aman Ullah and Shekhor, Kallol Chakraborty and
             Islam, Mazharul and Wata, Chala},
  title   = {Combining semantic {CNN} and {HOG} texture with {LightGBM} for explainable
             tuberculosis detection},
  journal = {Discover Artificial Intelligence},
  year    = {2026},
  volume  = {6},
  pages   = {409},
  doi     = {10.1007/s44163-026-01109-2}
}
```

and the dataset: Rahman T. et al., IEEE Access 8:191586 (2020), doi:10.1109/ACCESS.2020.3031384.

## License

No licence has been chosen yet; until the maintainer adds one, default copyright applies to the
code. The dataset and pretrained weights are not redistributed and keep their own terms
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The article is CC BY 4.0.

## Maintainer

Md Zakir Hossain ([@MdZakirHossain01](https://github.com/MdZakirHossain01)), Grand Canyon University.
