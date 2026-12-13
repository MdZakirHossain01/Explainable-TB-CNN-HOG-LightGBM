# Contributions and provenance

This file separates four things that are easy to conflate: who did the published research,
what original artifacts exist, what this repository newly contains, and who maintains it.

## 1. The published study

Islam M.M., Zerine I., Hossain M.Z., Khan M.A.U., Shekhor K.C., Islam M., Wata C.
*Combining semantic CNN and HOG texture with LightGBM for explainable tuberculosis detection.*
Discover Artificial Intelligence 6, 409 (2026). doi:[10.1007/s44163-026-01109-2](https://doi.org/10.1007/s44163-026-01109-2).
Chala Wata is the corresponding author.

The article's author-contribution statement (p. 24) attributes:

- **Md Mainul Islam**: conceptualization, methodology, software, investigation, visualization,
  original draft, project administration; led the CNN-HOG fusion design, preprocessing
  (BM3D/CLAHE/normalization), feature concatenation and core experiments.
- **Ismoth Zerine**: data curation, software, validation, review/editing; curated the CXR
  subset, managed augmentation and the held-out split, implemented HOG and Grad-CAM,
  reproduced results and performed QA.
- **Mohammad Aman Ullah Khan**: formal analysis, software, validation, visualization,
  review/editing; optimized the LightGBM head, implemented probability calibration, ran
  ablations and analyzed FP/FN cases.
- **Md Zakir Hossain, Kallol Chakraborty Shekhor and Mazharul Islam** (jointly): primarily
  during peer review, statistical validation (Wilson confidence intervals), ROC and calibration
  analyses (ECE/Brier), figure/table consistency checks, equation/typographical corrections and
  manuscript restructuring to address reviewer comments.
- **Chala Wata**: supervision, resources, validation, review/editing; oversaw study design and
  evaluation protocol, clinical guidance, Grad-CAM plausibility assessment, critical revision.

All authors approved the final version. See the article for the authoritative statement.

## 2. Original artifacts

No original code, trained weights, split manifests, augmentation lineage or training logs from
the published study were supplied for this repository. None are included.

## 3. What this repository contains

A **new reconstruction** written from the publication text, equations, tables and figures,
plus new audit and statistical tooling. It was produced with AI-assisted code generation and
reviewed against the article; it is not the code that produced the published numbers.

| Content | Source type |
|---|---|
| `references/published/*` | `published_reference`: values transcribed from the PDF |
| `outputs/audit/*` (generated) | `derived_from_published_counts` |
| `outputs/<run>/*` on the Kaggle data (generated) | `reproduction_run` |
| `outputs/smoke-*/*`, `tests/fixtures` | `synthetic_test`: software checks only |
| Paired tests, bootstrap, DeLong, leakage-safe protocol | `extension`: not part of the article |

Nothing here is evidence that any of this code existed before the repository's first commit.

## 4. Maintenance

The repository is intended for maintenance by Md Zakir Hossain (Grand Canyon University).
Subsequent human review and changes are recorded in the Git history.
