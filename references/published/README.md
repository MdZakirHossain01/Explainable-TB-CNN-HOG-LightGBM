# Published reference numbers

Values in this folder are **transcribed from the published article** (Islam et al., *Discover
Artificial Intelligence* 6:409, 2026, doi:10.1007/s44163-026-01109-2). They are
`published_reference` data, **not reproduced results**. Page numbers refer to the 26-page PDF.

| File | Content | Source |
|---|---|---|
| `table2_reported.csv` | Table 2 point estimates and 95% Wilson intervals (percent) | p. 15 |
| `confusion_counts_reported.csv` | TN/FP/FN/TP for each model (rows actual Normal/TB, columns predicted Normal/TB) | Figs. 4-9, Sections 3.2-3.6 |
| `prose_reported.csv` | Metrics stated in the abstract and Sections 3.1-3.6 | pp. 1, 14, 16 |
| `reference_metrics.json` | Table 1 counts, calibration claims, AUROC, search space, HOG settings | pp. 5, 8, 11, 14, 21 |

Table 2, the prose and the confusion matrices disagree with one another. Each source is kept
separately and unmodified; `tb-screening audit-paper` quantifies the disagreements. Two typographic
defects in printed Table 2 (missing brackets in two CI cells) were normalised to numbers only.
