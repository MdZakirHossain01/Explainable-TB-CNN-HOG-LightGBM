# Figure and table map

Every data-bearing figure is generated from persisted artifacts by the command shown. Paths are
relative to the run directory (`outputs/<run_id>/`) unless marked `audit/` (`outputs/audit/`) or
`docs/figures/`.

| Article | Generated output | Command | Source type |
|---|---|---|---|
| Fig. 1 leaf-wise boosting | `docs/figures/diagram_leafwise_vs_levelwise.{png,svg}` | `diagrams` | schematic |
| Fig. 2 pipeline | `docs/figures/diagram_pipeline.*` | `diagrams` | schematic (BM3D, not median) |
| Fig. 3 architecture | `docs/figures/diagram_proposed_architecture.*` (measured shapes) | `diagrams` | measured |
| — backbone topologies | `docs/figures/diagram_backbone_<cnn>.*` | `diagrams` | measured |
| — HOG pipeline | `docs/figures/diagram_hog_pipeline.*` | `diagrams` | schematic |
| Figs. 4-9 (a, b) curves | `figures/cnn_curves_<cnn>.*` (CNN epochs), `figures/boosting_curves_<model>.*` (boosting rounds) | `figures` | run |
| Figs. 4-9 (c) confusion | `figures/confusion_<model>.*` | `figures` | run |
| Figs. 4-9 (c), published | `audit/figures/published_confusion_<model>.*` | `audit-paper` | derived_from_published_counts |
| Fig. 10 Grad-CAM | `figures/gradcam_montage.*` | `figures` | run |
| Fig. 11 ROC | `figures/roc_fusion.*`, `figures/roc_all_models.*` | `figures` | run |
| — PR curves | `figures/pr_all_models.*` | `figures` | run |
| — reliability | `figures/reliability_<model>.*` | `figures` | run |
| — threshold trade-off | `figures/threshold_tradeoff_fusion.*` | `figures` | run (exploratory) |
| — metric bars + Wilson CI | `figures/metric_bars_wilson.*` | `figures` | run |
| — paired effects | `figures/forest_accuracy.*`, `figures/forest_auroc.*` | `figures` | extension |
| — Table 2 vs counts heat map | `audit/figures/audit_table2_minus_counts.*` | `audit-paper` | derived_from_published_counts |
| Table 1 | `tables/table1_counts.{csv,json,tex}` | `tables` | run vs published |
| Table 2 | `tables/table2_three_way.*` (published / count-derived / this run) | `tables` | mixed, labelled per column |
| — extended diagnostics | `tables/extended_metrics.*` | `tables` | run |
| — paired tests | `tables/paired_tests.*` | `tables` | extension |
| — hyperparameters, thresholds | `tables/lightgbm_hyperparameters.*` | `tables` | run |
| — CNN backbones | `tables/cnn_backbones.*` | `tables` | run |
| — per-source metrics | `tables/source_stratified.*`, `tables/source_shortcut.*` | `tables` | extension |
| — audit tables | `audit/tables/audit_*.{csv,json,tex}` | `audit-paper` | derived_from_published_counts |
| Printable report | `main.tex` + `references.bib` (run and `audit/`) | `report`, `audit-paper` | — |
