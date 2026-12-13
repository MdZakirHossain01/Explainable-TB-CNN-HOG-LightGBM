# Data

Images are **not** stored in this repository.

```bash
# official Kaggle endpoint; credentials from KAGGLE_USERNAME/KAGGLE_KEY or ~/.kaggle/kaggle.json
python -m tb_screening.cli download-data --data-dir data/raw
# or extract a manually downloaded archive into data/raw and pass --data-dir data/raw
```

Expected layout (Kaggle release, version 3): `data/raw/TB_Chest_Radiography_Database/Normal/*.png`
(3,500) and `.../Tuberculosis/*.png` (700), plus `Normal.metadata.xlsx` and
`Tuberculosis.metadata.xlsx` (per-image upstream source URLs). The dataset description states
that 2,800 further TB images are available only from the NIAID TB Portal under agreement.

`prepare-data` writes the manifest, exclusions, duplicate report and split counts to
`outputs/<run_id>/manifests/`, never to this folder. See `docs/DATASET_CARD.md`.
