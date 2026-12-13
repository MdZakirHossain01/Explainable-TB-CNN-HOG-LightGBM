# Third-party notices

## Dataset (not redistributed)

TB Chest Radiography Database, Kaggle `tawsifurrahman/tuberculosis-tb-chest-xray-dataset`
(Rahman et al., IEEE Access 8:191586, 2020, doi:10.1109/ACCESS.2020.3031384). Kaggle lists the
licence as "Data files © Original Authors". The images are aggregated from several upstream
collections (see the dataset page). **No image from this dataset is stored in this repository**;
`tb-screening download-data` fetches it to `data/raw/`, which Git ignores. Users must accept the
dataset terms and cite the dataset paper.

## Pretrained weights (not redistributed)

ImageNet-pretrained backbones are downloaded at run time by `timm` from the Hugging Face Hub.
Each carries its own licence (see the `pretrained_cfg` recorded in
`outputs/<run>/checkpoints/<model>/meta.json`). Fine-tuned checkpoints derived from them are
written under `outputs/` and are not committed.

## Software

Runtime dependencies (PyTorch, torchvision, timm, LightGBM, bm3d/bm4d, scikit-image,
scikit-learn, OpenCV, NumPy, SciPy, pandas, Matplotlib, PyYAML, safetensors) are installed from
PyPI under their own licences. Note that the `bm3d`/`bm4d` packages are distributed by their
authors under a licence that restricts commercial use; check it before any non-research use.

## Article

The article is CC BY 4.0. This repository does not copy its figures; all diagrams are drawn by
code. Published numbers are transcribed with page references for audit purposes.
