# Dataset card: TB Chest Radiography Database (Kaggle)

| Field | Value |
|---|---|
| Name | Tuberculosis (TB) Chest X-ray Database |
| Kaggle id | `tawsifurrahman/tuberculosis-tb-chest-xray-dataset`, version 3 |
| Citation | Rahman T. et al., IEEE Access 8:191586-191601 (2020), doi:10.1109/ACCESS.2020.3031384 |
| Licence (Kaggle) | "Data files © Original Authors" — not redistributed here |
| Archive checked | `archive.zip`, 695,602,161 bytes, SHA-256 `8f0964296531f2a88b84b8df0ab97d4bb7eb72b74a86291d2515529e68302489` (downloaded 13 Dec 2026 from the official API endpoint) |
| Classes used | Normal (label 0), Tuberculosis (label 1) |
| Images | 3,500 Normal + 700 TB, all 512x512 8-bit PNG (verified on disk) |
| Patient identifiers | none |
| Per-image metadata | `FILE NAME, FORMAT, SIZE, URL` (URL = upstream collection) |

## Composition by upstream source (from the metadata spreadsheets)

| Upstream collection | Normal | TB |
|---|---:|---:|
| RSNA Pneumonia Detection Challenge (Kaggle) | 3,094 | 0 |
| Shenzhen / Montgomery (Jaeger et al. 2014, PMC4256233) | 406 | 394 |
| Belarus TB portal | 0 | 306 |

**This is the most important fact about the dataset.** 88% of Normal images come from a
collection that contains no TB, and 44% of TB images come from a collection that contains no
Normal. A classifier can therefore score highly by recognising *where an image came from*
(scanner, processing, cropping, text markers) instead of disease. A rule that predicts the
label from the upstream source alone, never looking at pixels, labels Normal for RSNA and TB
for Belarus and gets the 800 Shenzhen/Montgomery images half right; on the full dataset that is
about 90% accuracy. Only the Shenzhen/Montgomery subset contains both classes from one source,
so it is the only within-source test of disease discrimination. `evaluate` reports metrics per
source and the source-only baseline for every run.

## Inventory versus the published study

The dataset description states that only 700 TB images are public; 2,800 more are available
from the NIAID TB Portal under a data-use agreement. The article's Table 1 uses 700 TB images
in the test set **and** 490 further TB originals for development, i.e. 1,190 TB originals.
That split cannot be built from the release the article cites. Either additional TB images
were used and not reported, or the counts do not describe what was done.

## Duplicates (this repository's audit)

Exact (SHA-256) and confirmed near duplicates (256-bit dHash within 20 bits **and** 32x32
thumbnail correlation >= 0.98), on the full release:

- 3 exact duplicate pairs and 10 confirmed near-duplicate pairs, all inside the TB class
  (for example `Tuberculosis-467` to `-470` form one group of four near-identical images);
- 95 hash candidates in total, 4,190 duplicate groups, largest group 4, no label conflicts.

Groups are the unit of splitting, so no duplicate crosses partitions. An image-level random
split, as the article appears to use, would place some of these pairs on both sides.

## Known limitations

No patient ids (patient disjointness cannot be established), labels are image-level
TB/Normal without microbiological confirmation, Normal and TB come largely from different
institutions and countries, and there is no external test set.
