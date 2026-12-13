# Security and data handling

- **Credentials.** Kaggle credentials are read only from `KAGGLE_USERNAME`/`KAGGLE_KEY` or
  `~/.kaggle/kaggle.json`; they are never printed, logged, written or committed. GitHub access
  should use `gh auth login` with a fresh, least-privilege credential entered outside chat and
  outside the repository. Never embed tokens in remote URLs.
- **Untrusted archives.** Dataset archives are extracted by `safe_extract`, which rejects
  absolute paths and `..` components, skips non-image/non-metadata files and caps member size.
  Nothing inside an archive is executed.
- **Untrusted serialisation.** Models are stored as LightGBM text, JSON (calibrators,
  thresholds) and `safetensors` (CNN weights). Feature tables load with `allow_pickle=False`.
  No pickle is ever deserialised.
- **Patient data.** Do not commit radiographs, manifests derived from restricted data, or any
  identifiers. `data/` and `outputs/` are Git-ignored.
- **Clinical use.** This is research software. It is not a medical device and must not be used
  for diagnosis or patient management.

Report security issues privately to the repository maintainer rather than in a public issue.
