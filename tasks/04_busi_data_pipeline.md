# 04 — BUSI pipeline: download, ingest, dedup, split, dataset

## Goal
Turn the raw BUSI download into a clean, de-duplicated, stratified dataset with a frozen split file, and expose it as a PyTorch `Dataset`.

## Deliverables
- `data/busi_download.py`: `download(dest) -> Path` with `kagglehub.dataset_download("aryashah2k/breast-ultrasound-images-dataset")`, then locate the folder that contains `benign/`, `malignant/`, `normal/`. If credentials are missing or the network refuses: raise a clear `DatasetUnavailableError`; the CLI writes `BLOCKED.md` with the exact steps (create Kaggle token, set `KAGGLE_USERNAME`/`KAGGLE_KEY` or place `~/.kaggle/kaggle.json`, rerun `make data`) and exits non-zero. Never ask for or store the key in the repo.
- `data/ingest.py`: walk the three class folders; skip files containing `_mask` but record the matching mask path on the image row (`mask_path`, first mask if several); label mapping `malignant → 1`, `benign/normal → 0`; insert into `images` with `source = 'BUSI'`, SHA-256 and perceptual hash (`imagehash.phash` on greyscale); log every file to `ingest_log`.
- `data/dedup.py`: exact duplicates by SHA-256 (keep first); near-duplicates by identical pHash: if all copies share a label keep one, if labels conflict drop all and log `conflict`. Report counts.
- `data/split.py`: stratified 70/15/15 with `sklearn.model_selection.train_test_split`, seed 42, two-stage (train vs temp, then val vs test). Write `data/processed/splits.csv` (`image_id, file_path, label, true_class, split`) and update `images.split`. If `splits.csv` already exists, **reuse it** (frozen split); `--force` regenerates.
- `data/transforms.py`: train = Resize 224 → RandomHorizontalFlip → RandomRotation(10) → ToTensor → Normalize(ImageNet mean/std); eval = Resize 224 → ToTensor → Normalize. Greyscale images converted to RGB.
- `data/dataset.py`: `UltrasoundDataset(split, transform, limit=None, source='busi'|'synthetic')` reading `splits.csv` (or synthetic `metadata.csv` as fallback); `make_loaders(batch_size, limit)`.
- `training/class_weights.py`: `n / (2 · n_class)` from the train split; returns a tensor.
- `artifacts/reports/dataset_report.md` generated from real counts: images found, masks skipped, duplicates removed, conflicts dropped, final per-class and per-split counts, class weights.
- CLI: `bc data download`, `bc data ingest`, `bc data split [--force]`, `bc data report`; `make data` runs all four.

## Implementation notes
- Expected raw counts (sanity check, warn if different): 437 benign, 210 malignant, 133 normal = 780 images. Final counts after dedup will be lower; report the real numbers.
- Fixtures: build a tiny fake BUSI tree in `tests/fixtures/` (a few PNGs per class with masks, one exact duplicate, one label-conflict near-duplicate) so all logic is tested **without network**.

## Acceptance criteria
- Tests: masks skipped and linked; label mapping; exact and near-duplicate handling incl. conflicts; split is stratified, deterministic and reused when frozen; class weights correct on a known toy split; dataset returns tensors of shape (3, 224, 224) and int labels.
- With credentials: `make data` produces `splits.csv` and `dataset_report.md` from the real data. Without: `BLOCKED.md` written, task marked BLOCKED, later tasks use the synthetic fallback.

## Verify
```bash
make check
make data            # needs Kaggle credentials
cat artifacts/reports/dataset_report.md
```
