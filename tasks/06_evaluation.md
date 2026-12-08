# 06 — Evaluation, threshold tuning, comparison, Grad-CAM

## Goal
Measure every method the same way, tune triage thresholds on validation only, compare baseline vs ResNet-101 vs ViT, and explain ResNet decisions with Grad-CAM.

## Deliverables
- `evaluation/metrics.py`: from labels and probabilities: recall (Yes), precision, accuracy, F1, ROC-AUC, confusion matrix, uncertain rate given (T_LOW, T_HIGH). Pure functions, fully unit-tested on hand-computed examples.
- `evaluation/thresholds.py`: `tune_thresholds(y, p)` on **val** only:
  1. `T_LOW` = the largest value such that at least 85 % of the positive (Yes) images have `p > T_LOW`, i.e. at most 15 % of cancers are sent to "no".
  2. `T_HIGH` = the smallest value `> T_LOW` such that the share of all images with `T_LOW < p < T_HIGH` (uncertain) is ≤ 20 %.
  3. If no pair satisfies both, return (0.35, 0.65) and log a warning explaining which constraint failed.
  Store the chosen thresholds in the run's `params_json` and in the checkpoint metadata.
- `inference/triage.py`: `triage(p, t_low, t_high) -> 'yes' | 'no' | 'uncertain'` with the documented rule **p ≥ T_HIGH → yes, p ≤ T_LOW → no, otherwise uncertain** (the same rule shown in the slides). Deterministic, no AI.
- `evaluation/compare.py` + CLI `bc evaluate --run <run_id> --split val` and `bc compare --split val`: one table (Markdown + CSV) with rows `baseline_majority`, `baseline_rule`, `resnet101`, `vit_b16` and columns recall, precision, accuracy, F1, AUC, uncertain rate, latency per image, parameters. Methods without a real run show `not yet measured`.
- Test-set guard: `bc evaluate --split test` refuses unless `--final` is passed; with `--final` it records a run with `split = 'test'` and prints a warning that the test set is now used.
- `evaluation/gradcam.py`: Grad-CAM for ResNet-101 (hooks on `layer4`), returns a heat map resized to the image; `overlay(image, heatmap)`. `mask_overlap(heatmap, mask, top_fraction=0.2)` = IoU between the top 20 % heat pixels and the BUSI mask (only when a mask exists). CLI `bc gradcam --run <run_id> --n 8` saves a grid PNG to `artifacts/reports/`.
- `evaluation/reports.py`: confusion-matrix PNG, ROC PNG, comparison bar chart (recall and accuracy with the 0.85 target line), all from real data.

## Acceptance criteria
- Unit tests: metrics on a hand-made example (e.g. y = [1,1,0,0], p = [0.9,0.4,0.2,0.7] → recall 0.5, accuracy 0.5 at 0.5); triage boundaries (p = 0.35 → no, p = 0.65 → yes, p = 0.50 → uncertain, with the default thresholds); threshold tuner meets constraints on a synthetic distribution; test guard refuses without `--final`; Grad-CAM output shape equals input size and values in [0, 1] (use an untrained tiny ResNet).
- `bc compare --split val` works after `make smoke` and `make baseline-synthetic`, showing real smoke values and `not yet measured` where appropriate.

## Verify
```bash
make check
uv run bc compare --split val
```
