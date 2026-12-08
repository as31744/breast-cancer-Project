# 03 — Synthetic dataset and non-AI baseline

## Goal
A deterministic synthetic dataset and two non-AI baselines whose outputs can be checked by hand, with the 11 Week-2 test cases passing. This also provides a fallback dataset so later tasks run without BUSI.

## Context
If `reference/week2_baseline/` exists, port its logic into the new package structure (do not import from it). The expected numbers below are the contract either way.

## Deliverables
### Synthetic data — `src/breastcancer/data/synthetic.py`
- `generate(out_dir, seed=42)`: 36 grey PNGs, 128×128: 12 `normal` (background mean 150, sd 12), 12 `benign` (smooth dark ellipse, lesion mean 30, sd 8, semi-axes 16–24 and 11–17 px, random angle), 12 `malignant` (spiculated shape r(θ) = r0 + amp·cos(nθ + φ), r0 14–18, amp 6–9, n 7–11). Per class: 8 train, 2 val, 2 test. Writes `metadata.csv` (`image_id, file_name, true_class, label, split, generator`).
- `generate_test_cases(out_dir)`: `empty_file.png` (0 bytes), `blank_no_lesion.png` (uniform 150), `syn_0025_copy.png` (byte copy of a malignant image), `square_10x10.png`, `cross_shape.png` (30×3 + 3×30 cross), `tiny_19px.png` (1×19 line), `tiny_20px.png` (4×5 block).

### Baseline — `src/breastcancer/baseline/`
- `features.py`: load → grey → 128×128 (NEAREST); lesion mask = pixels < `DARK_THRESHOLD`; keep the largest 4-connected component (BFS or `scipy`-free labelling); area A; perimeter P = lesion pixels with at least one 4-neighbour outside; irregularity = P² / (4πA), `None` when A = 0.
- `rules.py`:
  - `MajorityBaseline`: always predicts 0 ("Jo").
  - `ShapeRuleBaseline`: A < `MIN_AREA` → 0 with triage `no_lesion`; irregularity ≥ `IRREGULARITY_T` → 1; else 0. Each decision carries a human-readable reason that names the value and the threshold.
- `run.py`: validate file (exists, non-empty, decodable image → else `invalid`), SHA-256 duplicate check against `images` (→ `duplicate`, not inserted), insert image + features + prediction, compute recall/accuracy for labelled images, write `artifacts/reports/baseline_<split>_results.csv`.
- CLI: `bc baseline synthetic` (generate + run both baselines on all 36, print table and metrics), `bc baseline run --source busi --split val` (used after task 04).

### Tests — `tests/baseline/test_week2_cases.py`
Implement exactly these and make them pass. Also write `docs/TEST_LOG.md` from a script (`bc baseline test-log`) that records expected vs actual for each case from a real run.

| ID | Input | Expected |
|---|---|---|
| TC1 | `syn_0013.png` (benign) | Jo, ok |
| TC2 | `syn_0025.png` (malignant) | Po, ok |
| TC3 | `syn_0001.png` (normal) | Jo, no_lesion, A = 0 |
| TC4 | `square_10x10.png` | Jo, A = 100, P = 36, irregularity = 1.031 (±0.001) |
| TC5 | `cross_shape.png` | Po, A = 171, P = 112, irregularity = 5.838 (±0.001) |
| TC6 | `empty_file.png` | invalid ("empty file") — no crash |
| TC7 | missing path | invalid ("does not exist") — no crash |
| TC8 | `blank_no_lesion.png` | Jo, no_lesion, A = 0, irregularity is None (no division by zero) |
| TC9 | `syn_0025.png` then `syn_0025_copy.png` | 2nd is duplicate of syn_0025; `images` has 1 row |
| TC10 | `tiny_19px.png` | Jo, no_lesion, A = 19 |
| TC11 | `tiny_20px.png` | Jo, ok, A = 20, P = 14, irregularity = 0.780 (±0.001) |

Plus: `MajorityBaseline` on the 36 synthetic images gives recall 0.0 and accuracy 24/36; the rule baseline's recall and accuracy are whatever the real run gives (record them, do not assert 100 % beyond what the run shows).

## Acceptance criteria
- `make baseline-synthetic` prints the per-image table and metrics; results stored in the DB with `method = baseline_rule` / `baseline_majority`.
- All 11 cases pass; `docs/TEST_LOG.md` generated from a real run.

## Verify
```bash
make check
make baseline-synthetic
uv run bc baseline test-log && cat docs/TEST_LOG.md
```
