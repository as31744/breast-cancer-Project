# 05 — Models and training code (smoke-tested only)

## Goal
Production-quality training code for ResNet-101 and ViT-B/16 that runs identically on Colab (CUDA), a Mac (MPS) or CPU. In this task it is verified only with a tiny smoke run; **do not run full training**.

## Deliverables
- `models/factory.py`: `build_model(name: Literal['resnet101','vit_b16'], pretrained=True) -> nn.Module` with a 1-logit head (binary). ResNet-101: replace `fc`; ViT: replace `heads.head`. `pretrained=False` path for tests (no download). `count_parameters(model)`.
- `training/loop.py`: `train(model_name, epochs, lr, batch_size, limit, run_id) -> TrainResult`:
  - `BCEWithLogitsLoss(pos_weight = w1/w0)` from class weights.
  - `AdamW` (lr default 1e-4, weight_decay 1e-4); optional cosine schedule.
  - Mixed precision only on CUDA; gradient clipping 1.0.
  - Per epoch: train loss, val loss, val recall/accuracy at 0.5; log with `rich`.
  - Early stopping on val loss (`training/early_stopping.py`, patience 3), keep best weights.
  - Checkpoint best model to `artifacts/checkpoints/<run_id>.pt` with metadata (model name, epoch, val metrics, config, git commit hash, class weights).
  - Record the run in `model_runs` (method, params_json, dataset_version, val metrics, checkpoint path) and val predictions in `predictions`.
  - Deterministic with `seed_everything`.
  - Clear comment block marking the AI learning step (forward → loss → backward → optimizer step), because the student presents exactly this.
- CLI: `bc train --model resnet101|vit_b16 --epochs 12 --batch-size 16 [--limit N] [--source busi|synthetic] [--no-pretrained]`.
- `make smoke`: `bc train --model resnet101 --epochs 1 --limit 32 --source synthetic --no-pretrained` and the same for `vit_b16`. Must finish in a few minutes on CPU.

## Implementation notes
- ViT-B/16 expects 224×224; synthetic images are resized by the transforms.
- On MPS, fall back to CPU for any unsupported op and log it.
- Never commit checkpoints.

## Acceptance criteria
- Tests (`tests/training/`, CPU, `pretrained=False`, tiny tensors): factory heads output shape (B, 1); one optimisation step changes parameters and reduces loss on a fixed toy batch; early stopping triggers after patience; checkpoint round-trips (save → load → same outputs); class-weighted loss uses the right `pos_weight`.
- `make smoke` completes for both models and writes two `model_runs` rows marked with `params_json.smoke = true`.
- `docs/PROGRESS.md` states clearly that **no full training has been run**.

## Verify
```bash
make check
make smoke
uv run bc db show
```
