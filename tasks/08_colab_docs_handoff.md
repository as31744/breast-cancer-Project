# 08 — Colab notebook, documentation and hand-off

## Goal
Everything the student needs to run full training in Colab with one click, present the project, and hand in evidence.

## Deliverables
- `notebooks/train_colab.ipynb` (thin; all logic stays in the package):
  1. Markdown intro (Albanian): what it does, set Runtime → T4 GPU.
  2. Clone the repo from a `REPO_URL` variable (or upload a zip), `pip install -e .`.
  3. Kaggle credentials via `google.colab.userdata` secrets or an interactive `kagglehub.login()`; never hard-coded.
  4. `!bc data download && bc data ingest && bc data split && bc data report`.
  5. `!bc baseline run --source busi --split val`.
  6. `!bc train --model resnet101 --epochs 12` and `!bc train --model vit_b16 --epochs 12`.
  7. `!bc compare --split val` and display the table and charts inline.
  8. `!bc gradcam --run <resnet run>`.
  9. A clearly separated, commented-out final cell: `bc evaluate --split test --final` with a warning to run it once, in week 5.
  10. Zip and download `artifacts/` (checkpoints, reports, `bc.db`) and optionally copy to Google Drive.
  - Validate it is valid JSON (`nbformat.validate`), but do **not** execute it.
- `README.md` (Albanian, complete): problem, user, what is AI vs software, architecture diagram (Mermaid), tech stack, setup, every `make` command, how to train in Colab, how to run the app, KPIs table with "nuk është matur ende" until real results exist, limitations, privacy, AI-usage note.
- `docs/ARCHITECTURE.md`: components, data flow, a Mermaid flowchart with the AI component highlighted (model training loop and inference) and the deterministic parts labelled as software, sequence diagram of an app request, DB ER diagram.
- `docs/AI_USAGE.md`: template for the student's AI declaration (tool, purpose, prompts, accepted/changed, verification) prefilled with "Claude Code was used to implement tasks 01–08 from the specs in tasks/".
- `scripts/collect_evidence.sh`: runs `make check`, `make baseline-synthetic`, `bc db show`, `bc compare --split val` and saves their outputs as text files under `artifacts/evidence/` (for screenshots in reports).
- Final update of `docs/PROGRESS.md`: summary, all task statuses, real test counts, open issues, and the exact next human steps:
  1. Push to GitHub (if wanted).
  2. Open `notebooks/train_colab.ipynb` in Colab and run all.
  3. Copy `artifacts/` back to the project folder.
  4. `make app` with the trained checkpoint.

## Acceptance criteria
- `make check` passes; notebook validates; README commands all exist in the Makefile/CLI.
- No secret, dataset image, checkpoint or DB file is tracked by git (`git ls-files` check in a test or CI step).
- `docs/PROGRESS.md` contains no invented metrics.

## Verify
```bash
make check
bash scripts/collect_evidence.sh && ls artifacts/evidence
git ls-files | grep -E '\.(pt|db|png|jpg)$' || echo "clean"
```
