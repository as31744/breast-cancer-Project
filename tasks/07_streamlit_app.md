# 07 — Streamlit app

## Goal
The minimum working product: a radiologist uploads an ultrasound image and gets **Po / Jo / I paqartë** with a confidence, an optional Grad-CAM map and a clear disclaimer, in under 3 seconds.

## Deliverables
- `inference/predictor.py`: `Predictor.from_checkpoint(path)` loads model + metadata (model name, thresholds) once; `predict(image) -> Prediction(probability, triage, latency_ms)`. This module is the AI part at inference time; say so in its docstring.
- `app/streamlit_app.py` (UI text in **Albanian**):
  - Header: "Breast Cancer – mendim i dytë për imazhet me ultrazë".
  - Sidebar: choose checkpoint from `artifacts/checkpoints/` (show model name, date, val recall); if none exists, show "Modeli nuk është trajnuar ende" and offer only the non-AI rule baseline, clearly labelled **"Baza pa IA"**. Never show a fake model result.
  - Uploader: PNG/JPG, max 10 MB; validation errors in plain Albanian (bosh, jo imazh, shumë i vogël < 64 px).
  - Result card: "Po – ka shenja kanceri (87%)", "Jo – nuk ka shenja kanceri (92%)" or "I paqartë – rishikim nga mjeku (58%)", with a confidence bar and the thresholds used.
  - Toggle "Shfaq ku shikoi modeli" → Grad-CAM overlay (ResNet only).
  - Latency shown in ms.
  - Fixed disclaimer: "Ky është mendim i dytë, jo diagnozë. Vendimin e merr mjeku."
  - Every inference logged to `inference_log` (SHA-256, method, run_id, probability, triage, latency) — no image, no file name.
  - Cache the predictor with `st.cache_resource`.
- `make app` → `uv run streamlit run app/streamlit_app.py`.

## Acceptance criteria
- Tests for `Predictor` with a tiny untrained checkpoint created in the test (CPU): returns probability in [0, 1], triage consistent with thresholds, latency recorded; logging writes one row without file name.
- App starts with no checkpoint (baseline-only mode) and with the smoke checkpoint from task 05. Verify headless: `uv run streamlit run app/streamlit_app.py --server.headless true` starts without error (stop it after it reports the URL), and an `AppTest` (`streamlit.testing.v1`) smoke test loads the page.

## Verify
```bash
make check
make app
```
