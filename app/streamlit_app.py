"""Streamlit app: a radiologist uploads an ultrasound image and gets Po / Jo / I paqartë.

Run with ``make app`` (``uv run streamlit run app/streamlit_app.py``).
UI text is Albanian; the logic lives in ``breastcancer.inference.service`` (tested there).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from breastcancer.config import get_settings
from breastcancer.db.connection import connect
from breastcancer.inference.predictor import Predictor
from breastcancer.inference.service import (
    BASELINE_METHOD,
    DISCLAIMER,
    AnalysisResult,
    UploadError,
    analyze_with_baseline,
    analyze_with_model,
    list_checkpoints,
    log_result,
    validate_upload,
)

BASELINE_LABEL = "Baza pa IA (rregull i formës, pa model)"

st.set_page_config(page_title="Breast Cancer – mendim i dytë", page_icon="🩺", layout="centered")
st.title("Breast Cancer – mendim i dytë për imazhet me ultrazë")
st.info(DISCLAIMER)

settings = get_settings()


@st.cache_resource(show_spinner="Duke ngarkuar modelin…")
def load_predictor(path: str) -> Predictor:
    """Load a model once per checkpoint and keep it in memory between requests."""
    return Predictor.from_checkpoint(Path(path), device_name="cpu")


# ------------------------------------------------------------------ sidebar: choose a model
checkpoints = list_checkpoints(settings.checkpoints_dir)
with st.sidebar:
    st.header("Modeli")
    if not checkpoints:
        st.warning("Modeli nuk është trajnuar ende.")
        st.caption("Në dispozicion është vetëm baza pa IA. Trajnimi bëhet në Google Colab.")
        options = [BASELINE_LABEL]
    else:
        options = [info.label for info in checkpoints] + [BASELINE_LABEL]
    choice = st.selectbox("Zgjidh modelin", options, index=0)
    selected = next((info for info in checkpoints if info.label == choice), None)
    if selected is not None and selected.smoke:
        st.error(
            "Kujdes: ky model është vetëm një test teknik (i patrajnuar). "
            "Rezultati i tij nuk ka asnjë vlerë klinike."
        )
    if selected is None:
        st.caption(
            "Baza pa IA: gjen zonën më të madhe të errët dhe mat sa e parregullt është forma. "
            "Nuk jep probabilitet."
        )

# ------------------------------------------------------------------ upload
uploaded = st.file_uploader(
    "Ngarko imazhin me ultrazë (PNG ose JPG, maks. 10 MB)", type=["png", "jpg", "jpeg"]
)

if uploaded is None:
    st.caption("Imazhi nuk ruhet. Ruhet vetëm një kod (SHA-256) dhe rezultati, për statistika.")
    st.stop()

data = uploaded.getvalue()
try:
    image = validate_upload(data)
except UploadError as error:
    st.error(str(error))
    st.stop()

predictor: Predictor | None = None
try:
    if selected is None:
        result: AnalysisResult = analyze_with_baseline(data, settings.baseline)
    else:
        predictor = load_predictor(str(selected.path))
        result = analyze_with_model(data, predictor)
except UploadError as error:
    st.error(str(error))
    st.stop()

# Log each (file, method) pair once, not on every Streamlit re-run (e.g. when a toggle changes).
log_key = f"{result.sha256}:{selected.path if selected else BASELINE_METHOD}"
if st.session_state.get("last_logged") != log_key:
    conn = connect(settings.paths.db_path)
    try:
        log_result(conn, result)
    finally:
        conn.close()
    st.session_state["last_logged"] = log_key

# ------------------------------------------------------------------ result card
column_image, column_result = st.columns([1, 1])
with column_image:
    st.image(image.convert("RGB"), caption="Imazhi i ngarkuar", width="stretch")
with column_result:
    if result.triage == "yes":
        st.error(f"### {result.headline}")
    elif result.triage == "uncertain":
        st.warning(f"### {result.headline}")
    else:
        st.success(f"### {result.headline}")
    if result.confidence is not None:
        st.progress(result.confidence, text=f"Siguria: {result.confidence:.0%}")
    st.caption(result.detail)
    st.metric("Koha", f"{result.latency_ms} ms")
    st.caption(f"Metoda: {result.method}" + (f" · run {result.run_id}" if result.run_id else ""))

# ------------------------------------------------------------------ Grad-CAM
if predictor is not None and st.toggle("Shfaq ku shikoi modeli"):
    heat = predictor.gradcam(image)
    if heat is None:
        st.info("Harta Grad-CAM është e disponueshme vetëm për ResNet-101.")
    else:
        from breastcancer.evaluation.gradcam import overlay

        st.image(
            overlay(image, heat),
            caption="Grad-CAM: zonat portokalli ndikuan më shumë te rezultati 'Po'. "
            "Është ndihmë për leximin, jo provë.",
            width="stretch",
        )

st.divider()
st.caption(DISCLAIMER)
