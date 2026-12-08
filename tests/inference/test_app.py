"""Predictor, app service and Streamlit page tests (CPU, untrained weights)."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from breastcancer.config import PROJECT_ROOT, BaselineConfig
from breastcancer.data.synthetic import generate
from breastcancer.inference.predictor import Predictor
from breastcancer.inference.service import (
    MAX_UPLOAD_BYTES,
    UploadError,
    analyze_with_baseline,
    analyze_with_model,
    list_checkpoints,
    log_result,
    model_headline,
    validate_upload,
)
from breastcancer.inference.triage import triage
from breastcancer.models.factory import build_model
from breastcancer.training.checkpoint import save_checkpoint

APP_FILE = PROJECT_ROOT / "app" / "streamlit_app.py"


def _png_bytes(size: tuple[int, int] = (100, 80), value: int = 120) -> bytes:
    buffer = io.BytesIO()
    Image.new("L", size, value).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny untrained ResNet-101 checkpoint (random weights, 64 px input)."""
    folder = tmp_path_factory.mktemp("checkpoints")
    metadata = {
        "model_name": "resnet101",
        "run_id": "resnet101-test-run",
        "thresholds": {"t_low": 0.30, "t_high": 0.70, "tuned": True},
        "img_size": 64,
        "val_metrics": {"recall": 0.5},
        "smoke": True,
    }
    return save_checkpoint(
        folder / "resnet101-test-run.pt", build_model("resnet101", False), metadata
    )


@pytest.fixture(scope="module")
def predictor(checkpoint: Path) -> Predictor:
    return Predictor.from_checkpoint(checkpoint, device_name="cpu")


# --------------------------------------------------------------------------- Predictor


def test_predictor_probability_triage_and_latency(predictor: Predictor) -> None:
    prediction = predictor.predict(Image.open(io.BytesIO(_png_bytes())))
    assert 0.0 <= prediction.probability <= 1.0
    assert prediction.triage == triage(prediction.probability, 0.30, 0.70)
    assert (prediction.t_low, prediction.t_high) == (0.30, 0.70)
    assert prediction.latency_ms >= 0
    assert prediction.model_name == "resnet101"
    assert predictor.is_smoke


def test_predictor_gradcam_for_resnet(predictor: Predictor) -> None:
    heat = predictor.gradcam(Image.new("RGB", (90, 90), (50, 50, 50)))
    assert heat is not None
    assert heat.shape == (64, 64)


# --------------------------------------------------------------------------- upload rules


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "bosh"),
        (b"this is not an image", "nuk është imazh"),
        (_png_bytes((40, 200)), "shumë i vogël"),
        (b"0" * (MAX_UPLOAD_BYTES + 1), "shumë i madh"),
    ],
)
def test_validate_upload_messages_in_albanian(data: bytes, message: str) -> None:
    with pytest.raises(UploadError, match=message):
        validate_upload(data)


def test_validate_upload_accepts_png() -> None:
    assert validate_upload(_png_bytes()).size == (100, 80)


def test_headlines() -> None:
    assert model_headline("yes", 0.87) == ("Po – ka shenja kanceri (87%)", 0.87)
    text, confidence = model_headline("no", 0.08)
    assert text == "Jo – nuk ka shenja kanceri (92%)"
    assert confidence == pytest.approx(0.92)
    assert model_headline("uncertain", 0.58)[0] == "I paqartë – rishikim nga mjeku (58%)"


# --------------------------------------------------------------------------- analysis + log


def test_analyze_with_model_and_log_without_file_name(
    predictor: Predictor, conn: sqlite3.Connection
) -> None:
    result = analyze_with_model(_png_bytes(), predictor)
    assert result.method == "resnet101"
    assert result.probability is not None and 0 <= result.probability <= 1
    assert "T_LOW = 0.30" in result.detail
    log_result(conn, result)
    rows = conn.execute("SELECT * FROM inference_log").fetchall()
    assert len(rows) == 1
    row = rows[0]
    assert row["file_sha256"] == result.sha256
    assert row["run_id"] is None  # this test run is not in the database
    column_names = list(row.keys())  # sqlite3.Row: "in row" would test values, not keys
    assert "file_name" not in column_names
    assert row["latency_ms"] == result.latency_ms


def test_baseline_mode_in_the_app(tmp_path: Path) -> None:
    generate(tmp_path)
    malignant = analyze_with_baseline((tmp_path / "syn_0025.png").read_bytes(), BaselineConfig())
    assert malignant.headline.startswith("Po")
    assert malignant.probability is None and malignant.confidence is None
    assert "pa IA" in malignant.detail
    normal = analyze_with_baseline((tmp_path / "syn_0001.png").read_bytes(), BaselineConfig())
    assert normal.triage == "no_lesion"


def test_list_checkpoints_reads_metadata(checkpoint: Path) -> None:
    infos = list_checkpoints(checkpoint.parent)
    assert len(infos) == 1
    assert infos[0].model_name == "resnet101"
    assert infos[0].val_recall == 0.5
    assert "TEST TEKNIK" in infos[0].label


# --------------------------------------------------------------------------- Streamlit page


def test_app_starts_without_checkpoint(isolated_settings: Path) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_FILE), default_timeout=120).run()
    assert not at.exception
    assert "Breast Cancer" in at.title[0].value
    assert any("nuk është trajnuar" in w.value for w in at.sidebar.warning)
    assert at.sidebar.selectbox[0].options == ["Baza pa IA (rregull i formës, pa model)"]


def test_app_lists_the_smoke_checkpoint(isolated_settings: Path, checkpoint: Path) -> None:
    import shutil

    from streamlit.testing.v1 import AppTest

    target = isolated_settings / "artifacts" / "checkpoints"
    target.mkdir(parents=True)
    shutil.copy(checkpoint.with_suffix(".json"), target / "resnet101-test-run.json")
    (target / "resnet101-test-run.pt").write_bytes(b"listing reads only the JSON sidecar")

    at = AppTest.from_file(str(APP_FILE), default_timeout=120).run()
    assert not at.exception
    options = at.sidebar.selectbox[0].options
    assert len(options) == 2
    assert options[0].startswith("resnet101")
    assert any("test teknik" in e.value for e in at.sidebar.error)


def test_overlay_used_by_app_is_rgb() -> None:
    from breastcancer.evaluation.gradcam import overlay

    out = overlay(Image.new("L", (64, 64), 90), np.ones((64, 64), dtype=np.float32))
    assert out.mode == "RGB"
