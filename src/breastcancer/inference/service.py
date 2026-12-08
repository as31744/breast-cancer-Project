"""App logic without the UI: validate an upload, analyse it, describe the result in Albanian,
log it. Kept out of ``app/streamlit_app.py`` so it can be unit-tested.

Privacy: nothing here stores the image or the file name; only the SHA-256 of the bytes.
"""

from __future__ import annotations

import io
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from breastcancer.baseline.features import extract_features
from breastcancer.baseline.rules import ShapeRuleBaseline
from breastcancer.config import BaselineConfig
from breastcancer.data.files import sha256_bytes
from breastcancer.db.repository import get_run, log_inference
from breastcancer.inference.predictor import Predictor

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MIN_SIDE_PX = 64
BASELINE_METHOD = "baseline_rule"

DISCLAIMER = "Ky është mendim i dytë, jo diagnozë. Vendimin e merr mjeku."

HEADLINES = {
    "yes": "Po – ka shenja kanceri",
    "no": "Jo – nuk ka shenja kanceri",
    "uncertain": "I paqartë – rishikim nga mjeku",
    "no_lesion": "Jo – nuk u gjet lezion",
}


class UploadError(ValueError):
    """An upload that cannot be analysed; the message is shown to the user (Albanian)."""


def validate_upload(data: bytes) -> Image.Image:
    """Return the decoded image or raise :class:`UploadError` with a plain Albanian message."""
    if len(data) == 0:
        raise UploadError("Skedari është bosh.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError("Skedari është shumë i madh (maksimumi 10 MB).")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise UploadError("Skedari nuk është imazh. Ngarkoni një foto PNG ose JPG.") from error
    width, height = image.size
    if min(width, height) < MIN_SIDE_PX:
        raise UploadError(
            f"Imazhi është shumë i vogël ({width}×{height} px). "
            f"Duhen të paktën {MIN_SIDE_PX} px për çdo anë."
        )
    return image


@dataclass(frozen=True)
class AnalysisResult:
    """What the app shows and logs for one upload."""

    method: str  # resnet101, vit_b16 or baseline_rule
    triage: str  # yes / no / uncertain / no_lesion
    headline: str  # Albanian, e.g. "Po – ka shenja kanceri (87%)"
    confidence: float | None  # 0..1 for the bar; None for the baseline (no probability)
    probability: float | None  # P("Po") from the model; None for the baseline
    detail: str  # thresholds used, or the rule and its numbers
    latency_ms: int  # upload to result
    sha256: str
    run_id: str | None


def model_headline(triage_label: str, probability: float) -> tuple[str, float]:
    """Albanian headline with a percentage, and the confidence shown in the bar.

    For "Jo" the confidence is 1 - p (how sure the model is that there is *no* cancer).
    """
    confidence = 1.0 - probability if triage_label == "no" else probability
    return f"{HEADLINES[triage_label]} ({confidence:.0%})", confidence


def analyze_with_model(data: bytes, predictor: Predictor) -> AnalysisResult:
    """Validate, predict (AI) and triage (rule) one upload."""
    start = time.perf_counter()
    image = validate_upload(data)
    prediction = predictor.predict(image)
    headline, confidence = model_headline(prediction.triage, prediction.probability)
    return AnalysisResult(
        method=predictor.model_name,
        triage=prediction.triage,
        headline=headline,
        confidence=confidence,
        probability=prediction.probability,
        detail=(
            f"p(Po) = {prediction.probability:.3f}. Pragjet: T_LOW = {prediction.t_low:.2f}, "
            f"T_HIGH = {prediction.t_high:.2f} (p ≥ T_HIGH → Po, p ≤ T_LOW → Jo, "
            "përndryshe I paqartë)."
        ),
        latency_ms=int(round((time.perf_counter() - start) * 1000)),
        sha256=sha256_bytes(data),
        run_id=predictor.run_id,
    )


def analyze_with_baseline(data: bytes, config: BaselineConfig) -> AnalysisResult:
    """The non-AI shape rule ("Baza pa IA"): no probability, only the rule and its numbers."""
    start = time.perf_counter()
    image = validate_upload(data)
    features = extract_features(image, config.dark_threshold, config.image_size)
    decision = ShapeRuleBaseline(config.min_area, config.irregularity_t).predict(features)
    if decision.triage == "no_lesion":
        detail = (
            f"Sipërfaqja e zonës së errët: {features.lesion_area_px} px "
            f"< {config.min_area} px, prandaj nuk ka lezion."
        )
    else:
        value = features.irregularity or 0.0
        sign = "≥" if decision.predicted_label == 1 else "<"
        detail = (
            f"Parregullsia e formës P²/(4πA) = {value:.2f} {sign} {config.irregularity_t:.2f} "
            f"(A = {features.lesion_area_px} px, P = {features.perimeter_px} px)."
        )
    return AnalysisResult(
        method=BASELINE_METHOD,
        triage=decision.triage,
        headline=HEADLINES[decision.triage],
        confidence=None,
        probability=None,
        detail=detail + " Rregull i shkruar me dorë, pa IA.",
        latency_ms=int(round((time.perf_counter() - start) * 1000)),
        sha256=sha256_bytes(data),
        run_id=None,
    )


def log_result(conn: sqlite3.Connection, result: AnalysisResult) -> int:
    """Write one row to ``inference_log`` (hash + metadata only) and commit."""
    run_id = result.run_id if result.run_id and get_run(conn, result.run_id) else None
    log_id = log_inference(
        conn,
        file_sha256=result.sha256,
        method=result.method,
        triage=result.triage,  # type: ignore[arg-type]
        latency_ms=result.latency_ms,
        probability=result.probability,
        run_id=run_id,
    )
    conn.commit()
    return log_id


@dataclass(frozen=True)
class CheckpointInfo:
    """One selectable model in the app."""

    path: Path
    model_name: str
    run_id: str
    created: str
    val_recall: float | None
    smoke: bool

    @property
    def label(self) -> str:
        recall = "e pamatur" if self.val_recall is None else f"{self.val_recall:.2f}"
        text = f"{self.model_name} · {self.created} · recall (val) {recall}"
        return text + (" · TEST TEKNIK (i patrajnuar)" if self.smoke else "")


def list_checkpoints(folder: Path) -> list[CheckpointInfo]:
    """All checkpoints in ``folder``, newest first (metadata only)."""
    from breastcancer.training.checkpoint import read_metadata

    infos: list[CheckpointInfo] = []
    for path in sorted(folder.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            metadata = read_metadata(path)
        except Exception:  # a broken file must not break the app
            continue
        created = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
        recall = (metadata.get("val_metrics") or {}).get("recall")
        infos.append(
            CheckpointInfo(
                path=path,
                model_name=str(metadata.get("model_name", "?")),
                run_id=str(metadata.get("run_id", path.stem)),
                created=created,
                val_recall=None if recall is None else float(recall),
                smoke=bool(metadata.get("smoke", False)),
            )
        )
    return infos
