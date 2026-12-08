"""Download the BUSI dataset from Kaggle with ``kagglehub``.

Credentials are never asked for or stored by this code. ``kagglehub`` reads them from the
environment (``KAGGLE_USERNAME`` / ``KAGGLE_KEY``) or from ``~/.kaggle/kaggle.json``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from breastcancer.logging_utils import get_logger

log = get_logger(__name__)

CLASS_FOLDERS = ("benign", "malignant", "normal")
DEFAULT_HANDLE = "aryashah2k/breast-ultrasound-images-dataset"

HUMAN_STEPS = """\
1. Open https://www.kaggle.com -> Settings -> API -> "Create New Token" (downloads kaggle.json).
2. Either set the environment variables KAGGLE_USERNAME and KAGGLE_KEY,
   or place the file at ~/.kaggle/kaggle.json
   (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json). Never put it inside the repository.
3. Run `make data` again."""


class DatasetUnavailableError(RuntimeError):
    """BUSI could not be downloaded (missing credentials, no network, Kaggle refused)."""


def kaggle_credentials_present() -> bool:
    """True if kagglehub can find credentials (env vars or kaggle.json). Never reads the key."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return (config_dir / "kaggle.json").exists()


def find_busi_root(path: Path) -> Path | None:
    """Return the folder below ``path`` that contains ``benign/``, ``malignant/``, ``normal/``."""
    if not path.exists():
        return None
    candidates = [path, *sorted(p for p in path.rglob("*") if p.is_dir())]
    for candidate in candidates:
        if all((candidate / name).is_dir() for name in CLASS_FOLDERS):
            return candidate
    return None


def download(dest: Path, handle: str = DEFAULT_HANDLE, force: bool = False) -> Path:
    """Make sure BUSI is available in ``dest`` (``dest/benign``, ``dest/malignant``, ...).

    If ``dest`` already holds the three class folders, nothing is downloaded (unless
    ``force``). Otherwise the dataset is downloaded into the kagglehub cache and copied here.

    Raises:
        DatasetUnavailableError: credentials missing, network error or Kaggle refused.
    """
    existing = find_busi_root(dest)
    if existing is not None and not force:
        log.info("BUSI already present in %s, skipping download", existing)
        return existing

    try:
        import kagglehub

        cache_path = Path(kagglehub.dataset_download(handle))
    except Exception as error:  # kagglehub raises many different error types
        has_credentials = kaggle_credentials_present()
        hint = (
            "Kaggle credentials were found, so this is probably a network problem or Kaggle "
            "refused the request."
            if has_credentials
            else "No Kaggle credentials were found."
        )
        raise DatasetUnavailableError(
            f"BUSI download failed ({type(error).__name__}: {error}). {hint}"
        ) from error

    source_root = find_busi_root(cache_path)
    if source_root is None:
        raise DatasetUnavailableError(
            f"Downloaded {handle} to {cache_path}, but no folder with "
            f"{', '.join(CLASS_FOLDERS)} was found inside it."
        )
    dest.mkdir(parents=True, exist_ok=True)
    for name in CLASS_FOLDERS:
        shutil.copytree(source_root / name, dest / name, dirs_exist_ok=True)
    log.info("Copied BUSI from %s to %s", source_root, dest)
    return dest


def write_blocked_file(path: Path, reason: str) -> None:
    """Write ``BLOCKED.md`` with the reason and the exact human steps (no secrets)."""
    text = (
        "# BLOCKED\n\n"
        "## Task 04: BUSI download\n\n"
        f"**Reason:** {reason}\n\n"
        "**What the human must do:**\n\n"
        f"{HUMAN_STEPS}\n\n"
        "Until then, tasks 05-07 use the synthetic fallback data (`--source synthetic`).\n"
    )
    path.write_text(text, encoding="utf-8", newline="\n")
