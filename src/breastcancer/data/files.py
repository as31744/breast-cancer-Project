"""Small file helpers shared by the baseline, the ingestion and the app."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def sha256_bytes(data: bytes) -> str:
    """SHA-256 hex digest of some bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file (read in chunks, so large files are fine)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_image_file(path: Path) -> str | None:
    """Return why ``path`` is not a usable image, or ``None`` if it is fine.

    Checks, in order: the file exists, it is not empty, and Pillow can decode it.
    """
    if not path.exists():
        return "file does not exist"
    if not path.is_file():
        return "not a file"
    if path.stat().st_size == 0:
        return "empty file"
    try:
        with Image.open(path) as image:
            image.load()  # forces a full decode, not just the header
    except (UnidentifiedImageError, OSError, ValueError) as error:
        return f"not a decodable image ({type(error).__name__})"
    return None


def perceptual_hash(path: Path) -> str:
    """64-bit perceptual hash (pHash) of the greyscale image, as 16 hex characters.

    Unlike SHA-256, pHash stays the same when an image is re-saved, slightly resized or
    re-compressed, so it finds *near*-duplicates.
    """
    import imagehash

    with Image.open(path) as image:
        return str(imagehash.phash(image.convert("L")))


def dataset_version(source: str, index_file: Path) -> str:
    """Identify a dataset by its source and a short hash of its index file
    (``metadata.csv`` or ``splits.csv``): same files -> same version string."""
    return f"{source}-{sha256_file(index_file)[:12]}"


def relative_to_root(path: Path, root: Path) -> str:
    """POSIX path relative to ``root`` when possible (portable between machines)."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_from_root(path_text: str, root: Path) -> Path:
    """Inverse of :func:`relative_to_root`: a stored relative path is read against ``root``.

    This is what makes ``artifacts/`` portable: a checkpoint trained in Colab is stored as
    ``artifacts/checkpoints/<run>.pt`` and is found again on the student's laptop.
    """
    path = Path(path_text)
    return path if path.is_absolute() else root / path
