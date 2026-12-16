"""Pack the project into ``breastcancer_colab.zip`` for Google Colab.

The zip holds what Colab needs to ``pip install -e .`` and run the notebook: code, configs,
schema, docs, tests and the notebook itself. It never holds:

- ``.venv/``, ``.git/`` and tool caches (Colab installs its own packages);
- ``data/``, ``artifacts/`` and ``demo_images/`` at the project root (the notebook downloads
  BUSI itself);
- databases and checkpoints (``*.db``, ``*.pt``, ``*.pth``);
- secrets (``kaggle.json``, ``.env``, ``.streamlit/secrets.toml``, key files).

Entry names always use ``/``, so the zip unpacks correctly on Linux (Colab). Zips made with
Windows PowerShell's ``Compress-Archive`` may use ``\\`` instead, and would also include
``.venv/`` unless it is excluded by hand.

Usage (the same on Windows, macOS and Linux):
    uv run python scripts/make_colab_zip.py
    uv run python scripts/make_colab_zip.py --out C:/Users/<name>/Desktop/breastcancer_colab.zip
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "breastcancer_colab.zip"
TOP_FOLDER = "breastcancer_colab"  # every entry sits below this folder inside the zip

# Skipped only directly below the project root: src/breastcancer/data/ is source code and
# must stay in the zip. demo_images/ holds BUSI images copied out to try the app.
EXCLUDED_ROOT_DIRS = {"data", "artifacts", "demo_images"}

# Skipped wherever they appear.
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    ".claude",  # local Claude Code settings, not part of the project
    "htmlcov",
    "dist",
    "build",
}

# File name patterns that are never packed (matched against the file name only).
EXCLUDED_FILE_PATTERNS = (
    # secrets
    "kaggle.json",
    ".env",
    ".env.*",
    "secrets.toml",
    "*.pem",
    "*.key",
    # data, checkpoints, databases
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.pt",
    "*.pth",
    # build and test leftovers, older zips (including this script's own output)
    "*.pyc",
    "*.zip",
    ".coverage",
    ".coverage.*",
    "coverage.xml",
    ".DS_Store",
)


def is_excluded_dir(relative_dir: PurePosixPath) -> bool:
    """True when the folder (relative to the project root) must not go into the zip."""
    name = relative_dir.name
    if name in EXCLUDED_DIRS or name.endswith(".egg-info"):
        return True
    return len(relative_dir.parts) == 1 and name in EXCLUDED_ROOT_DIRS


def is_excluded_file(relative_file: PurePosixPath) -> bool:
    """True when the file (relative to the project root) must not go into the zip."""
    return any(fnmatch.fnmatch(relative_file.name, pattern) for pattern in EXCLUDED_FILE_PATTERNS)


def collect_files(root: Path) -> list[PurePosixPath]:
    """Every file below ``root`` that belongs in the zip, sorted, relative to ``root``."""
    selected: list[PurePosixPath] = []
    for current, dir_names, file_names in os.walk(root):
        current_rel = PurePosixPath(Path(current).relative_to(root).as_posix())
        # Prune in place so os.walk never descends into .venv/, .git/, data/ and so on.
        dir_names[:] = sorted(name for name in dir_names if not is_excluded_dir(current_rel / name))
        for name in file_names:
            relative = current_rel / name
            if not is_excluded_file(relative):
                selected.append(relative)
    return sorted(selected)


def make_zip(root: Path, out: Path) -> list[str]:
    """Write the zip to ``out`` and return the entry names it contains."""
    if not (root / "pyproject.toml").exists():
        raise FileNotFoundError(f"{root} is not the project root (no pyproject.toml)")
    files = collect_files(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in files:
            archive.write(root / relative, arcname=f"{TOP_FOLDER}/{relative}")
    with zipfile.ZipFile(out) as archive:
        return archive.namelist()


def forbidden_entries(names: list[str]) -> list[str]:
    """Entries that should never be in the zip; an empty list means the zip is clean.

    This re-checks the finished zip independently of the walk above, as a second guard.
    """
    bad: list[str] = []
    for name in names:
        parts = PurePosixPath(name).parts[1:]  # drop the top folder
        relative = PurePosixPath(*parts)
        in_excluded_dir = any(
            is_excluded_dir(PurePosixPath(*parts[: depth + 1])) for depth in range(len(parts) - 1)
        )
        if "\\" in name or in_excluded_dir or is_excluded_file(relative):
            bad.append(name)
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out = args.out.resolve()
    names = make_zip(ROOT, out)
    bad = forbidden_entries(names)
    if bad:
        out.unlink()
        raise SystemExit(f"Refusing to keep the zip, forbidden entries: {bad}")
    size_kb = out.stat().st_size / 1024
    print(f"Wrote {out} ({len(names)} files, {size_kb:.0f} KB)")
    print("Excluded: .venv/, .git/, data/, artifacts/, caches, *.db, *.pt, secrets.")


if __name__ == "__main__":
    main()
