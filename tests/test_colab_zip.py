"""The Colab zip (scripts/make_colab_zip.py) and the notebook cell that unpacks it.

The zip must contain everything ``pip install -e .`` needs and nothing private or heavy:
no .venv/, .git/, data/, artifacts/, databases, checkpoints or secrets.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import nbformat
import pytest

from breastcancer.config import PROJECT_ROOT

ZIP_SCRIPT = PROJECT_ROOT / "scripts" / "make_colab_zip.py"
NOTEBOOK = PROJECT_ROOT / "notebooks" / "train_colab.ipynb"


def _load_zip_script() -> ModuleType:
    # scripts/ is not a package, so the module is loaded from its file path.
    spec = importlib.util.spec_from_file_location("make_colab_zip", ZIP_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


zip_script = _load_zip_script()


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture()
def fake_project(tmp_path: Path) -> Path:
    """A small project tree with every kind of file the zip must keep or skip."""
    root = tmp_path / "project"
    keep = [
        "pyproject.toml",
        "README.md",
        "configs/default.yaml",
        "src/breastcancer/__init__.py",
        "src/breastcancer/data/split.py",  # source code named data/: must be kept
        "notebooks/train_colab.ipynb",
        ".streamlit/config.toml",
        ".gitignore",
    ]
    skip = [
        "data/raw/busi/benign (1).png",
        "demo_images/malignant (1).png",
        "artifacts/bc.db",
        "artifacts/checkpoints/run.pt",
        ".venv/Lib/site-packages/torch/__init__.py",
        ".git/HEAD",
        "kaggle.json",
        ".env",
        ".env.local",
        ".streamlit/secrets.toml",
        "src/breastcancer/__pycache__/cli.cpython-311.pyc",
        ".mypy_cache/3.11/cache.json",
        "notes/local.db",
        "model.pth",
        "breastcancer_colab.zip",
        "artifacts.zip",
    ]
    for relative in keep + skip:
        _write(root / relative)
    return root


def _relative_names(names: list[str]) -> set[str]:
    prefix = zip_script.TOP_FOLDER + "/"
    assert all(name.startswith(prefix) for name in names)
    return {name.removeprefix(prefix) for name in names}


# --------------------------------------------------------------------------- the zip


def test_zip_keeps_code_and_skips_data_caches_and_secrets(fake_project: Path) -> None:
    names = zip_script.make_zip(fake_project, fake_project / "breastcancer_colab.zip")
    assert _relative_names(names) == {
        "pyproject.toml",
        "README.md",
        "configs/default.yaml",
        "src/breastcancer/__init__.py",
        "src/breastcancer/data/split.py",
        "notebooks/train_colab.ipynb",
        ".streamlit/config.toml",
        ".gitignore",
    }
    assert zip_script.forbidden_entries(names) == []


def test_zip_entries_use_forward_slashes(fake_project: Path) -> None:
    names = zip_script.make_zip(fake_project, fake_project.parent / "out.zip")
    assert not any("\\" in name for name in names)


def test_forbidden_entries_are_detected() -> None:
    top = zip_script.TOP_FOLDER
    bad = [
        f"{top}/data/raw/x.png",
        f"{top}/demo_images/x.png",
        f"{top}/artifacts/bc.db",
        f"{top}/.venv/x.py",
        f"{top}/.git/HEAD",
        f"{top}/kaggle.json",
        f"{top}/sub/.env",
        f"{top}\\src\\breastcancer\\cli.py",
    ]
    good = [f"{top}/src/breastcancer/data/split.py", f"{top}/pyproject.toml"]
    assert zip_script.forbidden_entries(bad + good) == bad


def test_zip_refuses_a_folder_without_pyproject(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        zip_script.make_zip(tmp_path, tmp_path / "x.zip")


def test_zip_of_the_real_project_is_complete_and_clean(tmp_path: Path) -> None:
    names = zip_script.make_zip(PROJECT_ROOT, tmp_path / "breastcancer_colab.zip")
    relative = _relative_names(names)
    for needed in (
        "pyproject.toml",
        "README.md",  # pyproject.toml names it as the readme, so pip needs it
        "configs/default.yaml",
        "schema/schema.sql",
        "src/breastcancer/cli.py",
        "src/breastcancer/data/split.py",
        "notebooks/train_colab.ipynb",
    ):
        assert needed in relative, needed
    assert zip_script.forbidden_entries(names) == []
    excluded = (".venv/", ".git/", "data/", "artifacts/", "demo_images/")
    assert not any(name.startswith(excluded) for name in relative)


# --------------------------------------------------------------------------- notebook unpacking


def _notebook_unpack_function() -> Callable[[bytes, Path], None]:
    """``unpack_project`` exactly as written in the notebook's step-2 cell.

    Only that function is taken from the cell (via ``ast``), so the Colab-only parts
    (``google.colab``, ``/content``) are not executed here.
    """
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    cell = next(c.source for c in notebook.cells if "def unpack_project" in c.source)
    tree = ast.parse(cell)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "unpack_project"
    )
    namespace: dict[str, Any] = {"io": io, "shutil": shutil, "zipfile": zipfile, "Path": Path}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "notebook", "exec"), namespace)
    unpack: Callable[[bytes, Path], None] = namespace["unpack_project"]
    return unpack


def _zip_bytes(entries: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in entries.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_notebook_unpacks_the_zip_made_by_the_script(fake_project: Path, tmp_path: Path) -> None:
    out = tmp_path / "breastcancer_colab.zip"
    zip_script.make_zip(fake_project, out)
    target = tmp_path / "content" / "breast-cancer-ai"
    _notebook_unpack_function()(out.read_bytes(), target)
    assert (target / "pyproject.toml").exists()
    assert (target / "src" / "breastcancer" / "data" / "split.py").exists()
    assert not (target / "data").exists()
    assert not (target.parent / "_zip_staging").exists()


@pytest.mark.parametrize(
    "entries",
    [
        {"pyproject.toml": "p", "src/breastcancer/cli.py": "c"},  # no top folder
        {"proj\\pyproject.toml": "p", "proj\\src\\breastcancer\\cli.py": "c"},  # backslashes
    ],
    ids=["no-top-folder", "windows-backslashes"],
)
def test_notebook_unpacks_other_zip_layouts(entries: dict[str, str], tmp_path: Path) -> None:
    target = tmp_path / "breast-cancer-ai"
    _notebook_unpack_function()(_zip_bytes(entries), target)
    assert (target / "pyproject.toml").read_text(encoding="utf-8") == "p"
    assert (target / "src" / "breastcancer" / "cli.py").read_text(encoding="utf-8") == "c"


def test_notebook_update_keeps_data_and_artifacts(tmp_path: Path) -> None:
    target = tmp_path / "breast-cancer-ai"
    unpack = _notebook_unpack_function()
    unpack(_zip_bytes({"p/pyproject.toml": "old", "p/src/breastcancer/cli.py": "old"}), target)
    _write(target / "data" / "processed" / "splits.csv", "split")
    _write(target / "artifacts" / "bc.db", "db")
    unpack(_zip_bytes({"p/pyproject.toml": "new", "p/src/breastcancer/cli.py": "new"}), target)
    assert (target / "src" / "breastcancer" / "cli.py").read_text(encoding="utf-8") == "new"
    assert (target / "data" / "processed" / "splits.csv").read_text(encoding="utf-8") == "split"
    assert (target / "artifacts" / "bc.db").read_text(encoding="utf-8") == "db"


def test_notebook_rejects_a_zip_without_pyproject(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _notebook_unpack_function()(_zip_bytes({"photo.png": "x"}), tmp_path / "target")


def test_notebook_offers_zip_upload_and_github() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    source = "\n".join(cell.source for cell in notebook.cells)
    for needed in ("REPO_URL", "ZIP_PATH", "files.upload()", "UPDATE_CODE",
                   "scripts/make_colab_zip.py"):  # fmt: skip
        assert needed in source, needed
