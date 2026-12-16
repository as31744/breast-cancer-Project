"""Build notebooks/train_colab.ipynb from the cell texts below.

The notebook is generated (not hand-edited) so that it stays small, reviewable in git and
identical on every machine. It is validated with ``nbformat`` but never executed here:
full training happens in Google Colab, not on the development laptop.

Usage:
    uv run python scripts/build_colab_notebook.py            # writes the notebook
    uv run python scripts/build_colab_notebook.py --out x.ipynb
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "notebooks" / "train_colab.ipynb"

# Each entry is ("md" | "code", text). Markdown is Albanian (user-facing), code comments English.
CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# Trajnimi i plotë në Google Colab — Breast Cancer (Po / Jo)

Projekt universitar (ECS-609 Hyrje në IA): klasifikim binar i imazheve me ultrazë të gjirit.
Pyetja: **a ka imazhi shenja kanceri? Po (1) / Jo (0).** Sistemi është ndihmë për vendim,
jo diagnozë.

Ky notebook është i hollë: e gjithë logjika është në paketën `breastcancer`, këtu vetëm
thirren komandat `bc`. Hapat:

1. kontrollon GPU-në, merr kodin (zip-i `breastcancer_colab.zip` ose git clone) dhe e instalon;
2. lexon kredencialet e Kaggle (pa i shkruar në notebook);
3. shkarkon BUSI, heq dublikatat, e ndan 70 / 15 / 15 (seed 42) dhe shkruan raportin;
4. ekzekuton bazën pa IA në val;
5. trajnon ResNet-101 (modeli kryesor) dhe ViT-B/16 (krahasim), deri në 25 epoka secili;
6. krahason metodat në val dhe krijon Grad-CAM për ResNet-101;
7. paketon `artifacts/` (checkpoint-et, raportet, `bc.db`) për shkarkim.

**Para se të filloni:** *Runtime → Change runtime type → T4 GPU*, pastaj *Runtime → Run all*.

**Kujdes:** seti i testit nuk preket këtu. Qeliza e vlerësimit final (hapi 9) është e
komentuar dhe ekzekutohet vetëm një herë, në javën 5.""",
    ),
    ("md", "## 1. GPU-ja"),
    (
        "code",
        """# A T4 GPU makes 12 epochs feasible; on CPU the training would take very long.
!nvidia-smi -L || echo "Nuk u gjet GPU: Runtime -> Change runtime type -> T4 GPU"
""",
    ),
    (
        "md",
        """## 2. Kodi i projektit

Dy mënyra:

- **Zip, pa GitHub (e paracaktuar):** në laptop, në dosjen e projektit, ekzekutoni
  `uv run python scripts/make_colab_zip.py`. Krijohet `breastcancer_colab.zip`, pa `.venv/`,
  `.git/`, `data/`, `artifacts/`, `*.db` dhe pa sekrete (`kaggle.json`, `.env`).
  Lëreni `REPO_URL` bosh: qeliza shfaq butonin **Choose Files** për ta ngarkuar.
  Nëse butoni nuk punon, ndalojeni qelizën, tërhiqeni zip-in te paneli **Files**
  (ikona e dosjes majtas, dosja `/content`) dhe ekzekutojeni qelizën përsëri.
- **GitHub:** vendosni `REPO_URL` (p.sh. `https://github.com/<përdoruesi>/breast-cancer-ai.git`).

Kodi vendoset te `/content/breast-cancer-ai`. Nëse qeliza ekzekutohet përsëri, kodi nuk
ngarkohet sërish. Për një version të ri të kodit vendosni `UPDATE_CODE = True`:
`data/` dhe `artifacts/` mbeten.""",
    ),
    (
        "code",
        """import io
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

REPO_URL = ""  # e.g. "https://github.com/<user>/breast-cancer-ai.git"; empty -> project zip
ZIP_PATH = Path("/content/breastcancer_colab.zip")  # used when dropped in the Files panel
UPDATE_CODE = False  # True -> load the code again; data/ and artifacts/ are kept
PROJECT_DIR = Path("/content/breast-cancer-ai")


def unpack_project(archive_bytes: bytes, target: Path) -> None:
    \"\"\"Unpack the project zip into ``target``.

    The zip may or may not have a top folder, so the folder with the shallowest
    pyproject.toml is used. Copying over an existing ``target`` replaces the code but keeps
    data/ and artifacts/, because the zip does not contain them.
    \"\"\"
    staging = target.parent / "_zip_staging"
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for entry in archive.infolist():
            # Zips made by Windows tools may use backslashes; Linux needs forward slashes.
            entry.filename = entry.filename.replace("\\\\", "/")
            archive.extract(entry, staging)
    found = sorted(staging.rglob("pyproject.toml"), key=lambda path: len(path.parts))
    if not found:
        raise FileNotFoundError("Zip-i nuk ka pyproject.toml: a është zip-i i projektit?")
    shutil.copytree(found[0].parent, target, dirs_exist_ok=True)
    shutil.rmtree(staging)


os.chdir("/content")  # a re-run must not start inside the project folder
if (PROJECT_DIR / "pyproject.toml").exists() and not UPDATE_CODE:
    print("Kodi është ngarkuar tashmë. Për kod të ri: UPDATE_CODE = True.")
elif REPO_URL:
    if PROJECT_DIR.exists():
        subprocess.run(["git", "-C", str(PROJECT_DIR), "pull"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(PROJECT_DIR)], check=True)
elif ZIP_PATH.exists():
    unpack_project(ZIP_PATH.read_bytes(), PROJECT_DIR)
    ZIP_PATH.unlink()  # so a later UPDATE_CODE run never picks up this old zip
else:
    from google.colab import files

    uploaded = files.upload()  # choose breastcancer_colab.zip
    if not uploaded:
        raise RuntimeError("Nuk u ngarkua asnjë skedar. Ekzekutojeni qelizën përsëri.")
    zip_name, zip_bytes = next(iter(uploaded.items()))
    unpack_project(zip_bytes, PROJECT_DIR)
    Path(zip_name).unlink(missing_ok=True)  # Colab also saves a copy in /content

os.chdir(PROJECT_DIR)
print("Dosja e projektit:", Path.cwd())
""",
    ),
    (
        "md",
        """Instalimi. Colab e ka tashmë PyTorch me CUDA; `pip` e mban atë sepse plotëson
`torch>=2.3`. Komanda `bc version` duhet të shkruajë `breastcancer 0.1.0`.""",
    ),
    (
        "code",
        """%pip install -q -e .
!bc version
""",
    ),
    (
        "md",
        """## 3. Kredencialet e Kaggle

Mënyra e preferuar: në Colab hapni **Secrets** (ikona e çelësit majtas), shtoni
`KAGGLE_USERNAME` dhe `KAGGLE_KEY` (vlerat nga `kaggle.json`) dhe aktivizoni
*Notebook access*. Nëse mungojnë, qeliza i kërkon në mënyrë interaktive (çelësi nuk shfaqet).
Çelësi nuk shkruhet kurrë në notebook dhe nuk printohet.""",
    ),
    (
        "code",
        """import os
from getpass import getpass

try:
    from google.colab import userdata

    os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
    print("Kredencialet e Kaggle u lexuan nga Colab Secrets.")
except Exception:  # secret missing or notebook access not granted
    # kagglehub.login() would keep the token inside this Python process only, but the
    # `!bc ...` commands below run as separate processes. Environment variables reach them.
    os.environ["KAGGLE_USERNAME"] = input("Kaggle username: ").strip()
    os.environ["KAGGLE_KEY"] = getpass("Kaggle key (nuk shfaqet): ").strip()
    print("Kredencialet u vendosën vetëm për këtë sesion.")
""",
    ),
    (
        "md",
        """## 4. Të dhënat BUSI

Shkarkim → ingest (maskat lidhen, dublikatat hiqen) → ndarje e ngrirë 70 / 15 / 15 →
raport me numrat realë.""",
    ),
    (
        "code",
        """!bc data download && bc data ingest && bc data split && bc data report
""",
    ),
    (
        "code",
        """from IPython.display import Markdown, display

display(Markdown(Path("artifacts/reports/dataset_report.md").read_text(encoding="utf-8")))
""",
    ),
    (
        "md",
        """## 5. Baza pa IA (val)

Dy metoda pa IA: *majority* (gjithmonë klasa më e shpeshtë) dhe *rregulli i formës*
(zona e errët më e madhe + parregullsia). Modelet duhet t'i mundin këto.""",
    ),
    (
        "code",
        """!bc baseline run --source busi --split val
""",
    ),
    (
        "md",
        """## 6. Trajnimi i modeleve

Të dyja modelet nisin nga peshat ImageNet dhe trajnohen me pesha klasash.

**Receta e trajnimit 2:** deri në 25 epoka, learning rate `3e-5` dhe early stopping me
patience 5. Në trajnimin 1 (12 epoka, `1e-4`, patience 3), val loss i ResNet-101 ishte më i
ulëti në epokën 3 dhe pastaj u rrit (mbipërshtatje), prandaj tani modeli mëson më ngadalë
dhe ka më shumë kohë. Mbahet epoka me val loss më të ulët.

Pragjet `T_LOW` / `T_HIGH` rregullohen **vetëm në val**. Checkpoint-et ruhen në
`artifacts/checkpoints/`.""",
    ),
    (
        "code",
        """# Recipe 2. Run 1 (2026-12-15) used --epochs 12 --lr 1e-4 --patience 3.
!bc train --model resnet101 --epochs 25 --lr 3e-5 --patience 5
""",
    ),
    (
        "code",
        """!bc train --model vit_b16 --epochs 25 --lr 3e-5 --patience 5
""",
    ),
    (
        "md",
        """## 7. Krahasimi në val

Tabela përfshin të katër metodat. `bc evaluate --split val` zgjedh modelin me AUC-në më të
lartë në val dhe vizaton matricën e konfuzionit dhe kurbën ROC.""",
    ),
    (
        "code",
        """!bc compare --split val
!bc evaluate --split val
""",
    ),
    (
        "code",
        """from IPython.display import Image, Markdown, display

reports = Path("artifacts/reports")
display(Markdown(reports.joinpath("compare_val.md").read_text(encoding="utf-8")))
charts = [reports / "compare_val.png"]
charts += sorted(reports.glob("*_val_confusion.png")) + sorted(reports.glob("*_val_roc.png"))
for chart in charts:
    if chart.exists():
        print(chart.name)
        display(Image(filename=str(chart)))
""",
    ),
    (
        "md",
        """## 8. Grad-CAM (ResNet-101)

Ku "shikoi" modeli? Merret run-i më i ri i vërtetë (jo smoke) i ResNet-101 nga `bc.db`.""",
    ),
    (
        "code",
        """import json
import sqlite3

# Newest real (non-smoke) ResNet-101 run recorded on val.
conn = sqlite3.connect("artifacts/bc.db")
rows = conn.execute(
    "SELECT run_id, params_json FROM model_runs "
    "WHERE method = 'resnet101' AND split = 'val' ORDER BY created_at DESC"
).fetchall()
conn.close()
RESNET_RUN = next(run_id for run_id, params in rows if not json.loads(params).get("smoke"))
print("ResNet-101 run:", RESNET_RUN)
""",
    ),
    (
        "code",
        """!bc gradcam --run {RESNET_RUN}
""",
    ),
    (
        "code",
        """display(Image(filename=f"artifacts/reports/gradcam_{RESNET_RUN}.png"))
""",
    ),
    (
        "md",
        """---
## 9. Vlerësimi final në test — VETËM NJË HERË (java 5)

**Kujdes.** Seti i testit përdoret vetëm një herë, në fund, pasi modeli dhe pragjet janë
zgjedhur në val. Mos e ekzekutoni "për provë": nëse pas tij ndryshoni diçka, testi bëhet
një val i dytë dhe rezultati nuk vlen më. Për ta ekzekutuar, hiqni `#` nga dy rreshtat
e fundit të qelizës.

---""",
    ),
    (
        "code",
        """# WARNING: run this cell ONCE, in week 5, after model and thresholds were chosen on val.
# It is the only place where the test split is used (the CLI refuses without --final).
# !bc evaluate --split test --final
# !bc compare --split test
""",
    ),
    (
        "md",
        """## 10. Ruajtja e rezultateve

Zip-i përmban `artifacts/`: checkpoint-et (`.pt` + `.json`), raportet dhe `bc.db`.
Në laptop: shpaketojeni në dosjen e projektit (zëvendëson `artifacts/`) dhe nisni aplikacionin
me `uv run streamlit run app/streamlit_app.py` (ose `make app`).
Me `COPY_TO_DRIVE = True` zip-i kopjohet edhe në Google Drive.""",
    ),
    (
        "code",
        """import shutil

archive = shutil.make_archive("/content/artifacts", "zip", root_dir=".", base_dir="artifacts")
print("U krijua:", archive)

COPY_TO_DRIVE = False  # True -> also copy the zip to Google Drive
if COPY_TO_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    shutil.copy(archive, "/content/drive/MyDrive/breast-cancer-artifacts.zip")
    print("U kopjua në Drive: MyDrive/breast-cancer-artifacts.zip")

from google.colab import files

files.download(archive)
""",
    ),
]


def build_notebook() -> nbformat.NotebookNode:
    """Return the notebook object (no outputs, Colab GPU metadata)."""
    cells = [
        new_markdown_cell(text) if kind == "md" else new_code_cell(text.rstrip("\n"))
        for kind, text in CELLS
    ]
    # Fixed cell ids (nbformat would pick random ones) keep the file identical on every build.
    for number, cell in enumerate(cells, start=1):
        cell.id = f"cell-{number:02d}"
    notebook = new_notebook(cells=cells)
    notebook.metadata.update(
        {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        }
    )
    return notebook


def write_notebook(path: Path) -> Path:
    """Build, validate and write the notebook; returns ``path``."""
    notebook = build_notebook()
    nbformat.validate(notebook)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = nbformat.writes(notebook)
    if not text.endswith("\n"):
        text += "\n"  # same ending as the end-of-file-fixer pre-commit hook expects
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    print(f"Wrote {write_notebook(args.out)}")


if __name__ == "__main__":
    main()
