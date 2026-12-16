"""Task 08 hand-off checks: the Colab notebook, the README commands, the evidence script and
that nothing forbidden (data, checkpoints, databases, secrets) is tracked by git."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import nbformat
import pytest
import typer

from breastcancer.cli import app
from breastcancer.config import PROJECT_ROOT
from breastcancer.data.files import relative_to_root, resolve_from_root

NOTEBOOK = PROJECT_ROOT / "notebooks" / "train_colab.ipynb"
NOTEBOOK_BUILDER = PROJECT_ROOT / "scripts" / "build_colab_notebook.py"
EVIDENCE_SCRIPT = PROJECT_ROOT / "scripts" / "collect_evidence.sh"
README = PROJECT_ROOT / "README.md"
MAKEFILE = PROJECT_ROOT / "Makefile"

# Files that must never be in git: checkpoints, databases, images (dataset), secrets, and
# anything below data/ or artifacts/.
FORBIDDEN_IN_GIT = re.compile(
    r"\.(pt|pth|db|png|jpg|jpeg)$|(^|/)kaggle\.json$|(^|/)\.env$|^(data|artifacts)/"
)


# --------------------------------------------------------------------------- helpers


def _code_cells() -> list[str]:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    return [cell.source for cell in notebook.cells if cell.cell_type == "code"]


def _shell_lines(cell_source: str) -> str:
    """Only the ``!...`` shell lines of a notebook cell (Python lines are not shell syntax)."""
    return "\n".join(line for line in cell_source.splitlines() if line.lstrip().startswith("!"))


def _bash_blocks(markdown: str) -> list[str]:
    return re.findall(r"```bash\n(.*?)```", markdown, flags=re.DOTALL)


def _bc_calls(shell_text: str) -> list[list[str]]:
    """Every ``bc ...`` call in shell text (also ``!bc`` in a notebook), as the arguments
    after ``bc``. Comments are ignored, ``a && b`` counts as two calls."""
    calls: list[list[str]] = []
    for line in shell_text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        line = line.removeprefix("!").split(" #", 1)[0]
        for part in line.split("&&"):
            tokens = shlex.split(part)
            if "bc" in tokens:
                calls.append(tokens[tokens.index("bc") + 1 :])
    return calls


def _assert_bc_call_exists(args: list[str]) -> None:
    """Walk the real Typer command tree: every sub-command and option must exist.

    Typer bundles its own copy of Click, so a group is recognised by its ``commands`` dict.
    """
    command: Any = typer.main.get_command(app)
    rest = list(args)
    while hasattr(command, "commands") and rest and not rest[0].startswith("-"):
        name = rest.pop(0)
        assert name in command.commands, f"`bc {' '.join(args)}`: unknown command {name!r}"
        command = command.commands[name]
    options = {"--help"}
    for param in command.params:
        options.update(param.opts)
        options.update(param.secondary_opts)
    for token in rest:
        if token.startswith("--"):
            assert token.split("=")[0] in options, f"`bc {' '.join(args)}`: unknown {token}"


def _make_targets() -> set[str]:
    text = MAKEFILE.read_text(encoding="utf-8")
    return set(re.findall(r"^([A-Za-z][\w-]*):", text, flags=re.MULTILINE))


# --------------------------------------------------------------------------- notebook


def test_notebook_is_valid_and_not_executed() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert cell.outputs == []
            assert cell.execution_count is None
    assert notebook.metadata["accelerator"] == "GPU"


def test_notebook_is_up_to_date_with_its_builder(tmp_path: Path) -> None:
    out = tmp_path / "train_colab.ipynb"
    subprocess.run(
        [sys.executable, str(NOTEBOOK_BUILDER), "--out", str(out)], check=True, capture_output=True
    )
    assert out.read_text(encoding="utf-8") == NOTEBOOK.read_text(encoding="utf-8"), (
        "run `uv run python scripts/build_colab_notebook.py` after changing the builder"
    )


def test_notebook_follows_the_task_order() -> None:
    source = "\n".join(_code_cells())
    steps = [
        "nvidia-smi",
        "REPO_URL",
        "pip install -q -e .",
        "userdata.get(",
        "bc data download && bc data ingest && bc data split && bc data report",
        "bc baseline run --source busi --split val",
        "bc train --model resnet101 --epochs 25 --lr 3e-5 --patience 5",
        "bc train --model vit_b16 --epochs 25 --lr 3e-5 --patience 5",
        "bc compare --split val",
        "bc gradcam --run",
        "bc evaluate --split test --final",
        "make_archive",
        "drive.mount",
        "files.download(archive)",
    ]
    positions = [source.find(step) for step in steps]
    assert all(position >= 0 for position in positions), dict(zip(steps, positions, strict=True))
    assert positions == sorted(positions)


def test_final_test_evaluation_is_commented_out() -> None:
    for cell in _code_cells():
        for line in cell.splitlines():
            if "--split test" in line:
                assert line.lstrip().startswith("#"), line


def test_notebook_contains_no_kaggle_secret() -> None:
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert not re.search(r"\b[0-9a-f]{32}\b", text)  # shape of a Kaggle API key
    assert not re.search(r"KAGGLE_KEY\"\]\s*=\s*[\"']", text)  # no literal assignment


def test_notebook_bc_commands_exist() -> None:
    calls = [call for cell in _code_cells() for call in _bc_calls(_shell_lines(cell))]
    assert len(calls) >= 9
    for call in calls:
        _assert_bc_call_exists(call)


# --------------------------------------------------------------------------- README + docs


def test_readme_bc_commands_exist() -> None:
    calls = [call for block in _bash_blocks(README.read_text(encoding="utf-8"))
             for call in _bc_calls(block)]  # fmt: skip
    assert len(calls) >= 15
    for call in calls:
        _assert_bc_call_exists(call)


def test_readme_make_targets_exist() -> None:
    used = set(re.findall(r"\bmake ([a-z][\w-]*)", README.read_text(encoding="utf-8")))
    assert used, "the README should document the make targets"
    assert used <= _make_targets(), used - _make_targets()
    assert {"setup", "check", "app", "data", "smoke", "baseline-synthetic"} <= used


def test_readme_kpis_say_not_measured_yet() -> None:
    assert "nuk është matur ende" in README.read_text(encoding="utf-8")


def test_unknown_bc_command_is_detected() -> None:
    with pytest.raises(AssertionError):
        _assert_bc_call_exists(["data", "explode"])
    with pytest.raises(AssertionError):
        _assert_bc_call_exists(["train", "--model", "resnet101", "--turbo"])


def test_docs_for_hand_off_exist() -> None:
    ai_usage = (PROJECT_ROOT / "docs" / "AI_USAGE.md").read_text(encoding="utf-8")
    assert "Claude Code was used to implement tasks 01–08 from the specs in tasks/" in ai_usage
    architecture = (PROJECT_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for diagram in ("flowchart", "sequenceDiagram", "erDiagram"):
        assert diagram in architecture


def test_evidence_script_collects_the_required_outputs() -> None:
    script = EVIDENCE_SCRIPT.read_text(encoding="utf-8")
    assert script.startswith("#!/usr/bin/env bash")
    assert "artifacts/evidence" in script
    for command in ('"$MAKE" check', '"$MAKE" baseline-synthetic', "bc db show",
                    "bc compare --split val"):  # fmt: skip
        assert command in script
    # The script must not train or touch the test split.
    assert "bc train" not in script
    assert "--final" not in script


# --------------------------------------------------------------------------- git + portability


def test_no_data_checkpoint_db_or_secret_is_tracked_by_git() -> None:
    git = shutil.which("git")
    if git is None or not (PROJECT_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(
        [git, "ls-files"], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    assert tracked, "git ls-files returned nothing"
    forbidden = [path for path in tracked if FORBIDDEN_IN_GIT.search(path)]
    assert forbidden == []


def test_checkpoint_paths_survive_a_copy_to_another_machine(tmp_path: Path) -> None:
    colab_root = tmp_path / "colab" / "breast-cancer-ai"
    laptop_root = tmp_path / "laptop" / "project"
    stored = relative_to_root(colab_root / "artifacts" / "checkpoints" / "run.pt", colab_root)
    assert stored == "artifacts/checkpoints/run.pt"
    assert resolve_from_root(stored, laptop_root) == laptop_root / stored
    outside = tmp_path / "elsewhere" / "run.pt"
    assert resolve_from_root(relative_to_root(outside, colab_root), laptop_root) == (
        outside.resolve()
    )
