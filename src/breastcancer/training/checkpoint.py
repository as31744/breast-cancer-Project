"""Saving and loading model checkpoints (weights + metadata).

A checkpoint is one ``.pt`` file: ``{"state_dict": ..., "metadata": {...}}``. The metadata
holds only plain Python values, so it can be loaded safely with ``weights_only=True``.
Checkpoints are never committed to git.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import torch
from torch import nn

from breastcancer.config import PROJECT_ROOT
from breastcancer.models.factory import build_model


def git_commit_hash() -> str:
    """Current git commit (short), or ``"unknown"`` outside a git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def save_checkpoint(path: Path, model: nn.Module, metadata: dict[str, Any]) -> Path:
    """Save weights and metadata to ``path`` (folders are created)."""
    if "model_name" not in metadata:
        raise ValueError("metadata must contain 'model_name'")
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save({"state_dict": state, "metadata": metadata}, path)
    # Small JSON copy of the metadata, so listing models does not load hundreds of MB.
    metadata_path(path).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def metadata_path(path: Path) -> Path:
    """``run.pt`` -> ``run.json`` (metadata sidecar next to the checkpoint)."""
    return path.with_suffix(".json")


def load_checkpoint(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Return ``(state_dict, metadata)`` (tensors on the CPU)."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload["state_dict"], payload["metadata"]


def read_metadata(path: Path) -> dict[str, Any]:
    """Only the metadata of a checkpoint (used by the app's model list). Reads the JSON
    sidecar when present, otherwise the checkpoint itself."""
    sidecar = metadata_path(path)
    if sidecar.exists():
        loaded: dict[str, Any] = json.loads(sidecar.read_text(encoding="utf-8"))
        return loaded
    return load_checkpoint(path)[1]


def load_model(path: Path, device: torch.device | None = None) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model named in the metadata, load its weights, switch to eval mode."""
    state_dict, metadata = load_checkpoint(path)
    model = build_model(metadata["model_name"], pretrained=False)
    model.load_state_dict(state_dict)
    model.eval()
    if device is not None:
        model.to(device)
    return model, metadata
