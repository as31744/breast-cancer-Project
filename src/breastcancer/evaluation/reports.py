"""Static report charts (PNG) drawn from real predictions only.

Colours: one blue for a single series, blue + orange for two series (validated categorical
pair), a single-hue blue ramp for the confusion matrix. Every bar carries its value as text,
so no information depends on colour alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (CI, Colab, servers)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from breastcancer.evaluation.metrics import ConfusionCounts  # noqa: E402

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
REFERENCE = "#9c9c9c"
SERIES = ("#257de0", "#f47230")  # blue, orange
BLUE_RAMP = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_confusion_matrix(counts: ConfusionCounts, title: str, path: Path) -> Path:
    """2x2 matrix: rows = truth, columns = prediction; counts written in each cell."""
    matrix = np.array(counts.as_matrix())
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=max(1, int(matrix.max())))
    names = ["Jo (0)", "Po (1)"]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    for row in range(2):
        for col in range(2):
            value = int(matrix[row, col])
            dark_cell = value > 0.55 * max(1, int(matrix.max()))
            ax.text(
                col,
                row,
                f"{cell_names[row][col]}\n{value}",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if dark_cell else TEXT,
            )
    ax.set_title(title, fontsize=10)
    _style(ax)
    return _save(fig, path)


def plot_roc(y_true: Sequence[int], scores: Sequence[float], title: str, path: Path) -> Path | None:
    """ROC curve with its AUC; ``None`` when only one class is present (no curve exists)."""
    if len(set(y_true)) < 2:
        return None
    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(list(y_true), list(scores))
    auc = roc_auc_score(list(y_true), list(scores))
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=REFERENCE, label="chance")
    ax.plot(fpr, tpr, linewidth=2, color=SERIES[0], label=f"model (AUC {auc:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (recall)")
    ax.grid(color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=TEXT)
    ax.set_title(title, fontsize=10)
    _style(ax)
    return _save(fig, path)


def plot_comparison(
    labels: Sequence[str],
    recalls: Sequence[float],
    accuracies: Sequence[float],
    target_recall: float,
    title: str,
    path: Path,
) -> Path | None:
    """Grouped bars of recall and accuracy per method, with the recall target as a line."""
    if not labels:
        return None
    x = np.arange(len(labels))
    width = 0.36
    gap = 0.02  # small surface gap between the two bars of a group
    fig, ax = plt.subplots(figsize=(max(5.0, 1.6 * len(labels) + 1.5), 4.2))
    for offset, values, name, color in (
        (-(width + gap) / 2, recalls, "Recall (Po)", SERIES[0]),
        ((width + gap) / 2, accuracies, "Accuracy", SERIES[1]),
    ):
        bars = ax.bar(x + offset, values, width, label=name, color=color, zorder=3)
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT,
            )
    ax.axhline(target_recall, color=TEXT_SECONDARY, linestyle="--", linewidth=1, zorder=2)
    ax.text(
        len(labels) - 0.5,
        target_recall + 0.01,
        f"target recall {target_recall:.2f}",
        ha="right",
        va="bottom",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    # Legend above the plot area so it never covers a bar label.
    ax.legend(
        frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2,
        labelcolor=TEXT,
    )  # fmt: skip
    ax.set_title(title, fontsize=10, pad=24)
    _style(ax)
    return _save(fig, path)
