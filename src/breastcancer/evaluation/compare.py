"""One comparison table for all four methods, measured the same way on the same split.

For every method the most relevant recorded run of that split is used: BUSI before synthetic,
real before smoke, newest first. A method without any run shows ``not yet measured``; a run
whose metric is undefined (e.g. precision with no "Po" answers) shows ``n/a``.
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from breastcancer.db.repository import RunRow, list_runs

METHODS = ("baseline_majority", "baseline_rule", "resnet101", "vit_b16")
NOT_MEASURED = "not yet measured"
METRICS = ("recall", "precision", "accuracy", "f1", "auc", "uncertain_rate")


def run_source(run: RunRow) -> str:
    """``busi`` or ``synthetic`` (lower-case), from the run parameters or dataset version."""
    source = str(run.params.get("source") or run.dataset_version.split("-")[0])
    return source.lower()


def is_smoke(run: RunRow) -> bool:
    return bool(run.params.get("smoke", False))


def _rank(run: RunRow) -> tuple[bool, bool, str]:
    return (run_source(run) == "busi", not is_smoke(run), run.created_at)


@dataclass(frozen=True)
class CompareRow:
    """One method and its selected run (or ``None``)."""

    method: str
    run: RunRow | None

    def metric(self, name: str) -> float | None:
        return None if self.run is None else getattr(self.run, name)

    @property
    def latency_ms(self) -> float | None:
        if self.run is None:
            return None
        value = self.run.params.get("latency_ms_per_image")
        return None if value is None else float(value)

    @property
    def n_parameters(self) -> int | None:
        if self.run is None:
            return None
        value = self.run.params.get("n_parameters")
        return None if value is None else int(value)


def select_runs(conn: sqlite3.Connection, split: str, source: str = "auto") -> list[CompareRow]:
    """Pick one run per method for ``split`` (``source``: auto, busi or synthetic)."""
    rows: list[CompareRow] = []
    for method in METHODS:
        runs = list_runs(conn, method=method, split=split)
        if source != "auto":
            runs = [run for run in runs if run_source(run) == source]
        rows.append(CompareRow(method, max(runs, key=_rank) if runs else None))
    return rows


def mixes_datasets(rows: list[CompareRow]) -> bool:
    """True if the selected runs were measured on different data (do not compare them)."""
    return len({row.run.dataset_version for row in rows if row.run is not None}) > 1


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _fmt_params(row: CompareRow) -> str:
    n = row.n_parameters
    if n is None:
        return "n/a"
    if n == 0:
        return "0 (no learning)"
    return f"{n / 1e6:.1f} M"


def method_label(row: CompareRow) -> str:
    if row.run is not None and is_smoke(row.run):
        return f"{row.method} (smoke)"
    return row.method


def to_markdown(rows: list[CompareRow], split: str) -> str:
    """Markdown table (Recall = recall of "Po", the primary KPI)."""
    header = (
        "| Method | Recall (Po) | Precision | Accuracy | F1 | AUC | Uncertain rate | "
        "Latency (ms/image) | Parameters | Data | Run |"
    )
    lines = [f"# Comparison on the `{split}` split", "", header, "|" + "---|" * 11]
    for row in rows:
        if row.run is None:
            cells = [NOT_MEASURED] * 8 + ["-", "-"]
        else:
            latency = row.latency_ms
            cells = [_fmt(row.metric(m)) for m in METRICS] + [
                "n/a" if latency is None else f"{latency:.1f}",
                _fmt_params(row),
                row.run.dataset_version,
                f"`{row.run.run_id}`",
            ]
        lines.append(f"| {method_label(row)} | " + " | ".join(cells) + " |")
    lines.append("")
    if any(row.run is not None and is_smoke(row.run) for row in rows):
        lines.append(
            "Rows marked **(smoke)** come from tiny code-check runs (random weights, 1 epoch, "
            "few images). They are not results."
        )
    if mixes_datasets(rows):
        lines.append(
            "**Warning:** the rows were measured on different data (see the Data column); "
            "only rows with the same Data value are comparable."
        )
    lines.append("")
    return "\n".join(lines)


def write_comparison(rows: list[CompareRow], split: str, out_dir: Path) -> tuple[Path, Path]:
    """Write ``compare_<split>.md`` and ``compare_<split>.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"compare_{split}.md"
    md_path.write_text(to_markdown(rows, split), encoding="utf-8", newline="\n")
    csv_path = out_dir / f"compare_{split}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["method", *METRICS, "latency_ms_per_image", "n_parameters", "smoke",
             "dataset_version", "run_id"]
        )  # fmt: skip
        for row in rows:
            if row.run is None:
                writer.writerow([row.method] + [NOT_MEASURED] * 10)
                continue
            writer.writerow(
                [row.method]
                + ["" if row.metric(m) is None else row.metric(m) for m in METRICS]
                + [row.latency_ms, row.n_parameters, is_smoke(row.run),
                   row.run.dataset_version, row.run.run_id]
            )  # fmt: skip
    return md_path, csv_path
