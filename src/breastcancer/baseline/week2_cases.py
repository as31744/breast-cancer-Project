"""The 11 Week-2 test cases of the rule baseline, runnable outside pytest.

``bc baseline test-log`` uses :func:`run_week2_cases` to write ``docs/TEST_LOG.md`` with the
expected and the *actually observed* result of every case. The pytest versions live in
``tests/baseline/test_week2_cases.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from breastcancer.baseline.rules import ShapeRuleBaseline
from breastcancer.baseline.run import BaselineItem, PreparedImage, prepare_image
from breastcancer.config import BaselineConfig
from breastcancer.data.synthetic import generate, generate_test_cases, read_metadata
from breastcancer.db.connection import connect, transaction

TOLERANCE = 0.001


@dataclass(frozen=True)
class CaseResult:
    """Expected vs observed outcome of one test case."""

    case_id: str
    input_name: str
    expected: str
    actual: str
    passed: bool


@dataclass(frozen=True)
class CaseOutcome:
    """What the baseline did with one file."""

    status: str  # ok / invalid / duplicate
    reason: str
    answer: str | None  # "Po" / "Jo" / None when not processed
    triage: str | None
    area: int | None
    perimeter: int | None
    irregularity: float | None
    duplicate_of: str | None


class CaseWorkspace:
    """Synthetic images + test inputs + an empty database in ``workdir``."""

    def __init__(self, workdir: Path, config: BaselineConfig | None = None) -> None:
        self.config = config or BaselineConfig()
        self.synthetic_dir = workdir / "synthetic"
        self.cases_dir = workdir / "test_cases"
        generate(self.synthetic_dir)
        self.case_files = generate_test_cases(self.cases_dir, self.synthetic_dir)
        self.labels = {r.image_id: r for r in read_metadata(self.synthetic_dir)}
        self.conn = connect(workdir / "week2_cases.db")
        self.rule = ShapeRuleBaseline(self.config.min_area, self.config.irregularity_t)

    def path_for(self, name: str) -> Path:
        """Path of a synthetic image (``syn_0013``) or a test input (``square_10x10``)."""
        if name in self.labels:
            return self.synthetic_dir / f"{name}.png"
        if name in self.case_files:
            return self.case_files[name]
        return self.cases_dir / f"{name}.png"  # e.g. a missing file for TC7

    def run(self, name: str) -> CaseOutcome:
        """Process one file exactly like ``bc baseline`` does and return the outcome."""
        record = self.labels.get(name)
        item = BaselineItem(
            path=self.path_for(name),
            image_id=name,
            source="synthetic",
            true_class=record.true_class if record else None,  # type: ignore[arg-type]
            label=record.label if record else None,
        )
        with transaction(self.conn):
            prepared: PreparedImage = prepare_image(self.conn, item, self.config)
        if prepared.status != "ok" or prepared.features is None:
            return CaseOutcome(
                prepared.status, prepared.reason, None, None, None, None, None,
                prepared.duplicate_of,
            )  # fmt: skip
        decision = self.rule.predict(prepared.features)
        return CaseOutcome(
            status="ok",
            reason=decision.reason,
            answer="Po" if decision.predicted_label == 1 else "Jo",
            triage=decision.triage,
            area=prepared.features.lesion_area_px,
            perimeter=prepared.features.perimeter_px,
            irregularity=prepared.features.irregularity,
            duplicate_of=None,
        )

    def count_images_with_same_hash_as(self, image_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM images WHERE sha256 = "
            "(SELECT sha256 FROM images WHERE image_id = ?)",
            (image_id,),
        ).fetchone()
        return int(row[0])

    def close(self) -> None:
        self.conn.close()


def _describe(outcome: CaseOutcome) -> str:
    if outcome.status != "ok":
        detail = f" of {outcome.duplicate_of}" if outcome.duplicate_of else ""
        return f"{outcome.status}{detail} ({outcome.reason})"
    irregularity = "None" if outcome.irregularity is None else f"{outcome.irregularity:.3f}"
    return (
        f"{outcome.answer}, {outcome.triage}, A = {outcome.area}, P = {outcome.perimeter}, "
        f"irregularity = {irregularity}"
    )


def _close(value: float | None, expected: float) -> bool:
    return value is not None and math.isclose(value, expected, abs_tol=TOLERANCE)


@dataclass(frozen=True)
class Expect:
    """Expected outcome of a single-file case; ``None`` fields are not checked."""

    status: str = "ok"
    answer: str | None = None
    triage: str | None = None
    area: int | None = None
    perimeter: int | None = None
    irregularity: float | None = None
    irregularity_is_none: bool = False
    reason_contains: str | None = None

    def matches(self, o: CaseOutcome) -> bool:
        checks = [o.status == self.status]
        if self.answer is not None:
            checks.append(o.answer == self.answer)
        if self.triage is not None:
            checks.append(o.triage == self.triage)
        if self.area is not None:
            checks.append(o.area == self.area)
        if self.perimeter is not None:
            checks.append(o.perimeter == self.perimeter)
        if self.irregularity is not None:
            checks.append(_close(o.irregularity, self.irregularity))
        if self.irregularity_is_none:
            checks.append(o.status == "ok" and o.irregularity is None)
        if self.reason_contains is not None:
            checks.append(self.reason_contains in o.reason)
        return all(checks)


# (id, file to process, input shown in the log, expected text, expectation)
SINGLE_FILE_CASES: list[tuple[str, str, str, str, Expect]] = [
    ("TC1", "syn_0013", "syn_0013.png (benign)", "Jo, ok", Expect(answer="Jo")),
    ("TC2", "syn_0025", "syn_0025.png (malignant)", "Po, ok", Expect(answer="Po")),
    (
        "TC3",
        "syn_0001",
        "syn_0001.png (normal)",
        "Jo, no_lesion, A = 0",
        Expect(answer="Jo", triage="no_lesion", area=0),
    ),
    (
        "TC4",
        "square_10x10",
        "square_10x10.png",
        "Jo, A = 100, P = 36, irregularity = 1.031",
        Expect(answer="Jo", area=100, perimeter=36, irregularity=1.031),
    ),
    (
        "TC5",
        "cross_shape",
        "cross_shape.png",
        "Po, A = 171, P = 112, irregularity = 5.838",
        Expect(answer="Po", area=171, perimeter=112, irregularity=5.838),
    ),
    (
        "TC6",
        "empty_file",
        "empty_file.png",
        "invalid (empty file), no crash",
        Expect(status="invalid", reason_contains="empty file"),
    ),
    (
        "TC7",
        "does_not_exist",
        "missing path",
        "invalid (does not exist), no crash",
        Expect(status="invalid", reason_contains="does not exist"),
    ),
    (
        "TC8",
        "blank_no_lesion",
        "blank_no_lesion.png",
        "Jo, no_lesion, A = 0, irregularity = None",
        Expect(answer="Jo", triage="no_lesion", area=0, irregularity_is_none=True),
    ),
    (
        "TC10",
        "tiny_19px",
        "tiny_19px.png",
        "Jo, no_lesion, A = 19",
        Expect(answer="Jo", triage="no_lesion", area=19),
    ),
    (
        "TC11",
        "tiny_20px",
        "tiny_20px.png",
        "Jo, ok, A = 20, P = 14, irregularity = 0.780",
        Expect(answer="Jo", triage="no", area=20, perimeter=14, irregularity=0.780),
    ),
]


def _run_duplicate_case(ws: CaseWorkspace) -> tuple[str, bool]:
    """TC9: the byte copy of syn_0025 must be recognised as a duplicate, not inserted."""
    first = ws.run("syn_0025")
    second = ws.run("syn_0025_copy")
    rows = ws.count_images_with_same_hash_as("syn_0025")
    actual = f"1st: {first.status}; 2nd: {_describe(second)}; images rows = {rows}"
    passed = (
        first.status == "ok"
        and second.status == "duplicate"
        and second.duplicate_of == "syn_0025"
        and rows == 1
    )
    return actual, passed


def _case_definitions(
    ws: CaseWorkspace,
) -> list[tuple[str, str, str, Callable[[], tuple[str, bool]]]]:
    """(id, input, expected text, check) for every case, in TC order."""

    def single(name: str, expect: Expect) -> Callable[[], tuple[str, bool]]:
        def run() -> tuple[str, bool]:
            outcome = ws.run(name)
            return _describe(outcome), expect.matches(outcome)

        return run

    cases = [
        (case_id, shown, expected, single(name, expect))
        for case_id, name, shown, expected, expect in SINGLE_FILE_CASES
    ]
    cases.append(
        (
            "TC9",
            "syn_0025.png then syn_0025_copy.png",
            "2nd is duplicate of syn_0025; images has 1 row",
            lambda: _run_duplicate_case(ws),
        )
    )
    return sorted(cases, key=lambda case: int(case[0][2:]))


def run_week2_cases(workdir: Path, config: BaselineConfig | None = None) -> list[CaseResult]:
    """Run all 11 cases in a fresh workspace and return expected vs actual."""
    workspace = CaseWorkspace(workdir, config)
    results: list[CaseResult] = []
    try:
        for case_id, input_name, expected, check in _case_definitions(workspace):
            try:
                actual, passed = check()
            except Exception as error:  # a crash is a failed case, not a crashed report
                actual, passed = f"crashed: {type(error).__name__}: {error}", False
            results.append(CaseResult(case_id, input_name, expected, actual, passed))
    finally:
        workspace.close()
    return results


def render_test_log(results: list[CaseResult], command: str, timestamp: str) -> str:
    """Markdown for ``docs/TEST_LOG.md``."""
    passed = sum(r.passed for r in results)
    lines = [
        "# Test log: Week-2 baseline cases",
        "",
        f"Generated by `{command}` on {timestamp} from a real run of the rule baseline",
        "(fresh synthetic data, fresh temporary database). Do not edit by hand.",
        "",
        f"**Result: {passed}/{len(results)} passed.**",
        "",
        "| ID | Input | Expected | Actual | Result |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        verdict = "PASS" if r.passed else "FAIL"
        actual = r.actual.replace("|", "\\|")
        lines.append(f"| {r.case_id} | {r.input_name} | {r.expected} | {actual} | {verdict} |")
    lines.append("")
    return "\n".join(lines)
