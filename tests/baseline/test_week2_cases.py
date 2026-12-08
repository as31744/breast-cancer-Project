"""The 11 Week-2 test cases of the rule baseline (tasks/03_synthetic_and_baseline.md)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from breastcancer.baseline.week2_cases import CaseWorkspace, run_week2_cases


@pytest.fixture(scope="module")
def ws(tmp_path_factory: pytest.TempPathFactory) -> Iterator[CaseWorkspace]:
    workspace = CaseWorkspace(tmp_path_factory.mktemp("week2"))
    yield workspace
    workspace.close()


def test_tc1_benign_is_jo(ws: CaseWorkspace) -> None:
    outcome = ws.run("syn_0013")
    assert outcome.status == "ok"
    assert outcome.answer == "Jo"


def test_tc2_malignant_is_po(ws: CaseWorkspace) -> None:
    outcome = ws.run("syn_0025")
    assert outcome.status == "ok"
    assert outcome.answer == "Po"


def test_tc3_normal_has_no_lesion(ws: CaseWorkspace) -> None:
    outcome = ws.run("syn_0001")
    assert (outcome.answer, outcome.triage, outcome.area) == ("Jo", "no_lesion", 0)


def test_tc4_square(ws: CaseWorkspace) -> None:
    outcome = ws.run("square_10x10")
    assert outcome.answer == "Jo"
    assert (outcome.area, outcome.perimeter) == (100, 36)
    assert outcome.irregularity == pytest.approx(1.031, abs=0.001)


def test_tc5_cross(ws: CaseWorkspace) -> None:
    outcome = ws.run("cross_shape")
    assert outcome.answer == "Po"
    assert (outcome.area, outcome.perimeter) == (171, 112)
    assert outcome.irregularity == pytest.approx(5.838, abs=0.001)


def test_tc6_empty_file_is_invalid_without_crash(ws: CaseWorkspace) -> None:
    outcome = ws.run("empty_file")
    assert outcome.status == "invalid"
    assert "empty file" in outcome.reason


def test_tc7_missing_path_is_invalid_without_crash(ws: CaseWorkspace) -> None:
    outcome = ws.run("this_file_does_not_exist")
    assert outcome.status == "invalid"
    assert "does not exist" in outcome.reason


def test_tc8_blank_image_has_no_division_by_zero(ws: CaseWorkspace) -> None:
    outcome = ws.run("blank_no_lesion")
    assert (outcome.answer, outcome.triage, outcome.area) == ("Jo", "no_lesion", 0)
    assert outcome.irregularity is None


def test_tc9_byte_copy_is_duplicate(tmp_path: Path) -> None:
    workspace = CaseWorkspace(tmp_path)  # own workspace: needs an empty database
    try:
        first = workspace.run("syn_0025")
        second = workspace.run("syn_0025_copy")
        assert first.status == "ok"
        assert second.status == "duplicate"
        assert second.duplicate_of == "syn_0025"
        assert workspace.count_images_with_same_hash_as("syn_0025") == 1
    finally:
        workspace.close()


def test_tc10_19_pixels_is_no_lesion(ws: CaseWorkspace) -> None:
    outcome = ws.run("tiny_19px")
    assert (outcome.answer, outcome.triage, outcome.area) == ("Jo", "no_lesion", 19)


def test_tc11_20_pixels_is_a_lesion(ws: CaseWorkspace) -> None:
    outcome = ws.run("tiny_20px")
    assert (outcome.answer, outcome.triage) == ("Jo", "no")
    assert (outcome.area, outcome.perimeter) == (20, 14)
    assert outcome.irregularity == pytest.approx(0.780, abs=0.001)


def test_test_log_runner_reports_all_cases_passing(tmp_path: Path) -> None:
    results = run_week2_cases(tmp_path)
    assert [r.case_id for r in results] == [f"TC{i}" for i in range(1, 12)]
    assert all(r.passed for r in results), [r for r in results if not r.passed]
