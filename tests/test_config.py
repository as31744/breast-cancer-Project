"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from breastcancer.config import (
    PROJECT_ROOT,
    Settings,
    SplitConfig,
    ThresholdConfig,
    load_settings,
)


def test_default_config_loads_with_domain_constants() -> None:
    settings = load_settings()
    assert settings.seed == 42
    assert settings.img_size == 224
    assert (settings.split.train, settings.split.val, settings.split.test) == (0.70, 0.15, 0.15)
    assert (settings.thresholds.t_low, settings.thresholds.t_high) == (0.35, 0.65)
    assert settings.baseline.dark_threshold == 60
    assert settings.baseline.min_area == 20
    assert settings.baseline.irregularity_t == pytest.approx(1.60)
    assert settings.kpi.recall_yes == pytest.approx(0.85)


def test_relative_paths_resolve_against_project_root() -> None:
    settings = load_settings()
    assert settings.paths.db_path == (PROJECT_ROOT / "artifacts" / "bc.db").resolve()
    assert settings.splits_csv.name == "splits.csv"


def test_split_fractions_must_sum_to_one() -> None:
    with pytest.raises(ValidationError, match="sum to 1"):
        SplitConfig(train=0.7, val=0.2, test=0.2)


def test_low_threshold_must_be_below_high() -> None:
    with pytest.raises(ValidationError, match="smaller than"):
        ThresholdConfig(t_low=0.7, t_high=0.6)
    with pytest.raises(ValidationError):
        ThresholdConfig(t_low=0.5, t_high=0.5)


def test_invalid_yaml_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("split:\n  train: 0.5\n  val: 0.3\n  test: 0.3\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_settings(bad)


def test_env_variable_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BC_SEED", "7")
    monkeypatch.setenv("BC_THRESHOLDS__T_LOW", "0.30")
    settings = load_settings()
    assert settings.seed == 7
    assert settings.thresholds.t_low == pytest.approx(0.30)
    assert settings.thresholds.t_high == pytest.approx(0.65)


def test_settings_defaults_match_yaml() -> None:
    assert Settings().model_dump() == load_settings().model_dump()
