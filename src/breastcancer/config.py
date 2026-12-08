"""Typed project configuration.

Every constant from CLAUDE.md §5 lives in ``configs/default.yaml``. This module loads that
file into validated settings objects. Any value can be overridden with an environment
variable that starts with ``BC_``; nested keys are joined with ``__``::

    BC_SEED=7
    BC_THRESHOLDS__T_LOW=0.30
    BC_PATHS__DB_PATH=/tmp/test.db

Precedence (highest first): environment variable > YAML file > default in this module.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

# Name of the environment variable that may point to another YAML config file.
CONFIG_FILE_ENV = "BC_CONFIG_FILE"


def _find_project_root() -> Path:
    """Return the repository root (the folder that holds ``configs/default.yaml``).

    The package is installed in editable mode (``uv sync`` / ``pip install -e .``), so the
    root is two levels above ``src/breastcancer``. The current directory is a fallback.
    """
    candidates = [Path(__file__).resolve().parents[2], Path.cwd()]
    for candidate in candidates:
        if (candidate / "configs" / "default.yaml").exists():
            return candidate
    return candidates[0]


PROJECT_ROOT = _find_project_root()
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class SplitConfig(BaseModel):
    """Train / val / test fractions. They must be positive and sum to 1."""

    train: float = Field(0.70, gt=0, lt=1)
    val: float = Field(0.15, gt=0, lt=1)
    test: float = Field(0.15, gt=0, lt=1)

    @model_validator(mode="after")
    def _fractions_sum_to_one(self) -> SplitConfig:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1, got {total:.4f}")
        return self


class ThresholdConfig(BaseModel):
    """Triage thresholds: p >= t_high -> yes, p <= t_low -> no, otherwise uncertain."""

    t_low: float = Field(0.35, ge=0, le=1)
    t_high: float = Field(0.65, ge=0, le=1)

    @model_validator(mode="after")
    def _low_below_high(self) -> ThresholdConfig:
        if not self.t_low < self.t_high:
            raise ValueError(f"t_low ({self.t_low}) must be smaller than t_high ({self.t_high})")
        return self


class BaselineConfig(BaseModel):
    """Constants of the non-AI shape-rule baseline."""

    dark_threshold: int = Field(60, ge=0, le=255)
    min_area: int = Field(20, ge=0)
    irregularity_t: float = Field(1.60, gt=0)
    image_size: int = Field(128, gt=0)


class KpiConfig(BaseModel):
    """Project targets (used for reports and charts, never to fake results)."""

    recall_yes: float = 0.85
    accuracy: float = 0.80
    latency_s: float = 3.0
    uncertain_rate: float = 0.20


class TrainingConfig(BaseModel):
    """Default hyper-parameters for ResNet-101 / ViT-B/16 training."""

    lr: float = Field(1e-4, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    batch_size: int = Field(16, gt=0)
    epochs: int = Field(12, gt=0)
    patience: int = Field(3, gt=0)
    grad_clip: float = Field(1.0, gt=0)


class PathsConfig(BaseModel):
    """Where data, artifacts and the SQLite database live."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    db_path: Path = Path("artifacts/bc.db")


class BusiConfig(BaseModel):
    """Kaggle dataset handle and the raw counts we expect (sanity check only)."""

    kaggle_handle: str = "aryashah2k/breast-ultrasound-images-dataset"
    expected_counts: dict[str, int] = Field(
        default_factory=lambda: {"benign": 437, "malignant": 210, "normal": 133}
    )


class Settings(BaseSettings):
    """All project settings. Use :func:`get_settings` to obtain the shared instance."""

    model_config = SettingsConfigDict(env_prefix="BC_", env_nested_delimiter="__", extra="ignore")

    seed: int = 42
    img_size: int = Field(224, gt=0)
    split: SplitConfig = Field(default_factory=SplitConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)
    kpi: KpiConfig = Field(default_factory=KpiConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    busi: BusiConfig = Field(default_factory=BusiConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment variables win over values passed in (which come from the YAML file).
        return (env_settings, init_settings)

    @model_validator(mode="after")
    def _resolve_paths(self) -> Settings:
        # Relative paths are relative to the project root, not to the current directory,
        # so `bc` behaves the same wherever it is started from.
        for name in ("data_dir", "artifacts_dir", "db_path"):
            value: Path = getattr(self.paths, name)
            if not value.is_absolute():
                setattr(self.paths, name, (PROJECT_ROOT / value).resolve())
        return self

    # Convenience folders derived from the three configured paths.
    @property
    def raw_dir(self) -> Path:
        return self.paths.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.paths.data_dir / "processed"

    @property
    def synthetic_dir(self) -> Path:
        return self.paths.data_dir / "synthetic"

    @property
    def checkpoints_dir(self) -> Path:
        return self.paths.artifacts_dir / "checkpoints"

    @property
    def reports_dir(self) -> Path:
        return self.paths.artifacts_dir / "reports"

    @property
    def splits_csv(self) -> Path:
        return self.processed_dir / "splits.csv"


def load_settings(config_path: Path | None = None) -> Settings:
    """Load settings from a YAML file (default ``configs/default.yaml``) plus env overrides.

    Raises ``pydantic.ValidationError`` when a value is invalid, e.g. split fractions that
    do not sum to 1 or ``t_low >= t_high``.
    """
    if config_path is None:
        env_path = os.environ.get(CONFIG_FILE_ENV)
        config_path = Path(env_path) if env_path else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"{config_path} must contain a YAML mapping")
            data = loaded
    return Settings(**data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the shared settings instance (cached; call ``get_settings.cache_clear()``
    in tests after changing environment variables)."""
    return load_settings()
