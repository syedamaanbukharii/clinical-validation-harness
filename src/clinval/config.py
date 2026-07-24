"""Configuration and secrets.

Deliberately stdlib-only. A clinical project has exactly two kinds of secret --
a warehouse DSN and a path to PHI -- and neither justifies a settings framework.
Everything else lives in a thresholds file that is meant to be read and argued
over by clinicians, so it stays as plain YAML-free Python defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into os.environ without overwriting."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@dataclass(frozen=True)
class Gates:
    """Acceptance thresholds. These are clinical decisions, not modelling ones,
    so they are stated once, in one place, and cited in the report."""

    alerts_per_100_encounters: float = 10.0
    min_ppv_at_budget: float = 0.20
    min_sensitivity_at_budget: float = 0.50
    min_median_lead_time_hours: float = 4.0
    max_share_alerts_under_1h: float = 0.25
    max_calibration_slope_error: float = 0.20  # |slope - 1|
    max_expected_calibration_error: float = 0.05
    min_subgroup_auc_ratio: float = 0.90  # worst subgroup vs overall
    max_temporal_auc_drop: float = 0.05
    require_net_benefit_above_treat_all: bool = True


@dataclass(frozen=True)
class Settings:
    phi_data_dir: Path = field(default_factory=lambda: Path(os.environ.get("PHI_DATA_DIR", "data")))
    warehouse_dsn: str = field(default_factory=lambda: os.environ.get("WAREHOUSE_DSN", ""))
    reports_dir: Path = field(default_factory=lambda: ROOT / "reports")
    random_seed: int = field(default_factory=lambda: int(os.environ.get("RANDOM_SEED", "17")))
    gates: Gates = field(default_factory=Gates)


load_dotenv()
settings = Settings()
