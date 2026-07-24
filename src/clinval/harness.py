"""The harness: run every check and issue a go/no-go verdict.

The verdict is deliberately blunt. A validation report that ends in a paragraph
of nuance gets read as approval. This ends in one of three words, and every
FAIL names the specific thing that has to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import calibration, leakage, netbenefit, operating, subgroups, temporal
from .cohort import Cohort
from .config import Gates

BLOCKING = {
    "patient_overlap",
    "single_feature_dominance",
    "informative_missingness",
    "temporal_leakage",
    "net_benefit",
    "operating_point",
}


@dataclass
class ValidationResult:
    verdict: str
    headline: dict
    checks: list[dict]
    operating_points: pd.DataFrame
    cohort_summary: dict
    gates: Gates
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "headline": self.headline,
            "blockers": self.blockers,
            "warnings": self.warnings,
            "cohort": self.cohort_summary,
            "checks": self.checks,
            "operating_points": self.operating_points.to_dict("records"),
        }


def validate(
    cohort: Cohort,
    predictions: np.ndarray,
    gates: Gates,
    train_patients: set | None = None,
    test_patients: set | None = None,
    feature_time_cols: dict[str, str] | None = None,
    seed: int = 17,
) -> ValidationResult:
    y = cohort.y
    p = np.asarray(predictions, dtype=float)
    if len(p) != len(y):
        raise ValueError(f"got {len(p)} predictions for {len(y)} encounters")

    checks: list[dict] = leakage.run_all(
        cohort.X,
        y,
        train_patients=train_patients,
        test_patients=test_patients,
        total_patients=cohort.n_patients,
        frame=cohort.frame,
        prediction_time_col=cohort.time_col,
        feature_time_cols=feature_time_cols,
    )

    sweep = operating.budget_sweep(y, p, cohort.lead_times_hours())
    point = operating.operating_point(
        y, p, cohort.lead_times_hours(), gates.alerts_per_100_encounters
    )
    checks.append(_assess_operating_point(point, gates))
    checks.append(netbenefit.summarise(y, p))
    checks.append(
        calibration.assess(
            y, p, gates.max_calibration_slope_error, gates.max_expected_calibration_error
        )
    )
    if cohort.subgroup_cols:
        checks.append(
            subgroups.assess(
                cohort.frame,
                y,
                p,
                cohort.subgroup_cols,
                point["score_threshold"],
                gates.min_subgroup_auc_ratio,
                seed=seed,
            )
        )
    checks.append(temporal.assess(cohort.frame, y, p, cohort.time_col, gates.max_temporal_auc_drop))

    failed = [c["check"] for c in checks if c["status"] == "FAIL"]
    blockers = [c for c in failed if c in BLOCKING]
    warnings = [c for c in failed if c not in BLOCKING]
    verdict = "NO-GO" if blockers else ("CONDITIONAL" if warnings else "GO")

    return ValidationResult(
        verdict=verdict,
        headline={
            "auc": round(float(roc_auc_score(y, p)), 4),
            "ppv_at_budget": point["ppv"],
            "sensitivity_at_budget": point["sensitivity"],
            "number_needed_to_evaluate": point["number_needed_to_evaluate"],
            "median_lead_time_hours": point["median_lead_time_hours"],
        },
        checks=checks,
        operating_points=sweep,
        cohort_summary=cohort.summary(),
        gates=gates,
        blockers=blockers,
        warnings=warnings,
    )


def _assess_operating_point(point: dict, gates: Gates) -> dict:
    reasons = []
    if point["ppv"] < gates.min_ppv_at_budget:
        reasons.append(
            f"PPV {point['ppv']:.2f} below the floor of {gates.min_ppv_at_budget:.2f} "
            f"({point['number_needed_to_evaluate']} charts reviewed per true case)"
        )
    if point["sensitivity"] < gates.min_sensitivity_at_budget:
        reasons.append(
            f"sensitivity {point['sensitivity']:.3f} below {gates.min_sensitivity_at_budget:.2f} "
            "at the funded alert budget"
        )
    lead = point["median_lead_time_hours"]
    if lead is not None and lead < gates.min_median_lead_time_hours:
        reasons.append(
            f"median warning of {lead:.1f}h is below the {gates.min_median_lead_time_hours}h "
            "needed for the intervention to change anything"
        )
    share = point["share_alerts_under_1h_warning"]
    if share is not None and share > gates.max_share_alerts_under_1h:
        reasons.append(
            f"{share:.0%} of caught events fire under an hour ahead -- the model is largely "
            "detecting deterioration that is already obvious"
        )
    return {
        "check": "operating_point",
        **point,
        "status": "FAIL" if reasons else "PASS",
        "detail": "; ".join(reasons)
        if reasons
        else "usable at the funded alert budget with adequate warning time",
    }
