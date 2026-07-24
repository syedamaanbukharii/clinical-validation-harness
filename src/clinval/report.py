"""Markdown validation report.

Written for the committee that has to sign off, not for the person who built
the model: verdict first, blockers next, evidence last.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .harness import ValidationResult

SYMBOL = {"PASS": "PASS", "FAIL": "FAIL", "SKIPPED": "n/a"}


def render(result: ValidationResult, model_name: str) -> str:
    h = result.headline
    lines = [
        f"# Validation report -- {model_name}",
        "",
        f"## Verdict: {result.verdict}",
        "",
    ]
    if result.blockers:
        lines += [
            "Deployment is blocked. The following must be resolved and the model revalidated:",
            "",
            *[f"- **{b}** -- {_detail(result, b)}" for b in result.blockers],
            "",
        ]
    if result.warnings:
        lines += [
            "Non-blocking findings requiring a documented mitigation:",
            "",
            *[f"- {w} -- {_detail(result, w)}" for w in result.warnings],
            "",
        ]
    if result.verdict == "GO":
        lines += ["No blocking findings. Proceed to a silent-mode pilot before live alerting.", ""]

    lines += [
        "## Headline",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| AUC | {h['auc']} |",
        f"| PPV at {result.gates.alerts_per_100_encounters:g} alerts/100 | {h['ppv_at_budget']} |",
        f"| Sensitivity at that budget | {h['sensitivity_at_budget']} |",
        f"| Charts reviewed per true case | {h['number_needed_to_evaluate']} |",
        f"| Median warning time (hours) | {h['median_lead_time_hours']} |",
        "",
        "AUC is listed first because it is always asked for, and last in importance. "
        "The row that decides whether this can be switched on is the number of charts a "
        "nurse reviews per true case.",
        "",
        "## Cohort",
        "",
        "| | |",
        "| --- | --- |",
        *[f"| {k.replace('_', ' ')} | {v} |" for k, v in result.cohort_summary.items()],
        "",
        "## Checks",
        "",
        "| check | result | finding |",
        "| --- | --- | --- |",
    ]
    for check in result.checks:
        lines.append(
            f"| {check['check']} | {SYMBOL.get(check['status'], check['status'])} | "
            f"{check.get('detail', '')} |"
        )

    lines += ["", "## What each alert budget buys", ""]
    cols = [
        "alerts_per_100_encounters",
        "ppv",
        "sensitivity",
        "number_needed_to_evaluate",
        "median_lead_time_hours",
    ]
    table: pd.DataFrame = result.operating_points[cols]
    lines.append("| " + " | ".join(c.replace("_", " ") for c in cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")

    lines += [
        "",
        "## Acceptance thresholds applied",
        "",
        "```",
        *[f"{k} = {v}" for k, v in vars(result.gates).items()],
        "```",
        "",
        "These are clinical decisions, not modelling ones. Changing them changes the verdict "
        "and must be recorded.",
        "",
    ]
    return "\n".join(lines)


def _detail(result: ValidationResult, check_name: str) -> str:
    for check in result.checks:
        if check["check"] == check_name:
            return check.get("detail", "")
    return ""


def write(result: ValidationResult, model_name: str, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.lower().replace(" ", "_")
    md_path = out_dir / f"validation_{slug}.md"
    json_path = out_dir / f"validation_{slug}.json"
    md_path.write_text(render(result, model_name))
    json_path.write_text(json.dumps(result.to_dict(), indent=2, default=str))
    return md_path, json_path
