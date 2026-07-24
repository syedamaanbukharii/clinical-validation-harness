# clinval — pre-deployment validation for clinical prediction models

A harness that takes a clinical model and a cohort and answers one question:
**should this be switched on?** It checks the things that break clinical models in the
ward and never show up in an AUC — patient-level leakage, treatment leakage, warning
time, net benefit, calibration, subgroup equity, temporal drift — and ends in a
one-word verdict.

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Dependencies](https://img.shields.io/badge/runtime%20deps-4-green)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why

Sepsis early-warning models are the canonical case. Vendor-reported discrimination sits
around 0.76–0.83. When one widely deployed model was externally validated across a large
health system, it reached an AUC of 0.63, missed roughly two thirds of sepsis cases, and
generated alerts on a large fraction of all hospitalised patients — an enormous review
burden for the cases it did catch.

Nothing in a training notebook would have predicted that. The failures were structural:
the label was defined by clinician behaviour, the split did not respect patients, the
alert fired too late to change management, and the alert volume exceeded what a ward
could absorb. Every one of those is mechanically detectable *before* deployment, and
none of them moves the AUC in the direction you would expect.

This package is the check that should have run first.

---

## What it checks

| Check | Blocks deployment | What it catches |
| --- | --- | --- |
| `patient_overlap` | yes | The same person in train and test. Row-level splitting causes it silently. |
| `single_feature_dominance` | yes | A lone feature separating the outcome almost by itself — nearly always an artefact of care, not physiology. |
| `informative_missingness` | yes | Whether a test was *ordered* predicts the outcome. The model is learning clinician suspicion, which does not exist at prediction time. |
| `temporal_leakage` | yes | A feature timestamped after the moment of prediction. |
| `operating_point` | yes | PPV, sensitivity, charts-per-true-case and warning time at the alert budget the ward will actually fund. |
| `net_benefit` | yes | Decision curve analysis. Does the model beat "treat everyone" and "treat no one" across the plausible threshold range? |
| `calibration` | no | Cox intercept and slope, expected calibration error. A threshold policy needs real probabilities. |
| `subgroup_equity` | no | Bootstrapped AUC by stratum; flags only when the whole interval sits below tolerance, so small strata don't fail on noise. |
| `temporal_stability` | no | Discrimination period by period. |

Acceptance thresholds live in one `Gates` dataclass, are printed in every report, and are
explicitly framed as clinical decisions rather than modelling ones.

---

## The demo is the argument

`make demo` runs five scenarios through the harness. Four contain a planted, named defect.

```
scenario                       AUC    PPV  lead h  verdict / blockers
---------------------------------------------------------------------------------------
Honest baseline              0.799   0.40    12.8  NO-GO  <- operating_point
Honest, 20 alerts per 100    0.799   0.33    13.8  GO
Treatment leakage            0.905   0.63    13.8  NO-GO  <- single_feature_dominance,
                                                           informative_missingness,
                                                           temporal_leakage
Patient overlap              0.773   0.41    12.8  NO-GO  <- patient_overlap
Late alarm                   0.835   0.22     3.2  NO-GO  <- operating_point
```

Read the AUC column on its own and you would ship the wrong model three times over:

- **Treatment leakage** has the best AUC in the table. Adding `antibiotics_ordered` — a
  consequence of a clinician already being worried — lifts it from 0.80 to 0.91. In
  production that column does not exist at the moment the alert must fire.
- **Late alarm** has the best AUC of the non-leaky models, 0.835. It is blocked because
  it gives a median of 3.2 hours' warning. Nothing about the AUC tells you the alert
  arrives after the decision has already been made.
- **Patient overlap** has a *lower* AUC than the honest baseline. The invalid split did
  not obviously inflate anything here — which is exactly why the check is structural. You
  cannot look at a number and tell whether your split was valid.
- The **same honest model** is NO-GO at 10 alerts per 100 encounters and GO at 20. The
  model did not change; the ward's review capacity did. Alert budget belongs in the
  validation, not in a footnote.

---

## Quickstart

```bash
git clone https://github.com/USERNAME/clinical-validation-harness.git
cd clinical-validation-harness
make env install
make demo     # five scenarios, reports written to reports/
make test     # 30 tests
```

Against your own extract:

```bash
clinval validate \
  --cohort $PHI_DATA_DIR/sepsis_cohort.csv \
  --predictions preds.csv \
  --features heart_rate_max,resp_rate_max,sbp_min,spo2_min,wbc,creatinine,age \
  --subgroups age,sex \
  --alert-budget 10 \
  --name "NEWS2 + labs v3"
```

Required cohort columns: `encounter_id`, `patient_id`, `prediction_time`, `event_time`,
`label`, and the features. `event_time` is not optional — without it there is no lead-time
analysis, and lead time is the difference between an early-warning system and an expensive
one. Exit code is 2 on NO-GO, so it drops into a pipeline.

---

## About the data

The simulator in `simulate.py` exists to validate the *detector*, not to make claims about
any model's performance. Every flag plants a specific defect and a test asserts the
corresponding check fires. That is a use synthetic data can support, because the ground
truth is the thing being controlled.

It cannot support a performance claim, and this repository makes none. Reported numbers in
the demo are properties of the simulator. For real evidence, point `load_cohort_csv` at
MIMIC-IV, eICU-CRD, or your own warehouse extract — the harness does not care where the
cohort came from.

The simulator is tuned so single-feature AUCs land around 0.65–0.70 and overall
discrimination around 0.78–0.80, which is roughly where real inpatient deterioration
models sit. A simulator that produced 0.95 would make every check look easy.

---

## Secrets and patient data

Two rules, four lines of configuration, no bespoke tooling:

1. **`.gitignore`** excludes `.env`, keys and credentials; all of `data/`; all of
   `reports/`; and every `*.csv`, `*.parquet`, `*.dta`, `*.sav` outside `examples/`.
   `.env.example` is the single tracked exception.
2. **CI** fails if any of those are tracked. `pre-commit` runs `gitleaks` and
   `detect-private-key` locally.

Reports are git-ignored as well as data. A validation report contains cohort counts and
subgroup sizes, and a stratum of eleven patients in a named hospital is re-identifying.
`PHI_DATA_DIR` points at an absolute path outside the repository by default, so the extract
never sits inside the working tree in the first place.

```bash
cp .env.example .env
pre-commit install
```

Already committed something sensitive? Removing it from the tree is not enough — purge it
from history with `git filter-repo --path <file> --invert-paths --force`, force-push, and
rotate the credential. If it was patient data rather than a credential, that is a reportable
disclosure, and the git step is the least important part of your response.

---

## Layout

```
src/clinval/
├── cohort.py       the contract: five columns, or the harness refuses to run
├── simulate.py     cohort simulator with switchable, named defects
├── leakage.py      patient overlap, feature dominance, informative missingness, timing
├── operating.py    alert budget, PPV, NNE, lead time
├── netbenefit.py   decision curve analysis
├── calibration.py  Cox intercept/slope, ECE
├── subgroups.py    bootstrapped performance by stratum
├── temporal.py     discrimination by period
├── harness.py      runs everything, issues GO / CONDITIONAL / NO-GO
├── report.py       markdown for the committee that signs off
├── config.py       stdlib .env reader plus the acceptance gates
└── cli.py
```

Four runtime dependencies: numpy, pandas, scikit-learn, scipy. No web framework, no
container, no settings library, no orchestrator. The harness is a library and a CLI, and a
fifth dependency should have to argue for itself.

---

## Design notes

**Why the operating point blocks and calibration does not.** A miscalibrated model can be
recalibrated in an afternoon. A model that cannot be run at the funded alert budget, or
that warns too late to act on, has no fix short of a different model.

**Why race is rejected as an input but age and sex are not.** Age and sex carry real
physiological signal. Race does not; race-corrected clinical algorithms — eGFR, spirometry,
VBAC — encoded disparities as biology and have been withdrawn. `Cohort` raises on a
race-like feature and merely records when a subgroup column is also an input. This is the
opposite of the lending case, where age and sex are the prohibited inputs, and getting the
direction backwards is a real and common mistake.

**Why lead time is measured only on caught events.** A model's median lead time across the
cohort is irrelevant if the alerts it actually raises cluster on patients about to
deteriorate. `operating_point` filters to true positives before taking the median, which is
what makes the late-alarm scenario detectable.

**Why the verdict is one word.** A validation report that ends in a paragraph of nuance
gets read as approval.

---

## Limitations

- Point-in-time prediction only; no continuous or repeated-scoring evaluation, where
  alert-per-patient-day accounting differs.
- Net benefit assumes the harm ratio implied by the threshold, which is a simplification
  of a real cost-effectiveness analysis.
- The equity analysis tests performance parity, which is one fairness definition among
  several and does not detect proxy encoding of protected attributes.
- Nothing here addresses prospective silent-mode evaluation, which should still happen
  before live alerting even after a GO.

## License

MIT — see [LICENSE](LICENSE).
# clinical-validation-harness
