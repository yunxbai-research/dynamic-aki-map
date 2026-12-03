# Intraoperative AKI risk alerts

Run the alert evaluation after installing the repository and running the synthetic
example in the README. The example below derives a cutoff from synthetic
development predictions and applies the same cutoff to a synthetic external cohort.

```sh
python -m aki_map.alerts \
  --development outputs/demo/development_synthetic_predictions.csv \
  --external outputs/demo/external_synthetic_predictions.csv \
  --output outputs/demo-alerts
```

### Input and study cutoff

Provide one indexed anesthesia episode per patient. The external CSV must include
every 5-minute boundary from minute 60 up to but excluding anesthesia end. Retain
rows where MAP, the MAP threshold or predicted risk is missing. Rows outside
the assessment window are ignored. The synthetic example has MAP observations at
every boundary.

| Column | Definition |
|---|---|
| patient_id | Patient identifier, read as text |
| elapsed_min, duration_min | Minutes from anesthesia start to assessment and to anesthesia end, respectively |
| any_aki | Postoperative AKI outcome (0 or 1), constant within patient |
| probability_any_aki | Predicted AKI probability at assessment, from 0 to 1 |
| current_map | Latest eligible recorded or derived MAP at assessment (mm Hg), carried forward for at most 10 minutes from the measurement timestamp |
| target_map | Individualized MAP threshold at assessment (mm Hg), blank when unavailable |

In the study, the cutoff was the lowest of the top 20% of UNION patients' maximum
out-of-fold probabilities (round the patient count up and include all ties).
The unrounded probability was 0.055039435625076294 (5.50% in the paper).
Omit `--development` to apply this study cutoff unchanged. For a new derivation,
supply an out-of-fold development grid with at least one available risk estimate
for every development patient. Outcome labels are used only to evaluate alerts.
Study-trained model predictions and patient records are held separately.

### Full-cohort alerts

The fixed-risk rule flags a patient at the first assessment meeting or exceeding
the risk cutoff. The pressure rule flags a patient at the first MAP strictly below
65 mm Hg, including times without a model prediction or pressure target.
The denominator for sensitivity is all patients who developed AKI. The denominator
for positive predictive value is patients who met that rule. Consecutive positive
5-minute assessments form one episode. The timing results count AKI cases whose
first alert occurred after minute 60, including the subset with at least 30 minutes
remaining before anesthesia end.

### Comparisons at the same number of patients selected

These retrospective comparisons use assessments with available risk, current MAP
and an individualized threshold. For each external cohort, each rule selects 20%
of patients with at least one such assessment, rounded to the nearest patient.
Each patient counts once. The three paired comparisons are:

1. Highest serial risk versus risk at the first common assessment.
2. Among assessments with MAP below the individualized threshold, highest risk
   versus largest MAP shortfall.
3. Highest risk during a breach of the individualized threshold versus highest
   risk during a breach of 65 mm Hg.

Only patients with at least one qualifying breach can be selected by a
breach-based rule. A rule with too few eligible patients is reported as
unestimable at the specified budget. This can occur with synthetic inputs.
A seeded, outcome-independent permutation breaks score ties across patients
sorted by identifier. For the study's ranking bootstrap streams use
`--cohort-index 0` for INSPIRE and `--cohort-index 1` for MOVER.

### Output

The command writes the exact risk cutoff, two tables of aggregate patient counts
and performance, and a table of paired sensitivity differences in percentage
points with percentile 95% confidence intervals. By default 1,999 patient-level
bootstrap resamples are used. In the fixed-rule comparison the risk cutoff remains
fixed. In the matched comparisons the ranking and tie order are held fixed and
selection is repeated within each resample. The output records the number of
valid resamples per comparison; intervals require at least 95% valid resamples.
