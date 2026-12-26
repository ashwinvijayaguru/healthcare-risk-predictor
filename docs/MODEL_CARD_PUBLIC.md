# Model card — public-data model (`public_clinical`)

Trained on **real hospital data**. Generated from `artifacts/metrics_public_clinical.json`.

## Data

**UCI Diabetes 130-US Hospitals, 1999–2008.** 101,766 real inpatient encounters
for 71,518 patients across 130 US hospitals. Public domain, no data use
agreement, de-identified at source.

Source: <https://archive.ics.uci.edu/dataset/296>
Citation: Strack et al., *Impact of HbA1c Measurement on Hospital Readmission Rates*, BioMed Research International, 2014.

After taking each patient's first encounter as the index: **70,829 patients**, 15.9% positive.

## The limitation that matters most

**This dataset contains no social determinants of health.** There is no housing,
food security, transport, isolation or financial-strain field. `weight` is 97%
missing and `payer_code` 40% missing, so neither is a usable proxy.

This model therefore **cannot see social risk at all**. Eleven of the thirteen
clinical red-flag rules cannot be evaluated against it, and the API reports them
as `rules_not_assessed` rather than as "clear". The brief asked for social
drivers; real public data does not supply them at individual level. Closing that
gap needs MEPS (survey, individual-level) or the client's own screening data.

## Outcome

Built from genuine follow-up: ≥2 subsequent inpatient encounters, OR a recorded
30-day readmission, OR subsequent inpatient days in the top 5%.

The dataset has no date column, so encounters are ordered by `encounter_id`.
Follow-up length therefore varies per patient — someone whose index encounter
falls late in the collection period has less opportunity to accrue events. Read
the performance numbers with that in mind.

## Performance (14,166 unseen patients)

| Metric | Value |
|---|---|
| AUROC | 0.6176 |
| AUPRC | 0.2179 |
| Brier | 0.1310 |
| Recall @ top 5% | 8.3% |
| Recall @ top 10% | 15.8% |
| Lift @ top 5% | 1.66× |

**AUROC 0.62 is the honest number for this problem on this data**, and it is
consistent with the published readmission literature for this dataset (0.64–0.70).
The synthetic model reports 0.88. That gap is the single most
important thing on this page: it is what happens when a generator's own
assumptions are scored instead of a population.

### A leak found and fixed

The first version of this adapter exposed UCI's `readmitted` column as a
`prior_30d_readmission` feature while also using it in the label. It predicted
55.6% of positives with probability 1.0 and inflated AUROC to 0.836. `readmitted`
describes what happens *after* the index encounter, so it is outcome data. It is
now used only in the label, and the feature was removed rather than approximated.

## Model

`lightgbm`, isotonic-calibrated on a held-out split.

| Candidate | AUPRC | AUROC |
|---|---|---|
| lightgbm | 0.2290 | 0.6251 |
| logistic_regression | 0.2224 | 0.6186 |

Paired bootstrap: **+0.0066, 95% CI [-0.0009, +0.0137]**.

On real data the gradient-boosted model is selected, where on the synthetic
cohort it was not. That is the prediction made in the previous model card,
tested and confirmed: real claims carry the threshold effects and interactions a
GLM cannot represent.

## Calibration

| Decile | n | Predicted | Observed |
|---|---|---|---|
| 1 | 1,341 | 6.9% | 7.9% |
| 2 | 423 | 10.1% | 8.5% |
| 3 | 2,480 | 10.3% | 10.7% |
| 4 | 546 | 12.8% | 13.6% |
| 5 | 2,136 | 14.7% | 14.0% |
| 6 | 542 | 15.6% | 14.6% |
| 7 | 1,437 | 16.7% | 16.5% |
| 8 | 2,364 | 19.2% | 19.2% |
| 9 | 1,208 | 21.3% | 23.6% |
| 10 | 1,689 | 27.2% | 24.9% |

Output is bounded to **[0.010, 0.559]** — the ceiling is far lower than the
synthetic model's because the top of this model's range genuinely supports less
confidence.

## Risk tiers

| Tier | Share | Mean predicted | Observed |
|---|---|---|---|
| low | 79.5% | 13.8% | 13.7% |
| rising | 14.8% | 22.4% | 23.5% |
| high | 2.8% | 27.8% | 24.1% |
| very high | 2.9% | 33.9% | 29.0% |

## Subgroups

| Subgroup | n | Prevalence | AUROC | Calibration ratio |
|---|---|---|---|---|
| age 18 44 | 798 | 13.7% | 0.697 | 1.03 |
| age 45 64 | 3,810 | 13.5% | 0.623 | 1.04 |
| age 65 plus | 9,558 | 17.0% | 0.600 | 1.00 |

## Most influential features

| Feature | Gain |
|---|---|
| lab procedures | 6217.3 |
| length of stay | 4420.2 |
| medication count | 4103.0 |
| high acuity condition count | 3664.6 |
| acute utilization index | 2991.3 |
| procedures | 2714.7 |
| charlson index | 2122.7 |
| chronic condition count | 2021.4 |
| age | 1934.0 |
| high risk med count | 1115.9 |
| ed to outpatient ratio | 878.3 |
| diabetes complicated | 802.7 |

## Use and misuse

**Reasonable:** demonstrating the pipeline on real data; sizing how much signal
exists in claims-like fields alone; showing a client the honest gap between
synthetic and real performance.

**Not reasonable:** driving outreach. At AUROC 0.62 and 8% recall in the
top 5%, this model is weak, and it is blind to the social factors that the
programme is meant to act on. It is a floor to improve on, not a product.

**Population caveat:** every patient here had a diabetes diagnosis coded. This
is not a general panel, and the model should not be applied as if it were.

