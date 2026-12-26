# Datasets

## Position on PHI

Nothing in this repository is protected health information. The demo cohort is
**generated**, not sampled from any patient record, and every real dataset named
below is a public-use file with no data use agreement and no identifiers.

The reported metrics describe the
generator, not a population, and must not be presented as validated clinical
performance. See "How to read the numbers" below.

## What actually trained the shipped models

Two cohorts, two models. The **default is the real one.**

### 1. UCI Diabetes 130-US Hospitals, 1999–2008 — REAL, and now in use

101,766 inpatient encounters, 71,518 patients, 130 US hospitals. Public domain,
no DUA, de-identified at source. Fetched by `python -m ml.ingest.uci_diabetes`.

Source: <https://archive.ics.uci.edu/dataset/296>
Citation: Strack et al., BioMed Research International, 2014.

After taking each patient's first encounter as the index: 70,829 patients, 15.9%
positive. Trained model: **AUROC 0.618**, AUPRC 0.218.

**It carries no social determinants.** None. `weight` is 97% missing,
`payer_code` 40% missing, and there is no housing, food, transport, isolation or
financial field at any completeness. The `public_clinical` profile therefore has
28 features and no social drivers, and eleven of the thirteen red-flag rules
cannot be evaluated against it. The API reports those as `rules_not_assessed`.

Three things this dataset taught us that a synthetic cohort could not:

* **ICD-9 codes arrive truncated.** Only 6.9% carry a decimal, and in practice
  only the 250.x diabetes family is sub-classified. "585" has no CKD stage;
  "571" has no liver sub-type. Severity-specific features cannot be derived
  honestly, so the adapter emits `ckd_any` and `chronic_liver_disease` instead of
  `ckd_stage4_plus` and `cirrhosis`. Mapping bare 585 onto "stage 4+ or dialysis"
  would have inflated apparent severity across 3,938 encounters.
* **`readmitted` is outcome data, not history.** Exposing it as a feature while
  also using it in the label made it predict 55.6% of positives at probability
  1.0 and lifted AUROC from 0.618 to 0.836. It is now label-only.
* **Follow-up length varies.** There is no date column, so encounters are ordered
  by `encounter_id` and a patient indexed late in the collection period has less
  opportunity to accrue events. This depresses measured performance and cannot be
  corrected from the file alone.

### 2. Synthetic cohort — still shipped, clearly labelled

`ml/generate_cohort.py` — 60,000 synthetic adults with a 6–12 month outcome
window. It exists because it is the only cohort here that carries social
drivers, which the brief requires and no public individual-level file supplies
for free.

The generator is not arbitrary. It samples two correlated latent variables
(clinical burden, social adversity), generates observed features conditioned on
them, then generates future utilisation from those features **plus a fresh shock
term**. The shock is what produces regression to the mean and keeps achievable
AUROC in the 0.80–0.88 band reported in the super-utilizer literature rather than
an unrealistic 0.99.

Marginal distributions and effect sizes are calibrated to published population
statistics, and `tests/test_system.py::test_cohort_matches_published_benchmarks`
fails the build if the generator drifts away from them:

| Quantity | Generated | Published benchmark | Source |
|---|---|---|---|
| Top 5% share of total spend | 52.9% | ~50% | MEPS spending concentration |
| Adults with ≥1 ED visit/year | 20.2% | ~20% | NHIS / CDC |
| Adults with ≥4 ED visits/year | 1.05% | 1–2% | HCUP NEDS |
| Polypharmacy (≥10 medications) | 10.5% | ~10% overall | CDC NHANES |
| Multimorbidity (≥2 chronic) | 42.2% | 27–42% | CDC / RAND |
| Food insecurity | 17.1% | 13.5% households | USDA ERS |
| Mean age | 54.1 | skews above the 48-year adult mean | care-management panel |
| Super-utilizer prevalence | 6.3% | 5–10% of a programme panel | CMMI / Camden |

Two of these deserve a caveat rather than a tick. Food insecurity at 17% runs
above the USDA household rate; it is defensible for a Medicaid-weighted panel but
it is a choice, not a match. Mean age is deliberately older than the general
adult population because a care-management panel is.

## Other public datasets the adapters target

**Status: written, syntax-checked, never run against a real download.** Only
`uci_diabetes.py` has actually been executed. Budget a day to validate each of
these against a real file before promising a client a retrain on them — the UCI
adapter needed three substantive corrections on first contact with real data.

`ml/ingest/` contains loaders that map each source onto the same feature
contract. Once an adapter returns `FEATURE_NAMES + is_super_utilizer`,
`python -m ml.train --data <file>` needs no other change.

### CMS DE-SynPUF — `ml/ingest/cms_desynpuf.py`
Synthetic 5% sample of Medicare beneficiaries, 2008–2010, released by CMS with
no use agreement. The best public substitute for real claims.
<https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files>

- **Gives you:** real claims structure, chronic condition flags, inpatient and
  outpatient utilisation, payment amounts, a natural observation/outcome split
  (2008 features → 2009–2010 outcome).
- **Does not give you:** any social determinant at all, medication adherence,
  missed appointments, or an ED flag (outpatient ED revenue-centre claims are the
  standard proxy and the adapter uses it).
- **Gotcha:** condition flags are coded `1 = has`, `2 = does not`. Treating them
  as 0/1 inverts every condition in your model and is a genuinely easy mistake.

### MEPS Household Component — `ml/ingest/meps.py`
The only major public US dataset carrying individual-level utilisation, spending
**and** social circumstance on the same person. This is the right source for the
SDOH half of the model.
<https://meps.ahrq.gov/mepsweb/data_stats/download_data_files.jsp>

- **Gives you:** ED and inpatient counts, total expenditure, prescription counts,
  poverty category, insurance, usual source of care, K6 distress, food security,
  cost-related delayed care, household size.
- **Panel structure gives the split for free:** each panel follows a household for
  two calendar years — year 1 features, year 2 outcome. Use the longitudinal file.
- **Gotcha:** column names carry a two-digit year suffix (`ERTOT21`, `TOTEXP22`)
  that changes every release. The adapter builds names from a `year` argument;
  check the codebook for your download before trusting a run.

### AHRQ SDOH Database — `ml/ingest/sdoh_ahrq.py`
County and census-tract social measures, free and unrestricted.
<https://www.ahrq.gov/sdoh/data-analytics/sdoh-data.html>

Used to attach social context to claims files that carry none.

**State this caveat to the client directly:** these are *area* rates. Assigning a
county's food-insecurity rate to a person is ecological inference. It is a
reasonable prior when nothing better exists; it is not the same as asking the
patient. This is exactly why the web form asks the patient directly, and why
individual answers should always override the area join.

### Others worth knowing
- **MIMIC-IV** (PhysioNet) — real ICU/ED data, de-identified, but requires
  credentialing and a DUA. Better for acute physiology than for a 6–12 month
  social-driver model.
- **HCUP NRD / NEDS** (AHRQ) — the gold standard for readmission and ED
  denominators. Purchase required; excellent for validating your base rates.
- **CDC BRFSS** — large annual survey with an SDOH module. Self-reported and
  cross-sectional, so useful for calibrating prevalence, not for training.
- **Neighborhood Atlas ADI** (Wisconsin) — the canonical Area Deprivation Index,
  free with registration. Drop-in replacement for the synthetic `area_deprivation_index`.

## Suggested path to a better model

0. **Start from where we are.** The UCI model is real and weak (AUROC 0.618). The
   gap to close is social data, which that file does not have.
1. Train on **MEPS** next. It is the only public source with individual social
   data, so the SDOH coefficients mean something. Expect AUROC ~0.75–0.80 — lower
   than the synthetic figure, and the honest number.
2. Validate the utilisation half on **DE-SynPUF**, which has real claims structure.
3. Replace the synthetic ADI with **Neighborhood Atlas** values joined on ZIP.
4. Refit on the client's own claims once a BAA exists. At that point re-run the
   candidate selection: the boosted model very likely wins on real data (see below).

## How to read the numbers

### Real data (`public_clinical`, the default)

| Metric | Value |
|---|---|
| AUROC | 0.618 |
| AUPRC | 0.218 (prevalence 15.9%) |
| Recall @ top 5% | 8.3% (1.7× lift) |

Consistent with published readmission work on this dataset (0.64–0.70). **This is
the number to quote.**

### Synthetic cohort (`full`)

Holdout performance on 12,000 unseen synthetic members:

| Metric | Value |
|---|---|
| AUROC | 0.883 |
| AUPRC | 0.512 (prevalence 6.3%) |
| Brier | 0.041 |
| Recall @ top 5% of panel | 46.7% (9.3× lift) |
| Top tier | 2.3% of panel, 78% observed event rate |

**These describe the generator, not a population** — and now we can prove it. The
same pipeline on real hospital data scores 0.618. A 0.265 AUROC gap between a
calibrated generator and reality is the single most transferable lesson in this
project, and it is worth showing a client directly.

The earlier prediction also held. On the synthetic cohort, LightGBM did not beat
regularised logistic regression (paired bootstrap −0.0038, CI [−0.0124, +0.0048]),
and the model card predicted the booster would win on real claims because of
threshold effects and interactions a GLM cannot represent. On the UCI data the
harness selects **LightGBM**, with no code change.
