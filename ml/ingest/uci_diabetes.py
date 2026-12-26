"""UCI "Diabetes 130-US Hospitals, 1999-2008" adapter — REAL public data.

101,766 inpatient encounters for 71,518 patients across 130 US hospitals.
Public domain, no data use agreement, fully de-identified at source.

Canonical home: https://archive.ics.uci.edu/dataset/296
Citation: Strack et al., "Impact of HbA1c Measurement on Hospital Readmission
Rates", BioMed Research International, 2014.

What this dataset does and does not give you
--------------------------------------------
Gives you, genuinely measured:
  * prior-year utilisation counts (number_emergency / number_inpatient /
    number_outpatient) — the strongest predictors in the whole model
  * medication counts across 23 named drugs, plus regimen change flags
  * ICD-9 diagnosis codes (3 per encounter) for real comorbidity derivation
  * length of stay, lab and procedure counts, A1c and glucose testing
  * repeat encounters per patient, which gives a real follow-up outcome

Does NOT give you:
  * any social determinant of health. There is no housing, food security,
    transport, isolation or financial-strain field. `weight` is 97% missing and
    `payer_code` 40% missing, so neither is a usable proxy.

That absence is the single most important fact about this adapter. The product's
social-driver features cannot be learned from this file, which is why training
on it produces the `public_clinical` profile rather than the full one. Do not
silently backfill SDOH with synthetic values to keep the feature count up — that
manufactures the appearance of evidence where there is none.

Outcome construction
--------------------
The dataset has no date column, so encounters are ordered by `encounter_id`,
which is assigned chronologically. For each patient the FIRST encounter supplies
the features and every LATER encounter supplies the outcome, mirroring the
project's super-utilizer definition on real follow-up:

    >= 2 subsequent inpatient encounters, OR
    a 30-day readmission recorded for the index encounter, OR
    total subsequent inpatient days in the top 5% of the cohort.

All three are strictly forward-looking. In particular `readmitted` is an outcome
field, never a feature — see the leakage note in the body.

The follow-up window is not fixed per patient, which is a real limitation: a
patient whose index encounter falls late in the collection period has less
opportunity to accrue events. Reported performance should be read with that in
mind.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import LABEL_ADMISSIONS

log = logging.getLogger(__name__)

SOURCE_URL = (
    "https://raw.githubusercontent.com/Sangha05/Diabetes_Readmission/master/diabetic_data.csv"
)
CANONICAL_URL = "https://archive.ics.uci.edu/dataset/296"

# ICD-9 ranges. Codes arrive as strings and include V/E prefixes and decimals.
# NOTE ON CODE TRUNCATION. Only 6.9% of diagnosis codes in this file carry a
# decimal, and in practice only the 250.x diabetes family is sub-classified.
# Everything else is truncated to three digits: "585" with no stage, "571" with
# no sub-type. That makes severity-specific features impossible to derive
# honestly, so this adapter emits `ckd_any` rather than the contract's
# `ckd_stage4_plus`, and `chronic_liver_disease` rather than `cirrhosis`.
# Mapping a bare 585 onto "stage 4+ or dialysis" would inflate apparent severity
# across 3,938 encounters and quietly corrupt every downstream risk estimate.
ICD9_RULES: dict[str, tuple[tuple[float, float], ...]] = {
    "heart_failure": ((428.0, 428.99),),
    "copd": ((490.0, 496.99),),
    "ckd_any": ((585.0, 585.99),),                  # stage unknown - see note above
    "chronic_liver_disease": ((571.0, 571.99),),    # sub-type unknown
    "cancer_active": ((140.0, 208.99), (230.0, 234.99),),
    "serious_mental_illness": ((295.0, 296.99), (297.0, 298.99),),
    "substance_use_disorder": ((291.0, 292.99), (303.0, 305.99),),
    "cognitive_impairment": ((290.0, 290.99), (331.0, 331.29),),
    "mobility_impairment": ((715.0, 716.99), (781.2, 781.3), (820.0, 821.99),),
}

# Diabetes with complications is 250.4-250.9; 250.0-250.3 is uncomplicated.
DIABETES_COMPLICATED = (250.4, 250.99)

MEDICATION_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

# Insulin and sulfonylureas carry real hypoglycaemia risk and are the
# "high-risk medication" set this dataset can actually support.
HIGH_RISK_MEDICATIONS = [
    "insulin", "glyburide", "glipizide", "glimepiride", "chlorpropamide",
    "tolbutamide", "tolazamide", "repaglinide", "nateglinide",
]

AGE_MIDPOINTS = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45,
    "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 90,
}


def download(dest: str | Path) -> Path:
    """Fetch the CSV. Kept explicit so a run never silently uses a stale copy."""
    import urllib.request

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        log.info("using cached %s", dest)
        return dest
    log.info("downloading UCI diabetes dataset from %s", SOURCE_URL)
    urllib.request.urlretrieve(SOURCE_URL, dest)  # noqa: S310
    return dest


def _icd9_to_float(series: pd.Series) -> pd.Series:
    """V and E codes are not in any numeric range we test, so they become NaN."""
    return pd.to_numeric(series.astype(str).str.strip(), errors="coerce")


def _matches(codes: pd.DataFrame, ranges: tuple[tuple[float, float], ...]) -> pd.Series:
    hit = pd.Series(False, index=codes.index)
    for column in codes.columns:
        values = codes[column]
        for low, high in ranges:
            hit |= values.between(low, high)
    return hit.astype(int)


def load(path: str | Path, min_age: int = 18) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    raw = raw.replace("?", np.nan)
    raw = raw.sort_values("encounter_id")

    # --------------------------------------------------- index vs follow-up
    index_rows = raw.drop_duplicates(subset="patient_nbr", keep="first").copy()
    later = raw[~raw.index.isin(index_rows.index)]

    subsequent_admits = later.groupby("patient_nbr").size()
    subsequent_days = later.groupby("patient_nbr")["time_in_hospital"].sum()

    df = pd.DataFrame(index=index_rows.index)
    src = index_rows

    # ------------------------------------------------------- demographics
    df["age"] = src["age"].map(AGE_MIDPOINTS).astype(float)

    # ------------------------------------------------------- utilisation
    # These three count the 12 months PRECEDING the index encounter, which is
    # exactly the look-back the feature contract specifies.
    df["ed_visits_12mo"] = src["number_emergency"].fillna(0).clip(0, 60)
    df["inpatient_admits_12mo"] = src["number_inpatient"].fillna(0).clip(0, 30)
    df["outpatient_visits_12mo"] = src["number_outpatient"].fillna(0).clip(0, 100)
    # The dataset records length of stay for this encounter only, so prior-year
    # inpatient days are approximated from the prior admission count at the
    # cohort's mean length of stay. Flagged here because it is an estimate.
    df["inpatient_days_12mo"] = (
        df["inpatient_admits_12mo"] * src["time_in_hospital"].mean()).round().clip(0, 200)
    # LEAKAGE WARNING. UCI's `readmitted` column records what happened AFTER
    # this encounter, so it is outcome data, not patient history. An earlier
    # version of this adapter exposed it as a `prior_30d_readmission` feature
    # while also using it in the label; it then predicted 55.6% of positives
    # with probability 1.0 and inflated holdout AUROC by roughly 9 points.
    # It is used ONLY in the outcome below. The dataset has no way to express a
    # genuine prior 30-day readmission, so that feature is simply absent from
    # the public_clinical profile rather than approximated.
    readmitted_within_30d = (src["readmitted"] == "<30").astype(int)

    # ------------------------------------------------------------ clinical
    codes = pd.DataFrame({
        c: _icd9_to_float(src[c]) for c in ("diag_1", "diag_2", "diag_3")
    }, index=src.index)

    for condition, ranges in ICD9_RULES.items():
        df[condition] = _matches(codes, ranges)
    if not df["ckd_any"].any():
        log.warning("no CKD codes matched - check the diagnosis column format")
    df["diabetes_complicated"] = _matches(codes, (DIABETES_COMPLICATED,))

    df["chronic_condition_count"] = src["number_diagnoses"].fillna(1).clip(0, 20)
    df["charlson_index"] = (
        df["heart_failure"] + df["copd"] + 2 * df["diabetes_complicated"]
        + 2 * df["ckd_any"] + 3 * df["chronic_liver_disease"] + 2 * df["cancer_active"]
        + 2 * df["cognitive_impairment"]
        + ((df["age"] - 40) // 10).clip(0, 4)).clip(0, 20)

    # --------------------------------------------------------- medications
    df["medication_count"] = src["num_medications"].fillna(0).clip(0, 40)
    active = pd.DataFrame(
        {m: src[m].isin(["Up", "Down", "Steady"]).astype(int) for m in MEDICATION_COLUMNS},
        index=src.index)
    df["high_risk_med_count"] = active[
        [m for m in HIGH_RISK_MEDICATIONS if m in active.columns]].sum(axis=1).clip(0, 15)
    # No pharmacy fill data, so adherence cannot be measured. A regimen change
    # during the stay is the closest available signal of unstable control.
    df["medication_changed"] = (src["change"] == "Ch").astype(int)
    df["on_diabetes_medication"] = (src["diabetesMed"] == "Yes").astype(int)

    # ------------------------------------------------- encounter intensity
    df["lab_procedures"] = src["num_lab_procedures"].fillna(0).clip(0, 150)
    df["procedures"] = src["num_procedures"].fillna(0).clip(0, 10)
    df["length_of_stay"] = src["time_in_hospital"].fillna(1).clip(1, 14)
    df["a1c_tested"] = src["A1Cresult"].notna().astype(int)
    df["a1c_high"] = src["A1Cresult"].isin([">7", ">8"]).astype(int)

    # ------------------------------------------------------------- outcome
    patient = src["patient_nbr"]
    future_admits = patient.map(subsequent_admits).fillna(0).to_numpy()
    future_days = patient.map(subsequent_days).fillna(0).to_numpy()
    day_threshold = np.percentile(future_days, 95)

    df["is_super_utilizer"] = (
        (future_admits >= LABEL_ADMISSIONS)
        | (readmitted_within_30d.to_numpy() == 1)
        | (future_days >= day_threshold)
    ).astype(int)

    df = df[df["age"] >= min_age].reset_index(drop=True)

    log.info("UCI diabetes: %d index patients, %.2f%% positive",
             len(df), 100 * df["is_super_utilizer"].mean())
    return df


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Build the real public-data cohort.")
    parser.add_argument("--raw", default="data/raw/diabetic_data.csv")
    parser.add_argument("--out", default="data/cohort_public.parquet")
    args = parser.parse_args()

    source = download(args.raw)
    cohort = load(source)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(args.out, index=False)
    log.info("wrote %s rows to %s", len(cohort), args.out)
