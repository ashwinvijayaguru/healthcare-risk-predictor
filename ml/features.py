"""Feature construction shared by training and serving.

Both the trainer and the API call ``build_feature_frame``. That is the whole
defence against training/serving skew: there is exactly one implementation, and
it is deterministic and row-independent (no fitted state, no aggregates over the
batch), so a single-row request produces the identical vector it would have
produced inside the training set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import FEATURE_BY_NAME, FEATURE_NAMES, FEATURE_PROFILES

SDOH_RISK_FLAGS = (
    "housing_instability",
    "food_insecurity",
    "transportation_barrier",
    "social_isolation",
    "financial_strain",
    "uninsured_or_medicaid",
    "limited_health_literacy",
)

HIGH_ACUITY_CONDITIONS = (
    "heart_failure",
    "copd",
    "diabetes_complicated",
    "ckd_stage4_plus",
    "cirrhosis",
    "cancer_active",
)

BEHAVIORAL_CONDITIONS = ("serious_mental_illness", "substance_use_disorder")

DERIVED_NAMES: tuple[str, ...] = (
    "acute_utilization_index",
    "recent_discharge_30d",
    "recent_discharge_90d",
    "sdoh_burden_count",
    "sdoh_burden_severe",
    "adherence_gap",
    "medication_complexity",
    "unmanaged_condition_burden",
    "high_acuity_condition_count",
    "behavioral_health_burden",
    "care_continuity_score",
    "ed_to_outpatient_ratio",
    "frail_elderly",
)

MODEL_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES + DERIVED_NAMES


# A derived feature is only built when every input it needs is in the profile.
# This is what stops a model trained without social data from acquiring a
# social-burden feature at inference time.
DERIVED_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "acute_utilization_index": ("ed_visits_12mo", "inpatient_admits_12mo"),
    "recent_discharge_30d": ("days_since_last_discharge",),
    "recent_discharge_90d": ("days_since_last_discharge",),
    "sdoh_burden_count": SDOH_RISK_FLAGS + ("caregiver_support",),
    "sdoh_burden_severe": SDOH_RISK_FLAGS + ("caregiver_support",),
    "adherence_gap": ("medication_adherence_pdc",),
    "medication_complexity": ("medication_count", "high_risk_med_count",
                              "medication_adherence_pdc"),
    "unmanaged_condition_burden": ("chronic_condition_count", "has_primary_care"),
    # Satisfied by either the full contract's severity-specific conditions or
    # the public profile's severity-agnostic equivalents.
    "high_acuity_condition_count": ("heart_failure", "copd", "diabetes_complicated",
                                    "cancer_active"),
    "behavioral_health_burden": BEHAVIORAL_CONDITIONS + ("opioid_therapy",),
    "care_continuity_score": ("has_primary_care", "outpatient_visits_12mo",
                              "missed_appointments_12mo"),
    "ed_to_outpatient_ratio": ("ed_visits_12mo", "outpatient_visits_12mo"),
    "frail_elderly": ("age", "mobility_impairment", "cognitive_impairment", "falls_12mo"),
}


def profile_features(profile: str = "full") -> tuple[str, ...]:
    """Contract features available in a profile."""
    if profile not in FEATURE_PROFILES:
        raise ValueError(f"unknown feature profile {profile!r}")
    return FEATURE_PROFILES[profile]


def derived_for_profile(profile: str = "full") -> tuple[str, ...]:
    available = set(profile_features(profile))
    return tuple(name for name in DERIVED_NAMES
                 if set(DERIVED_REQUIREMENTS[name]).issubset(available))


def model_features(profile: str = "full") -> tuple[str, ...]:
    return profile_features(profile) + derived_for_profile(profile)


def coerce_contract(records: pd.DataFrame | dict | list[dict],
                    profile: str = "full") -> pd.DataFrame:
    """Validate/clip incoming rows against the feature contract in ml.config."""
    if isinstance(records, dict):
        frame = pd.DataFrame([records])
    elif isinstance(records, list):
        frame = pd.DataFrame(records)
    else:
        frame = records.copy()

    wanted = profile_features(profile)
    missing = [name for name in wanted if name not in frame.columns]
    if missing:
        raise ValueError(f"missing required features: {missing}")

    out = pd.DataFrame(index=frame.index)
    for name in wanted:
        spec = FEATURE_BY_NAME[name]
        series = pd.to_numeric(frame[name], errors="coerce")
        if spec.kind == "binary":
            series = series.fillna(0).clip(0, 1).round()
        else:
            lo = spec.minimum if spec.minimum is not None else -np.inf
            hi = spec.maximum if spec.maximum is not None else np.inf
            # Median imputation is deliberately avoided: a missing utilization
            # count is materially different from an average one, and the
            # boundary value keeps the behaviour reproducible at serving time.
            series = series.fillna(lo if spec.higher_is_protective is False else hi).clip(lo, hi)
        out[name] = series.astype(float)
    return out


def build_feature_frame(records: pd.DataFrame | dict | list[dict],
                        profile: str = "full") -> pd.DataFrame:
    """Return the model matrix (contract features + derived) for one profile."""
    df = coerce_contract(records, profile)
    available = set(df.columns)

    def can(name: str) -> bool:
        return set(DERIVED_REQUIREMENTS[name]).issubset(available)

    if can("acute_utilization_index"):
        df["acute_utilization_index"] = df["ed_visits_12mo"] + 2.0 * df["inpatient_admits_12mo"]
    if can("recent_discharge_30d"):
        df["recent_discharge_30d"] = (df["days_since_last_discharge"] <= 30).astype(float)
        df["recent_discharge_90d"] = (df["days_since_last_discharge"] <= 90).astype(float)

    if can("sdoh_burden_count"):
        sdoh = df[list(SDOH_RISK_FLAGS)].sum(axis=1) + (1.0 - df["caregiver_support"])
        df["sdoh_burden_count"] = sdoh
        df["sdoh_burden_severe"] = (sdoh >= 3).astype(float)

    if can("adherence_gap"):
        df["adherence_gap"] = 1.0 - df["medication_adherence_pdc"]
    if can("medication_complexity"):
        df["medication_complexity"] = (
            df["medication_count"] * df["adherence_gap"] + df["high_risk_med_count"])
    if can("unmanaged_condition_burden"):
        df["unmanaged_condition_burden"] = (
            df["chronic_condition_count"] * (1.0 - df["has_primary_care"]))
    if can("high_acuity_condition_count"):
        present = [c for c in (HIGH_ACUITY_CONDITIONS + ("ckd_any", "chronic_liver_disease"))
                   if c in available]
        df["high_acuity_condition_count"] = df[present].sum(axis=1)
    if can("behavioral_health_burden"):
        df["behavioral_health_burden"] = (
            df[list(BEHAVIORAL_CONDITIONS)].sum(axis=1) + df["opioid_therapy"])

    if can("care_continuity_score"):
        df["care_continuity_score"] = (
            df["has_primary_care"] * 2.0
            + np.log1p(df["outpatient_visits_12mo"])
            - np.log1p(df["missed_appointments_12mo"])
        )
    if can("ed_to_outpatient_ratio"):
        df["ed_to_outpatient_ratio"] = df["ed_visits_12mo"] / (df["outpatient_visits_12mo"] + 1.0)
    if can("frail_elderly"):
        df["frail_elderly"] = (
            (df["age"] >= 75)
            & ((df["mobility_impairment"] > 0) | (df["cognitive_impairment"] > 0)
               | (df["falls_12mo"] > 0))
        ).astype(float)

    return df[list(model_features(profile))]
