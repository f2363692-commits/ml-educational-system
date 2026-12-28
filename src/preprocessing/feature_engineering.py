"""Phase 9 Feature Engineering Module.

Implements four scientifically-defensible feature engineering techniques:
  A. Domain-derived interaction indices (academic_engagement_index, etc.)
  B. Historical change/delta features (gpa_delta, attendance_delta, etc.)
  C. Categorical encoding (via sklearn pipeline, fitted on Train only)
  D. Scaling (StandardScaler / RobustScaler, fitted on Train only)

All engineered features use strictly Phase 7-approved inputs known
at End-of-Term-1 cutoff. No target is used. No Test statistics are used.
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PREPROC_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessing"
PREPROC_DIR.mkdir(parents=True, exist_ok=True)

# ================================================================
# CONSTANTS: Zero-variance constants excluded from model predictors
# ================================================================
ZERO_VARIANCE_FEATURES = [
    "term1_school_days_count",
    "term1_meetings_scheduled_count",
    "class_teacher_count",
    "class_weekly_periods_sum",
]

# Metadata / ID keys that must never enter predictor matrix
METADATA_KEYS = ["enrollment_id", "student_id", "academic_year_id", "school_id"]

# Nominal categoricals requiring OneHotEncoding
NOMINAL_CATEGORICAL_FEATURES = [
    "gender",
    "school_type",
    "gender_category",
    "urban_rural",
    "term1_payment_status",
]

# Structural missing indicators for historical lag features
STRUCTURAL_MISSING_FEATURES = [
    "prior_year_final_gpa",
    "prior_year_term1_gpa",
    "prior_year_at_risk",
    "prior_year_failed_subjects",
    "prior_year_repeated",
    "prior_year_attendance_rate",
    "prior_year_behavior_score",
    "prior_year_homework_score",
    "previous_observed_final_gpa",
    "years_since_previous_observation",
    "historical_gpa_trend",
    "cumulative_historical_gpa_mean",
]


class PhaseNineFeatEng(BaseEstimator, TransformerMixin):
    """Deterministic, cutoff-safe feature engineering transformer.

    Implements:
      TECHNIQUE A: Domain-derived interaction indices
      TECHNIQUE B: Historical delta features

    Fits nothing from data (all formulas are deterministic).
    Safe to apply identically to Train, Validation, and Test.
    """

    def fit(self, X, y=None):
        return self  # Stateless; no fitting required

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # ============================================================
        # TECHNIQUE A — Domain-Derived Interaction Indices
        # ============================================================

        # A1. Academic Engagement Index
        # Combines attendance + homework + behavior into a composite index.
        # All three inputs are Term 1 cutoff-safe.
        if all(c in df.columns for c in ["term1_attendance_rate", "term1_homework_completion_rate", "term1_behavior_score"]):
            df["academic_engagement_index"] = (
                0.4 * (df["term1_attendance_rate"] / 100.0)
                + 0.3 * (df["term1_homework_completion_rate"] / 100.0)
                + 0.3 * (df["term1_behavior_score"] / 100.0)
            )

        # A2. Attendance x Homework Interaction
        # Multiplicative synergy: students high in both show stronger outcomes.
        if all(c in df.columns for c in ["term1_attendance_rate", "term1_homework_completion_rate"]):
            df["attendance_homework_interaction"] = (
                (df["term1_attendance_rate"] / 100.0)
                * (df["term1_homework_completion_rate"] / 100.0)
            )

        # A3. Attendance x Behavior Interaction
        if all(c in df.columns for c in ["term1_attendance_rate", "term1_behavior_score"]):
            df["attendance_behavior_interaction"] = (
                (df["term1_attendance_rate"] / 100.0)
                * (df["term1_behavior_score"] / 100.0)
            )

        # A4. GPA x Attendance Interaction
        # Captures joint academic performance and engagement.
        if all(c in df.columns for c in ["term1_gpa", "term1_attendance_rate"]):
            df["gpa_attendance_interaction"] = (
                (df["term1_gpa"] / 100.0)
                * (df["term1_attendance_rate"] / 100.0)
            )

        # ============================================================
        # TECHNIQUE B — Historical / Change (Delta) Features
        # ============================================================

        # B1. Term 1 vs Prior Year GPA Delta
        # Captures academic trajectory from prior year to current Term 1.
        # Remains NaN if prior_year_final_gpa is structurally missing (new student).
        if all(c in df.columns for c in ["term1_gpa", "prior_year_final_gpa"]):
            df["term1_vs_prior_gpa_delta"] = df["term1_gpa"] - df["prior_year_final_gpa"]

        # B2. Term 1 Attendance vs Prior Year Attendance Delta
        # Captures behavioral drift in attendance from t-1 to current term.
        if all(c in df.columns for c in ["term1_attendance_rate", "prior_year_attendance_rate"]):
            df["attendance_vs_prior_year_delta"] = (
                df["term1_attendance_rate"] - df["prior_year_attendance_rate"]
            )

        # B3. Term 1 Behavior vs Prior Year Behavior Delta
        if all(c in df.columns for c in ["term1_behavior_score", "prior_year_behavior_score"]):
            df["behavior_vs_prior_year_delta"] = (
                df["term1_behavior_score"] - df["prior_year_behavior_score"]
            )

        # B4. Term 1 Homework vs Prior Year Homework Delta
        if all(c in df.columns for c in ["term1_homework_score_mean", "prior_year_homework_score"]):
            df["homework_vs_prior_year_delta"] = (
                df["term1_homework_score_mean"] - df["prior_year_homework_score"]
            )

        return df


def get_engineered_feature_names() -> list:
    """Return deterministic list of all Phase 9 engineered feature names."""
    return [
        "academic_engagement_index",
        "attendance_homework_interaction",
        "attendance_behavior_interaction",
        "gpa_attendance_interaction",
        "term1_vs_prior_gpa_delta",
        "attendance_vs_prior_year_delta",
        "behavior_vs_prior_year_delta",
        "homework_vs_prior_year_delta",
    ]


def build_phase9_engineered_feature_registry() -> pd.DataFrame:
    """Serialize the Phase 9 engineered feature registry for audit trail."""
    records = [
        {
            "feature_name": "academic_engagement_index",
            "formula": "0.4*(term1_attendance_rate/100) + 0.3*(term1_homework_completion_rate/100) + 0.3*(term1_behavior_score/100)",
            "input_features": "term1_attendance_rate, term1_homework_completion_rate, term1_behavior_score",
            "regression_allowed": True,
            "classification_allowed": True,
            "cutoff_safe": True,
            "fit_required": False,
            "notes": "Weighted composite of attendance, homework, behavior; all Term 1 observable before final outcome",
        },
        {
            "feature_name": "attendance_homework_interaction",
            "formula": "(term1_attendance_rate/100) * (term1_homework_completion_rate/100)",
            "input_features": "term1_attendance_rate, term1_homework_completion_rate",
            "regression_allowed": True,
            "classification_allowed": True,
            "cutoff_safe": True,
            "fit_required": False,
            "notes": "Captures multiplicative synergy between physical presence and academic submission behavior",
        },
        {
            "feature_name": "attendance_behavior_interaction",
            "formula": "(term1_attendance_rate/100) * (term1_behavior_score/100)",
            "input_features": "term1_attendance_rate, term1_behavior_score",
            "regression_allowed": True,
            "classification_allowed": True,
            "cutoff_safe": True,
            "fit_required": False,
            "notes": "Captures joint attendance and behavioral compliance",
        },
        {
            "feature_name": "gpa_attendance_interaction",
            "formula": "(term1_gpa/100) * (term1_attendance_rate/100)",
            "input_features": "term1_gpa, term1_attendance_rate",
            "regression_allowed": True,
            "classification_allowed": True,
            "cutoff_safe": True,
            "fit_required": False,
            "notes": "Term 1 academic performance and attendance synergy; particularly useful for linear models",
        },
        {
            "feature_name": "term1_vs_prior_gpa_delta",
            "formula": "term1_gpa - prior_year_final_gpa",
            "input_features": "term1_gpa, prior_year_final_gpa",
            "regression_allowed": True,
            "classification_allowed": True,
            "cutoff_safe": True,
            "fit_required": False,
            "notes": "Academic trajectory indicator; NaN for first-year students (structurally missing prior record)",
        },
        {
            "feature_name": "attendance_vs_prior_year_delta",
            "formula": "term1_attendance_rate - prior_year_attendance_rate",
            "input_features": "term1_attendance_rate, prior_year_attendance_rate",
            "regression_allowed": True,
            "classification_allowed": True,
            "cutoff_safe": True,
            "fit_required": False,
            "notes": "Attendance behavioral drift from prior year; NaN for first-year students",
        },
        {
            "feature_name": "behavior_vs_prior_year_delta",
            "formula": "term1_behavior_score - prior_year_behavior_score",
            "input_features": "term1_behavior_score, prior_year_behavior_score",
            "regression_allowed": True,
            "classification_allowed": True,
            "cutoff_safe": True,
            "fit_required": False,
            "notes": "Behavioral change trajectory from prior year; NaN for first-year students",
        },
        {
            "feature_name": "homework_vs_prior_year_delta",
            "formula": "term1_homework_score_mean - prior_year_homework_score",
            "input_features": "term1_homework_score_mean, prior_year_homework_score",
            "regression_allowed": True,
            "classification_allowed": True,
            "cutoff_safe": True,
            "fit_required": False,
            "notes": "Homework effort drift from prior year; NaN for first-year students",
        },
    ]

    df = pd.DataFrame(records)
    out_path = PREPROC_DIR / "phase9_engineered_feature_registry.csv"
    df.to_csv(out_path, index=False)
    print(f"Phase 9 engineered feature registry saved: {out_path} ({len(df)} features)")
    return df


if __name__ == "__main__":
    # Verify FE transformer compiles and applies on a small sample
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "splits" / "regression" / "train.parquet")
    with open(PROJECT_ROOT / "data" / "processed" / "leakage_audit" / "regression_approved_features.txt") as f:
        approved = [line.strip() for line in f if line.strip()]

    sample = df[approved].head(1000).copy()
    transformer = PhaseNineFeatEng()
    result = transformer.fit_transform(sample)

    eng_feats = get_engineered_feature_names()
    for feat in eng_feats:
        if feat in result.columns:
            null_pct = result[feat].isna().mean() * 100
            print(f"  {feat}: {null_pct:.1f}% missing in sample")
        else:
            print(f"  WARNING: {feat} not created (input columns may be missing)")

    build_phase9_engineered_feature_registry()
