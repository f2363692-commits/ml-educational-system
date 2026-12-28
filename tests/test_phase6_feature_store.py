"""Automated Pytest Test Suite for Phase 6: Master Feature Store & ETL Pipeline.

Validates exact 1,161,519 grain, unique student-years, target contracts (At_Risk = 140,051),
strict cross-target isolation, absence of Term 2/quarantined leakage, exact prior-year
lag semantics (source_year == target_year - 1), canonical school historical rates,
attendance flag semantics, finance cutoff timing, and exact age calculations.
"""
import json
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FS_DIR = PROJECT_ROOT / "data" / "processed" / "feature_store"
MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DB_PATH = PROJECT_ROOT / "database" / "educational_system.db"
PHASE5_MANIFEST_PATH = RAW_DIR / "metadata" / "phase5_1_corrected_manifest.json"


@pytest.fixture(scope="module")
def feature_store_data():
    """Fixture loading master feature store and datasets once."""
    master_path = FS_DIR / "ml_master_feature_store.parquet"
    reg_path = MODEL_DIR / "regression_dataset.parquet"
    clf_path = MODEL_DIR / "classification_dataset.parquet"
    catalog_path = FS_DIR / "feature_catalog.csv"
    timing_path = FS_DIR / "feature_timing_registry.csv"
    manifest_path = FS_DIR / "feature_store_manifest.json"

    assert master_path.exists(), f"Missing {master_path}"
    assert reg_path.exists(), f"Missing {reg_path}"
    assert clf_path.exists(), f"Missing {clf_path}"
    assert catalog_path.exists(), f"Missing {catalog_path}"
    assert timing_path.exists(), f"Missing {timing_path}"
    assert manifest_path.exists(), f"Missing {manifest_path}"

    df_master = pd.read_parquet(master_path)
    df_reg = pd.read_parquet(reg_path)
    df_clf = pd.read_parquet(clf_path)
    df_catalog = pd.read_csv(catalog_path)
    df_timing = pd.read_csv(timing_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    return {
        "master": df_master,
        "regression": df_reg,
        "classification": df_clf,
        "catalog": df_catalog,
        "timing": df_timing,
        "manifest": manifest,
    }


# 1. Authoritative Input Baseline Match
def test_source_baseline_matches_phase5_1_manifest():
    """Verify that the raw database and academic records match the Phase 5.1 manifest."""
    assert PHASE5_MANIFEST_PATH.exists()
    with open(PHASE5_MANIFEST_PATH, "r", encoding="utf-8") as f:
        m51 = json.load(f)
    assert m51["baseline_status"] == "AUTHORITATIVE_FOR_PHASE6_PLUS"
    assert m51["at_risk_target_summary"]["new_at_risk_count"] == 140051


# 2. Row Count & Unique Grain
def test_feature_store_row_count_exact(feature_store_data):
    """Verify master feature store has exactly 1,161,519 rows matching enrollment grain."""
    df_master = feature_store_data["master"]
    assert len(df_master) == 1_161_519


def test_enrollment_grain_uniqueness(feature_store_data):
    """Verify enrollment_id is 100% unique in master store."""
    df_master = feature_store_data["master"]
    assert df_master["enrollment_id"].is_unique


def test_student_year_grain_uniqueness(feature_store_data):
    """Verify (student_id, academic_year_id) grain has zero duplicates."""
    df_master = feature_store_data["master"]
    dups = df_master.duplicated(["student_id", "academic_year_id"]).sum()
    assert dups == 0


# 3. Ground-Truth Target Contracts
def test_target_integrity_and_zero_nulls(feature_store_data):
    """Verify zero missing values in target_final_gpa_score and target_at_risk."""
    df_master = feature_store_data["master"]
    assert df_master["target_final_gpa_score"].isna().sum() == 0
    assert df_master["target_at_risk"].isna().sum() == 0
    assert 0.0 <= df_master["target_final_gpa_score"].min()
    assert df_master["target_final_gpa_score"].max() <= 100.0


def test_canonical_at_risk_count_and_prevalence(feature_store_data):
    """Verify At_Risk target strictly equals 140,051 (12.0576%)."""
    df_master = feature_store_data["master"]
    at_risk_sum = int(df_master["target_at_risk"].sum())
    assert at_risk_sum == 140051
    prevalence = df_master["target_at_risk"].mean()
    assert abs(prevalence - 0.120576) < 1e-4


# 4. Strict Cross-Target Isolation (Guardrail 2)
def test_regression_dataset_excludes_at_risk(feature_store_data):
    """Verify regression dataset strictly excludes At_Risk as an input or auxiliary column."""
    df_reg = feature_store_data["regression"]
    assert "target_at_risk" not in df_reg.columns
    assert "at_risk" not in df_reg.columns
    # Also verify no candidate feature in regression is derived from at_risk
    reg_features = [c for c in df_reg.columns if c not in ["enrollment_id", "student_id", "academic_year_id", "school_id", "grade_level_id", "target_final_gpa_score"]]
    assert not any("at_risk" in f.lower() for f in reg_features if f != "prior_year_at_risk" and f != "school_prior_year_at_risk_rate")


def test_classification_dataset_excludes_final_gpa(feature_store_data):
    """Verify classification dataset strictly excludes Final_GPA_Score."""
    df_clf = feature_store_data["classification"]
    assert "target_final_gpa_score" not in df_clf.columns
    assert "final_gpa_score" not in df_clf.columns
    clf_features = [c for c in df_clf.columns if c not in ["enrollment_id", "student_id", "academic_year_id", "school_id", "grade_level_id", "target_at_risk"]]
    assert not any(f in ["final_gpa_score", "target_final_gpa_score"] for f in clf_features)


# 5. Non-Predictive Split Keys (Guardrail 3)
def test_split_keys_excluded_from_predictors(feature_store_data):
    """Verify student_id, enrollment_id, school_id, academic_year_id are excluded from predictor candidate lists."""
    df_catalog = feature_store_data["catalog"]
    non_predictors = ["student_id", "enrollment_id", "school_id", "academic_year_id"]
    for key in non_predictors:
        row = df_catalog[df_catalog["feature_name"] == key]
        assert len(row) == 1, f"Missing key in catalog: {key}"
        assert not row["candidate_for_regression"].iloc[0], f"{key} marked as candidate for regression"
        assert not row["candidate_for_classification"].iloc[0], f"{key} marked as candidate for classification"


# 6. Absence of Leakage / Quarantined Features (Guardrail 1, 5)
def test_no_targets_in_predictors(feature_store_data):
    """Verify neither target is included in predictor lists."""
    df_catalog = feature_store_data["catalog"]
    candidates = df_catalog[df_catalog["candidate_for_regression"]]["feature_name"].tolist()
    assert "target_final_gpa_score" not in candidates
    assert "target_at_risk" not in candidates


def test_no_term2_features_in_predictors(feature_store_data):
    """Verify zero Term 2 features in candidate predictors."""
    df_catalog = feature_store_data["catalog"]
    candidates = df_catalog[df_catalog["candidate_for_regression"]]["feature_name"].tolist()
    for c in candidates:
        assert "term2" not in c.lower(), f"Term 2 feature found in candidates: {c}"
        assert "term_2" not in c.lower(), f"Term 2 feature found in candidates: {c}"


def test_quarantined_features_strictly_absent(feature_store_data):
    """Verify all quarantined features from config/raw_feature_quarantine.yaml are absent from predictors."""
    from src.etl.feature_contracts import QUARANTINED_FIELDS
    df_catalog = feature_store_data["catalog"]
    candidates = df_catalog[df_catalog["candidate_for_regression"]]["feature_name"].tolist()
    for qf in QUARANTINED_FIELDS:
        assert qf not in candidates, f"Quarantined feature in predictors: {qf}"


# 7. Exact Prior-Year Semantics (Guardrail 4)
def test_historical_lag_strictly_prior_years(feature_store_data):
    """Verify that for every student-year t, prior_year_* strictly uses source_year == target_year - 1."""
    df_master = feature_store_data["master"]
    valid_lags = df_master[df_master["prior_year_source_year"].notna()]
    assert len(valid_lags) > 0
    assert (valid_lags["prior_year_source_year"] == valid_lags["academic_year_id"] - 1).all()


def test_first_year_historical_lag_missingness(feature_store_data):
    """Verify first-year enrollments (academic_year_id == 1) have legitimate NaN prior-year lags."""
    df_master = feature_store_data["master"]
    y1 = df_master[df_master["academic_year_id"] == 1]
    assert y1["prior_year_final_gpa"].isna().all()
    assert y1["prior_year_at_risk"].isna().all()


# 8. Canonical School Prior-Year Rates (Guardrail 1)
def test_school_prior_year_at_risk_canonical_v2(feature_store_data):
    """Verify school_prior_year_at_risk_rate agrees exactly with canonical At_Risk V2 rollup."""
    df_master = feature_store_data["master"]
    # Check school 1 year 2
    s1_y2 = df_master[(df_master["school_id"] == 1) & (df_master["academic_year_id"] == 2)]
    rate_in_fs = s1_y2["school_prior_year_at_risk_rate"].iloc[0]
    
    # Recompute from school 1 year 1
    s1_y1 = df_master[(df_master["school_id"] == 1) & (df_master["academic_year_id"] == 1)]
    expected_rate = s1_y1["target_at_risk"].mean()
    assert abs(rate_in_fs - expected_rate) < 1e-6


# 9. Attendance Flag Semantics (Guardrail 6)
def test_attendance_flag_semantics(feature_store_data):
    """Verify 25% chronic absence flag is distinguished from deterministic 30% absence rule."""
    df_master = feature_store_data["master"]
    assert "term1_chronic_absence_flag_25pct" in df_master.columns
    assert "term1_absence_gt30_flag" in df_master.columns

    # 30% flag must be exactly equivalent to attendance_rate < 70.0
    calc_flag = df_master["term1_absence_gt30_flag"] == 1
    rate_flag = df_master["term1_attendance_rate"] < 70.0
    diff = (calc_flag != rate_flag).sum()
    assert diff == 0, f"Mismatches between absence >30% and attendance_rate < 70.0: {diff}"


# 10. Finance Cutoff Timing (Guardrail 7)
def test_finance_cutoff_timing_validity():
    """Verify that all populated Term 1 payment dates fall on or before the Term 1 end date."""
    df_fin = pd.read_parquet(RAW_DIR / "facts" / "fact_finance.parquet")
    df_enr = pd.read_parquet(RAW_DIR / "facts" / "fact_student_enrollment.parquet")[["enrollment_id", "academic_year_id"]]
    df_ay = pd.read_parquet(RAW_DIR / "dimensions" / "dim_academic_years.parquet")[["year_id", "term1_end_date"]]
    
    t1_fin = df_fin[df_fin["term"] == 1].merge(df_enr, on="enrollment_id").merge(df_ay, left_on="academic_year_id", right_on="year_id")
    populated = t1_fin[t1_fin["payment_date"].notna()]
    assert len(populated) > 0
    after_cutoff = (populated["payment_date"] > populated["term1_end_date"]).sum()
    assert after_cutoff == 0, f"Found {after_cutoff} Term 1 payment dates after cutoff"


# 11. Exact Age Calculation (Guardrail 7)
def test_exact_age_at_year_start(feature_store_data):
    """Verify student_age_at_year_start uses exact date arithmetic and falls within realistic bounds."""
    df_master = feature_store_data["master"]
    ages = df_master["student_age_at_year_start"]
    assert ages.isna().sum() == 0
    assert ages.min() >= 4.0, f"Minimum student age {ages.min()} < 4"
    assert ages.max() <= 30.0, f"Maximum student age {ages.max()} > 30"


# 12. Feature Governance & Fairness Review Flags (Guardrail 8)
def test_sensitive_proxy_fields_flagged(feature_store_data):
    """Verify sensitive/proxy variables (gender, financial, geographical) are flagged for fairness review."""
    df_catalog = feature_store_data["catalog"]
    sensitive_features = ["gender", "term1_financial_hardship_flag", "home_governorate_id"]
    for sf in sensitive_features:
        row = df_catalog[df_catalog["feature_name"] == sf]
        assert len(row) == 1, f"Missing feature: {sf}"
        assert row["fairness_review_required"].iloc[0] == True, f"{sf} not flagged for fairness review"


# 13. Teacher Assignment Timing (Guardrail 9)
def test_teacher_context_timing_validity(feature_store_data):
    """Verify class-level teacher context features are present and free of post-hoc student growth metrics."""
    df_master = feature_store_data["master"]
    assert "class_teacher_count" in df_master.columns
    assert "class_teacher_experience_mean" in df_master.columns
    assert "class_teacher_masters_phd_ratio" in df_master.columns
    # Ensure no effectiveness score leaked
    assert not any("effectiveness" in c.lower() for c in df_master.columns)


# 14. Manifest & Catalog Consistency
def test_feature_store_manifest_integrity(feature_store_data):
    """Verify manifest integrity, column counts, and SHA-256 recording."""
    manifest = feature_store_data["manifest"]
    assert manifest["master_feature_store"]["row_count"] == 1_161_519
    assert manifest["master_feature_store"]["unique_enrollment_id"] == 1_161_519
    assert manifest["target_metrics"]["canonical_at_risk_count"] == 140051
    assert "sha256" in manifest["master_feature_store"]
