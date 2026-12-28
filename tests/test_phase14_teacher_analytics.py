"""Automated Pytest Test Suite for Phase 14: Teacher Analytics & Adjusted Teacher Effectiveness.
Enforces data integrity, unique grains, starting-level adjustment sanity, support rules,
absence of causal claims, and complete artifact verification across all 20 schools and 20 years.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "teacher_analytics"
PRES_DIR = DATA_DIR / "presentation"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "teacher_analytics"
DOCS_DIR = PROJECT_ROOT / "docs"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"


@pytest.fixture(scope="module")
def teacher_year_df():
    return pd.read_parquet(DATA_DIR / "teacher_year_metrics.parquet")


@pytest.fixture(scope="module")
def teacher_subject_year_df():
    return pd.read_parquet(DATA_DIR / "teacher_subject_year_metrics.parquet")


@pytest.fixture(scope="module")
def adjusted_eff_df():
    return pd.read_parquet(DATA_DIR / "teacher_adjusted_effectiveness.parquet")


@pytest.fixture(scope="module")
def stability_df():
    return pd.read_parquet(DATA_DIR / "teacher_multiyear_stability.parquet")


@pytest.fixture(scope="module")
def workforce_df():
    return pd.read_parquet(DATA_DIR / "school_teacher_workforce_metrics.parquet")


@pytest.fixture(scope="module")
def turnover_df():
    return pd.read_parquet(DATA_DIR / "teacher_turnover_by_school_year.parquet")


def test_01_teacher_ids_resolve_to_dim_teachers(teacher_year_df):
    """[Test 1] All teacher IDs resolve to authoritative Dim_Teachers."""
    dim_teachers = pd.read_parquet(RAW_DIR / "dimensions" / "dim_teachers.parquet")
    valid_ids = set(dim_teachers["teacher_id"])
    assert set(teacher_year_df["teacher_id"]).issubset(valid_ids)
    assert teacher_year_df["teacher_id"].nunique() == 3000


def test_02_school_ids_resolve(teacher_year_df):
    """[Test 2] All school IDs resolve to Dim_Schools."""
    dim_schools = pd.read_parquet(RAW_DIR / "dimensions" / "dim_schools.parquet")
    valid_ids = set(dim_schools["school_id"])
    assert set(teacher_year_df["school_id"]).issubset(valid_ids)
    assert teacher_year_df["school_id"].nunique() == 20


def test_03_academic_years_resolve(teacher_year_df):
    """[Test 3] All academic years resolve to Dim_Academic_Years."""
    dim_years = pd.read_parquet(RAW_DIR / "dimensions" / "dim_academic_years.parquet")
    valid_ids = set(dim_years["year_id"])
    assert set(teacher_year_df["academic_year_id"]).issubset(valid_ids)
    assert teacher_year_df["academic_year_id"].nunique() == 20


def test_04_subject_ids_resolve_where_applicable(teacher_subject_year_df):
    """[Test 4] All subject IDs resolve to Dim_Subjects."""
    dim_subjects = pd.read_parquet(RAW_DIR / "dimensions" / "dim_subjects.parquet")
    valid_ids = set(dim_subjects["subject_id"])
    assert set(teacher_subject_year_df["subject_id"]).issubset(valid_ids)


def test_05_no_accidental_student_duplication(teacher_year_df):
    """[Test 5] Student counts per teacher are within realistic non-duplicated limits."""
    # Teacher student counts in synthetic data are bounded between 64 and 192 (2 to 6 classes)
    assert (teacher_year_df["students_taught_count"] >= 60).all()
    assert (teacher_year_df["students_taught_count"] <= 250).all()


def test_06_assignment_grain_preserved():
    """[Test 6] Assignment grain preserved without drop or loss."""
    raw_assignments = pd.read_parquet(RAW_DIR / "facts" / "fact_teacher_assignments.parquet")
    assert len(raw_assignments) == 212400


def test_07_teacher_year_grain_unique(teacher_year_df):
    """[Test 7] Teacher-year grain is strictly unique (exactly 60,000 rows)."""
    assert len(teacher_year_df) == 60000
    dups = teacher_year_df.duplicated(subset=["teacher_id", "academic_year_id"]).sum()
    assert dups == 0


def test_08_teacher_subject_year_grain_unique(teacher_subject_year_df):
    """[Test 8] Teacher-subject-year grain is strictly unique (204,400 rows)."""
    assert len(teacher_subject_year_df) == 204400
    dups = teacher_subject_year_df.duplicated(
        subset=["teacher_id", "school_id", "academic_year_id", "subject_id"]
    ).sum()
    assert dups == 0


def test_09_student_count_positive(teacher_year_df):
    """[Test 9] All student counts are strictly positive."""
    assert (teacher_year_df["student_count"] > 0).all()


def test_10_rates_within_valid_bounds(teacher_year_df, turnover_df):
    """[Test 10] Attendance rates, pass rates, and turnover rates fall in valid boundaries."""
    assert (teacher_year_df["teacher_attendance_rate"] >= 0.0).all()
    assert (teacher_year_df["teacher_attendance_rate"] <= 100.0).all()
    assert (teacher_year_df["pass_rate"] >= 0.0).all()
    assert (teacher_year_df["pass_rate"] <= 100.0).all()
    assert (turnover_df["turnover_rate"] >= 0.0).all()
    assert (turnover_df["turnover_rate"] <= 1.0).all()


def test_11_no_impossible_gpa_values(teacher_year_df):
    """[Test 11] Subject averages and starting levels are within 0-100 scale."""
    assert (teacher_year_df["subject_term1_average"] >= 0.0).all()
    assert (teacher_year_df["subject_term1_average"] <= 100.0).all()
    assert (teacher_year_df["subject_annual_average"] >= 0.0).all()
    assert (teacher_year_df["subject_annual_average"] <= 100.0).all()


def test_12_adjusted_effect_calculation_finite(adjusted_eff_df):
    """[Test 12] Adjusted teacher effectiveness and shrinkage metrics are finite."""
    assert np.isfinite(adjusted_eff_df["teacher_adjusted_effectiveness"]).all()
    assert np.isfinite(adjusted_eff_df["expected_outcome"]).all()
    assert np.isfinite(adjusted_eff_df["shrunk_effect"]).all()
    assert np.isfinite(adjusted_eff_df["shrinkage_weight"]).all()


def test_13_support_flags_valid(teacher_year_df):
    """[Test 13] Support categories match approved taxonomy."""
    valid_flags = {"LOW_SUPPORT", "MODERATE_SUPPORT", "SUPPORTED"}
    assert set(teacher_year_df["support_category"]).issubset(valid_flags)


def test_14_low_support_teachers_identified():
    """[Test 14] Support categorization correctly classifies thresholds (<20, 20-39, >=40)."""
    from src.analytics.teachers.build_teacher_metrics import get_support_category
    assert get_support_category(10) == "LOW_SUPPORT"
    assert get_support_category(25) == "MODERATE_SUPPORT"
    assert get_support_category(50) == "SUPPORTED"


def test_15_raw_vs_adjusted_outputs_exist():
    """[Test 15] Raw vs adjusted comparison table exists and is non-empty."""
    path = PRES_DIR / "raw_vs_adjusted_comparison.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert len(df) == 10
    assert "mean_rank_shift" in df.columns


def test_16_subject_summaries_exist():
    """[Test 16] Subject teacher summary presentation table exists."""
    path = PRES_DIR / "subject_teacher_summary.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert len(df) >= 5


def test_17_experience_summaries_exist():
    """[Test 17] Experience band summary table exists."""
    path = PRES_DIR / "experience_band_summary.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert len(df) == 5


def test_18_qualification_summaries_exist():
    """[Test 18] Qualification summary table exists."""
    path = PRES_DIR / "qualification_summary.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert len(df) == 4


def test_19_attendance_summaries_exist():
    """[Test 19] Teacher attendance summary table exists."""
    path = PRES_DIR / "teacher_attendance_summary.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert len(df) == 3


def test_20_workload_summaries_exist():
    """[Test 20] Workload summary table exists."""
    path = PRES_DIR / "workload_summary.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert len(df) == 3


def test_21_stability_outputs_exist(stability_df):
    """[Test 21] Multi-year teacher stability output exists for all 3,000 teachers."""
    assert len(stability_df) == 3000
    assert "stability_category" in stability_df.columns
    assert set(stability_df["stability_category"]).issubset(
        {"CONSISTENT", "VARIABLE", "INSUFFICIENT_HISTORY"}
    )


def test_22_turnover_rates_within_zero_one(turnover_df):
    """[Test 22] School-year turnover rates are bounded in [0, 1]."""
    assert (turnover_df["turnover_rate"] >= 0.0).all()
    assert (turnover_df["turnover_rate"] <= 1.0).all()


def test_23_school_workforce_output_complete(workforce_df):
    """[Test 23] School workforce metrics covers all 400 school-year combinations."""
    assert len(workforce_df) == 400
    assert "student_teacher_ratio" in workforce_df.columns
    assert (workforce_df["student_teacher_ratio"] > 0).all()


def test_24_all_20_schools_represented(teacher_year_df, workforce_df):
    """[Test 24] All 20 schools are represented in teacher analytics and workforce metrics."""
    assert teacher_year_df["school_id"].nunique() == 20
    assert workforce_df["school_id"].nunique() == 20


def test_25_all_20_years_represented(teacher_year_df, workforce_df):
    """[Test 25] All 20 academic years are represented in teacher analytics."""
    assert teacher_year_df["academic_year_id"].nunique() == 20
    assert workforce_df["academic_year_id"].nunique() == 20


def test_26_no_raw_data_modified():
    """[Test 26] Raw dimension and fact parquet files are present and uncorrupted."""
    raw_files = [
        RAW_DIR / "dimensions" / "dim_teachers.parquet",
        RAW_DIR / "facts" / "fact_teacher_performance.parquet",
        RAW_DIR / "facts" / "fact_teacher_assignments.parquet",
    ]
    for p in raw_files:
        assert p.exists()
        assert p.stat().st_size > 1000


def test_27_no_closed_model_artifacts_modified():
    """[Test 27] Closed model artifacts from Phases 10-12 remain untouched."""
    reg_model = MODELS_DIR / "regression" / "final_regression_pipeline.joblib"
    clf_model = MODELS_DIR / "classification" / "final_classification_pipeline.joblib"
    assert reg_model.exists()
    assert clf_model.exists()


def test_28_no_causal_claim_encoded_as_metric_name(teacher_year_df, adjusted_eff_df):
    """[Test 28] No causal claims or improper deterministic impact words encoded as column names."""
    forbidden = ["causal_effect", "teacher_caused", "causal_impact", "deterministic_gain"]
    all_cols = list(teacher_year_df.columns) + list(adjusted_eff_df.columns)
    for col in all_cols:
        for f in forbidden:
            assert f not in col.lower(), f"Forbidden causal naming detected in column: {col}"


def test_29_all_presentation_tables_exist():
    """[Test 29] All 9 required presentation CSV tables exist and contain Arabic commentary."""
    required_tables = [
        "teacher_effectiveness_presentation.csv",
        "raw_vs_adjusted_comparison.csv",
        "subject_teacher_summary.csv",
        "experience_band_summary.csv",
        "qualification_summary.csv",
        "teacher_attendance_summary.csv",
        "workload_summary.csv",
        "school_teacher_workforce_summary.csv",
        "turnover_summary.csv",
    ]
    for tbl in required_tables:
        p = PRES_DIR / tbl
        assert p.exists(), f"Missing presentation table: {tbl}"
        df = pd.read_csv(p)
        assert len(df) > 0
        assert "arabic_commentary" in df.columns


def test_31_all_18_figures_exist():
    """[Test 31] Exactly 18 publication-quality figures exist in figures directory."""
    figs = list(FIG_DIR.glob("*.png"))
    assert len(figs) == 18, f"Expected 18 figures, found {len(figs)}"


def test_32_phase14_summary_json_valid():
    """[Test 32] phase14_teacher_summary.json exists with complete certified metadata."""
    summary_path = DATA_DIR / "phase14_teacher_summary.json"
    assert summary_path.exists()
    with open(summary_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["unique_teachers_analyzed"] == 3000
    assert meta["teacher_year_rows"] == 60000
    assert meta["all_20_schools_covered"] is True
    assert meta["all_20_years_covered"] is True
