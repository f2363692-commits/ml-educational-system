"""Teacher profile, workload, and performance metrics builder.
Processes raw dimensions and facts into certified teacher-year and teacher-subject-year datasets.
"""

import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "teacher_analytics"


def get_experience_band(exp: float) -> str:
    """Classify years of experience into analytical bands."""
    if exp <= 2:
        return "0–2 years (Novice)"
    elif exp <= 5:
        return "3–5 years (Early Career)"
    elif exp <= 10:
        return "6–10 years (Mid Career)"
    elif exp <= 15:
        return "11–15 years (Experienced)"
    else:
        return "16+ years (Senior Veteran)"


def get_attendance_band(rate: float) -> str:
    """Classify teacher attendance into performance bands."""
    if rate < 90.0:
        return "<90% (Low Attendance)"
    elif rate < 95.0:
        return "90–94.9% (Standard Attendance)"
    else:
        return ">=95% (High Attendance)"


def get_training_band(hours: float) -> str:
    """Classify annual professional development training hours."""
    if pd.isna(hours) or hours <= 8.0:
        return "0–8 hrs (Minimal PD)"
    elif hours <= 20.0:
        return "9–20 hrs (Moderate PD)"
    else:
        return ">20 hrs (Extensive PD)"


def get_workload_band(periods: float) -> str:
    """Classify weekly teaching periods workload."""
    if periods < 12:
        return "Light (<12 periods)"
    elif periods <= 18:
        return "Standard (12–18 periods)"
    else:
        return "Heavy (>18 periods)"


def get_support_category(student_count: int) -> str:
    """Classify student support category according to Section 8 criteria."""
    if student_count < 20:
        return "LOW_SUPPORT"
    elif student_count < 40:
        return "MODERATE_SUPPORT"
    else:
        return "SUPPORTED"


def load_raw_teacher_sources() -> Dict[str, pd.DataFrame]:
    """Load authoritative teacher-related dimension and fact tables once."""
    logger.info("Loading raw teacher dimensions and facts...")
    tables = {
        "teachers": pd.read_parquet(RAW_DIR / "dimensions" / "dim_teachers.parquet"),
        "schools": pd.read_parquet(RAW_DIR / "dimensions" / "dim_schools.parquet"),
        "governorates": pd.read_parquet(RAW_DIR / "dimensions" / "dim_governorates.parquet"),
        "years": pd.read_parquet(RAW_DIR / "dimensions" / "dim_academic_years.parquet"),
        "subjects": pd.read_parquet(RAW_DIR / "dimensions" / "dim_subjects.parquet"),
        "assignments": pd.read_parquet(RAW_DIR / "facts" / "fact_teacher_assignments.parquet"),
        "performance": pd.read_parquet(RAW_DIR / "facts" / "fact_teacher_performance.parquet"),
    }
    logger.info(
        f"Loaded: teachers={len(tables['teachers']):,}, "
        f"performance={len(tables['performance']):,}, "
        f"assignments={len(tables['assignments']):,}"
    )
    return tables


def build_teacher_year_metrics(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build standardized teacher-year analytical dataset (60,000 rows)."""
    logger.info("Assembling teacher-year metrics...")
    df_perf = tables["performance"].copy()
    df_tch = tables["teachers"].copy()
    df_sch = tables["schools"].copy()
    df_gov = tables["governorates"].copy()
    df_yr = tables["years"].copy()
    df_asg = tables["assignments"].copy()

    # Workload aggregation from assignments
    workload = (
        df_asg.groupby(["teacher_id", "academic_year_id"])
        .agg(
            weekly_periods_sum=("weekly_periods", "sum"),
            subjects_taught_count=("subject_id", "nunique"),
            classes_assigned_count=("class_id", "nunique"),
        )
        .reset_index()
    )

    # Merge teacher profile
    merged = df_perf.merge(
        df_tch[
            [
                "teacher_id",
                "teacher_code",
                "gender",
                "qualification_level",
                "specialization",
                "years_experience",
                "hire_year",
                "employment_status",
            ]
        ],
        on="teacher_id",
        how="left",
    )

    # Merge school context and governorate name
    df_sch = df_sch.merge(
        df_gov[["governorate_id", "governorate_name_en"]].rename(
            columns={"governorate_name_en": "governorate"}
        ),
        on="governorate_id",
        how="left",
    )
    merged = merged.merge(
        df_sch[["school_id", "school_code", "school_name_en", "governorate", "school_type"]],
        on="school_id",
        how="left",
    )

    # Merge academic year
    merged = merged.merge(
        df_yr[["year_id", "academic_year_code"]].rename(columns={"year_id": "academic_year_id"}),
        on="academic_year_id",
        how="left",
    )

    # Merge workload
    merged = merged.merge(workload, on=["teacher_id", "academic_year_id"], how="left")

    # Fill any null training hours with 0.0
    merged["training_hours_completed"] = merged["training_hours_completed"].fillna(0.0)

    # Derive analytical bands
    merged["experience_band"] = merged["years_experience"].apply(get_experience_band)
    merged["teacher_absence_rate"] = 100.0 - merged["teacher_attendance_rate"]
    merged["attendance_band"] = merged["teacher_attendance_rate"].apply(get_attendance_band)
    merged["training_band"] = merged["training_hours_completed"].apply(get_training_band)
    merged["workload_band"] = merged["weekly_periods_sum"].apply(get_workload_band)

    # Support category based on student count
    merged["student_count"] = merged["students_taught_count"]
    merged["support_category"] = merged["student_count"].apply(get_support_category)

    # Clean ordering
    cols_order = [
        "teacher_perf_id",
        "teacher_id",
        "teacher_code",
        "school_id",
        "school_code",
        "school_name_en",
        "governorate",
        "school_type",
        "academic_year_id",
        "academic_year_code",
        "gender",
        "qualification_level",
        "specialization",
        "years_experience",
        "hire_year",
        "employment_status",
        "experience_band",
        "classes_taught_count",
        "students_taught_count",
        "student_count",
        "weekly_periods_sum",
        "subjects_taught_count",
        "workload_band",
        "teacher_attendance_rate",
        "teacher_absence_rate",
        "attendance_band",
        "training_hours_completed",
        "training_band",
        "subject_term1_average",
        "subject_annual_average",
        "pass_rate",
        "student_growth_mean",
        "teacher_effectiveness_score",
        "teacher_turnover_indicator",
        "support_category",
    ]
    result = merged[cols_order].copy()
    logger.info(f"Built teacher_year_metrics with {len(result):,} rows, {len(cols_order)} columns.")
    return result


def build_teacher_subject_year_metrics(
    tables: Dict[str, pd.DataFrame], teacher_year: pd.DataFrame
) -> pd.DataFrame:
    """Build standardized teacher-subject-year dataset (204,400 rows)."""
    logger.info("Assembling teacher-subject-year metrics...")
    df_asg = tables["assignments"].copy()
    df_sub = tables["subjects"].copy()

    # Aggregate assignments to teacher-subject-year
    tsy = (
        df_asg.groupby(["teacher_id", "school_id", "academic_year_id", "subject_id"])
        .agg(
            assigned_classes_count=("class_id", "nunique"),
            total_weekly_periods=("weekly_periods", "sum"),
        )
        .reset_index()
    )

    # Merge subject metadata
    tsy = tsy.merge(
        df_sub[["subject_id", "subject_code", "subject_name_en", "subject_name_ar", "subject_category"]],
        on="subject_id",
        how="left",
    )

    # Merge teacher profile and performance from teacher_year
    perf_slice = teacher_year[
        [
            "teacher_id",
            "academic_year_id",
            "teacher_code",
            "school_code",
            "school_name_en",
            "governorate",
            "school_type",
            "academic_year_code",
            "gender",
            "qualification_level",
            "specialization",
            "years_experience",
            "experience_band",
            "subject_term1_average",
            "subject_annual_average",
            "pass_rate",
            "student_growth_mean",
            "teacher_attendance_rate",
            "training_hours_completed",
            "students_taught_count",
            "classes_taught_count",
            "support_category",
        ]
    ]

    tsy = tsy.merge(perf_slice, on=["teacher_id", "academic_year_id"], how="left")

    # Proportional estimate of students per subject
    tsy["estimated_students_count"] = (
        (tsy["assigned_classes_count"] / tsy["classes_taught_count"].clip(lower=1))
        * tsy["students_taught_count"]
    ).round().astype(int)

    tsy["subject_support_status"] = tsy["estimated_students_count"].apply(get_support_category)

    logger.info(f"Built teacher_subject_year_metrics with {len(tsy):,} rows.")
    return tsy


def run_teacher_metrics_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute full metrics extraction and persist Parquet artifacts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = load_raw_teacher_sources()

    df_ty = build_teacher_year_metrics(tables)
    df_tsy = build_teacher_subject_year_metrics(tables, df_ty)

    ty_path = OUTPUT_DIR / "teacher_year_metrics.parquet"
    tsy_path = OUTPUT_DIR / "teacher_subject_year_metrics.parquet"

    df_ty.to_parquet(ty_path, index=False)
    df_tsy.to_parquet(tsy_path, index=False)
    logger.info(f"Saved: {ty_path} ({ty_path.stat().st_size / 1e6:.2f} MB)")
    logger.info(f"Saved: {tsy_path} ({tsy_path.stat().st_size / 1e6:.2f} MB)")

    return df_ty, df_tsy


if __name__ == "__main__":
    run_teacher_metrics_pipeline()
