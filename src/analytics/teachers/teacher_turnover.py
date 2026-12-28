"""Teacher Turnover and School Workforce Analytics Module.
Calculates school-year continuity, turnover rates, and teacher workforce aggregates.
"""

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "teacher_analytics"


def compute_turnover_and_workforce(
    df_eff: pd.DataFrame, df_enr: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate school-year turnover metrics and comprehensive workforce aggregates."""
    logger.info("Computing teacher turnover and school workforce metrics...")

    # 1. School enrollment per year
    sch_enr = (
        df_enr.groupby(["school_id", "academic_year_id"])["student_id"]
        .nunique()
        .reset_index()
        .rename(columns={"student_id": "student_enrollment_count"})
    )

    # 2. Build Turnover by school-year
    turnover_records = []
    # Set of (teacher_id, school_id) by year
    teachers_by_sch_yr = (
        df_eff.groupby(["school_id", "academic_year_id"])["teacher_id"]
        .apply(set)
        .to_dict()
    )

    all_schools = sorted(df_eff["school_id"].unique())
    all_years = sorted(df_eff["academic_year_id"].unique())

    for school_id in all_schools:
        for yr in all_years:
            current_teachers = teachers_by_sch_yr.get((school_id, yr), set())
            total_teachers = len(current_teachers)
            if total_teachers == 0:
                continue

            sub = df_eff[(df_eff["school_id"] == school_id) & (df_eff["academic_year_id"] == yr)]
            departed_teachers = int(sub["teacher_turnover_indicator"].sum())
            continuing_teachers = total_teachers - departed_teachers
            turnover_rate = departed_teachers / total_teachers if total_teachers > 0 else 0.0

            # New teachers entering the school this year
            if yr == 1:
                new_teachers = 0
            else:
                prev_teachers = teachers_by_sch_yr.get((school_id, yr - 1), set())
                new_teachers = len(current_teachers - prev_teachers)

            turnover_records.append(
                {
                    "school_id": school_id,
                    "school_code": sub["school_code"].iloc[0],
                    "school_name_en": sub["school_name_en"].iloc[0],
                    "governorate": sub["governorate"].iloc[0],
                    "academic_year_id": yr,
                    "academic_year_code": sub["academic_year_code"].iloc[0],
                    "total_teachers": total_teachers,
                    "continuing_teachers": continuing_teachers,
                    "new_teachers": new_teachers,
                    "departed_teachers": departed_teachers,
                    "turnover_rate": round(turnover_rate, 4),
                }
            )

    df_turnover = pd.DataFrame(turnover_records)

    # 3. Build School Teacher Workforce Metrics (400 rows)
    workforce_records = []
    for (school_id, yr), grp in df_eff.groupby(["school_id", "academic_year_id"]):
        n_teachers = len(grp)
        enr_match = sch_enr[
            (sch_enr["school_id"] == school_id) & (sch_enr["academic_year_id"] == yr)
        ]
        n_students = (
            int(enr_match["student_enrollment_count"].iloc[0]) if len(enr_match) > 0 else 0
        )
        st_ratio = round(n_students / n_teachers, 2) if n_teachers > 0 else 0.0

        mean_exp = float(grp["years_experience"].mean())
        pct_bachelor = float((grp["qualification_level"] == "Bachelor").mean() * 100.0)
        pct_master = float((grp["qualification_level"] == "Master").mean() * 100.0)
        pct_phd = float((grp["qualification_level"] == "PhD").mean() * 100.0)
        pct_higher_diploma = float(
            (grp["qualification_level"] == "Higher_Diploma").mean() * 100.0
        )

        att_mean = float(grp["teacher_attendance_rate"].mean())
        training_mean = float(grp["training_hours_completed"].mean())
        turnover_sub = df_turnover[
            (df_turnover["school_id"] == school_id) & (df_turnover["academic_year_id"] == yr)
        ]
        t_rate = float(turnover_sub["turnover_rate"].iloc[0]) if len(turnover_sub) > 0 else 0.0

        eff_mean = float(grp["teacher_adjusted_effectiveness"].mean())
        eff_disp = float(grp["teacher_adjusted_effectiveness"].std())
        supp_count = int((grp["support_category"] == "SUPPORTED").sum())

        workforce_records.append(
            {
                "school_id": school_id,
                "school_code": grp["school_code"].iloc[0],
                "school_name_en": grp["school_name_en"].iloc[0],
                "governorate": grp["governorate"].iloc[0],
                "school_type": grp["school_type"].iloc[0],
                "academic_year_id": yr,
                "academic_year_code": grp["academic_year_code"].iloc[0],
                "teacher_count": n_teachers,
                "student_enrollment_count": n_students,
                "student_teacher_ratio": st_ratio,
                "mean_years_experience": round(mean_exp, 2),
                "pct_bachelor": round(pct_bachelor, 2),
                "pct_master": round(pct_master, 2),
                "pct_phd": round(pct_phd, 2),
                "pct_higher_diploma": round(pct_higher_diploma, 2),
                "teacher_attendance_rate_mean": round(att_mean, 2),
                "training_hours_mean": round(training_mean, 2),
                "turnover_rate": round(t_rate, 4),
                "mean_adjusted_teacher_effectiveness": round(eff_mean, 4),
                "effectiveness_dispersion": round(eff_disp, 4),
                "supported_teacher_count": supp_count,
            }
        )

    df_workforce = pd.DataFrame(workforce_records)
    logger.info(
        f"Built turnover metrics ({len(df_turnover)} rows) and "
        f"school workforce metrics ({len(df_workforce)} rows)."
    )
    return df_turnover, df_workforce


def run_teacher_turnover_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load inputs, execute turnover and workforce aggregation, and persist."""
    eff_path = OUTPUT_DIR / "teacher_adjusted_effectiveness.parquet"
    if not eff_path.exists():
        from src.analytics.teachers.adjusted_effectiveness import run_adjusted_effectiveness_pipeline
        df_eff = run_adjusted_effectiveness_pipeline()
    else:
        df_eff = pd.read_parquet(eff_path)

    df_enr = pd.read_parquet(RAW_DIR / "facts" / "fact_student_enrollment.parquet")

    df_turnover, df_workforce = compute_turnover_and_workforce(df_eff, df_enr)

    turnover_path = OUTPUT_DIR / "teacher_turnover_by_school_year.parquet"
    workforce_path = OUTPUT_DIR / "school_teacher_workforce_metrics.parquet"

    df_turnover.to_parquet(turnover_path, index=False)
    df_workforce.to_parquet(workforce_path, index=False)

    logger.info(f"Saved: {turnover_path} ({turnover_path.stat().st_size / 1e6:.2f} MB)")
    logger.info(f"Saved: {workforce_path} ({workforce_path.stat().st_size / 1e6:.2f} MB)")

    return df_turnover, df_workforce


if __name__ == "__main__":
    run_teacher_turnover_pipeline()
