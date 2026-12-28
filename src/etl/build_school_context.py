"""School Context & Canonical Prior-Year Metrics Feature Engineering Module.

Extracts static school attributes and derives authoritative lagged metrics strictly
from base persisted tables (Fact_Academic_Records, Fact_Student_Enrollment,
Fact_Attendance, Fact_Teacher_Assignments) using canonical At_Risk V2 outcomes.

Strict Guardrail Enforcements:
- school_prior_year_at_risk_rate is recomputed from canonical At_Risk V2 outcomes.
- All prior-year metrics strictly use year t-1 records (target_academic_year_id = source_year + 1).
- school_age is derived dynamically relative to the academic year start year.
- Quarantined metrics (value_added, performance_index, tier) are strictly omitted.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_school_context(raw_dir: Path) -> pd.DataFrame:
    """Build static school attributes and authoritative prior-year school metrics.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        School context features keyed on (school_id, academic_year_id).
    """
    # 1. Dim_Schools (Static)
    schools_path = raw_dir / "dimensions" / "dim_schools.parquet"
    df_schools = pq.read_table(
        schools_path,
        columns=[
            "school_id",
            "school_type",
            "governorate_id",
            "area_id",
            "gender_category",
            "establishment_year",
            "capacity",
            "urban_rural",
        ],
    ).to_pandas()

    # 2. Dim_Academic_Years for exact start_year
    years_path = raw_dir / "dimensions" / "dim_academic_years.parquet"
    df_years = pq.read_table(
        years_path,
        columns=["year_id", "start_year"],
    ).to_pandas().rename(columns={"year_id": "academic_year_id"})

    # Cross join schools and years to create base grid for all 20 schools x 20 years
    grid = df_schools.assign(key=1).merge(df_years.assign(key=1), on="key").drop(columns=["key"])
    grid["school_age"] = grid["start_year"] - grid["establishment_year"]

    # 3. Base student outcomes for authoritative annual school aggregation
    enr_path = raw_dir / "facts" / "fact_student_enrollment.parquet"
    df_enr = pq.read_table(
        enr_path,
        columns=["enrollment_id", "school_id", "academic_year_id", "promotion_status"],
    ).to_pandas()

    acad_path = raw_dir / "facts" / "fact_academic_records.parquet"
    df_acad = pq.read_table(
        acad_path,
        columns=["enrollment_id", "final_gpa_score", "term1_gpa", "at_risk"],
    ).to_pandas()

    att_path = raw_dir / "facts" / "fact_attendance.parquet"
    df_att = pq.read_table(
        att_path,
        columns=["enrollment_id", "attendance_rate"],
    ).to_pandas()
    att_mean = df_att.groupby("enrollment_id")["attendance_rate"].mean().rename("annual_attendance_rate").reset_index()

    # Teachers count per school-year
    ta_path = raw_dir / "facts" / "fact_teacher_assignments.parquet"
    df_ta = pq.read_table(
        ta_path,
        columns=["school_id", "academic_year_id", "teacher_id"],
    ).to_pandas()
    teacher_counts = df_ta.groupby(["school_id", "academic_year_id"])["teacher_id"].nunique().rename("teacher_count").reset_index()

    # Merge student outcomes
    m_stud = df_enr.merge(df_acad, on="enrollment_id").merge(att_mean, on="enrollment_id")

    # Authoritative annual school rollup
    school_annual = m_stud.groupby(["school_id", "academic_year_id"]).agg(
        student_count=("enrollment_id", "count"),
        mean_final_gpa=("final_gpa_score", "mean"),
        mean_term1_gpa=("term1_gpa", "mean"),
        at_risk_rate=("at_risk", "mean"),
        pass_rate=("final_gpa_score", lambda x: (x >= 50.0).mean()),
        repeat_rate=("promotion_status", lambda x: (x == "Repeated").mean()),
        withdrawal_rate=("promotion_status", lambda x: (x == "Withdrawn").mean()),
        attendance_rate=("annual_attendance_rate", "mean"),
    ).reset_index()

    school_annual = school_annual.merge(teacher_counts, on=["school_id", "academic_year_id"], how="left")
    school_annual["student_teacher_ratio"] = (
        school_annual["student_count"] / (school_annual["teacher_count"] + 1e-6)
    )

    # 4. Construct strictly lagged t-1 prior-year school metrics
    school_lagged = school_annual.copy()
    school_lagged["target_academic_year_id"] = school_lagged["academic_year_id"] + 1
    school_lagged = school_lagged.rename(columns={
        "student_count": "school_prior_year_student_count",
        "teacher_count": "school_prior_year_teacher_count",
        "student_teacher_ratio": "school_prior_year_student_teacher_ratio",
        "mean_final_gpa": "school_prior_year_mean_final_gpa",
        "mean_term1_gpa": "school_prior_year_mean_term1_gpa",
        "at_risk_rate": "school_prior_year_at_risk_rate",
        "pass_rate": "school_prior_year_pass_rate",
        "repeat_rate": "school_prior_year_repeat_rate",
        "withdrawal_rate": "school_prior_year_withdrawal_rate",
        "attendance_rate": "school_prior_year_attendance_rate",
        "academic_year_id": "school_prior_year_source_year",
    })

    # Join onto the full (school_id, academic_year_id) grid
    df_out = grid.merge(
        school_lagged,
        left_on=["school_id", "academic_year_id"],
        right_on=["school_id", "target_academic_year_id"],
        how="left",
    ).drop(columns=["target_academic_year_id", "start_year", "establishment_year"])

    return df_out
