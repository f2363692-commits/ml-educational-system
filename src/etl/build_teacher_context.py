"""Class-Level Teacher Context Feature Engineering Module.

Aggregates observable teacher qualification, experience, and scheduling metrics
at the class level (class_id, academic_year_id).

Strict Guardrail Enforcements:
- Teacher assignments represent annual classroom allocations established at the
  start of the academic year (September), strictly preceding the Term 1 cutoff.
- Quarantined post-hoc metrics (teacher_effectiveness_score, student_growth_mean)
  are strictly omitted.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_teacher_context(raw_dir: Path) -> pd.DataFrame:
    """Build class-level aggregated teacher context features.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        Class-level teacher context features keyed on (academic_year_id, class_id).
    """
    # 1. Fact_Teacher_Assignments (Annual class schedule allocations)
    ta_path = raw_dir / "facts" / "fact_teacher_assignments.parquet"
    df_ta = pq.read_table(
        ta_path,
        columns=[
            "assignment_id",
            "teacher_id",
            "academic_year_id",
            "class_id",
            "weekly_periods",
        ],
    ).to_pandas()

    # 2. Dim_Teachers (Static teacher credentials)
    t_path = raw_dir / "dimensions" / "dim_teachers.parquet"
    df_t = pq.read_table(
        t_path,
        columns=["teacher_id", "years_experience", "qualification_level"],
    ).to_pandas()

    m = df_ta.merge(df_t, on="teacher_id", how="left")
    m["has_advanced_degree"] = m["qualification_level"].isin(
        ["Master", "PhD", "Doctorate", "Masters"]
    ).astype(int)

    agg = m.groupby(["academic_year_id", "class_id"]).agg(
        class_teacher_count=("teacher_id", "nunique"),
        class_teacher_experience_mean=("years_experience", "mean"),
        class_teacher_experience_std=("years_experience", "std"),
        class_teacher_experience_min=("years_experience", "min"),
        class_teacher_experience_max=("years_experience", "max"),
        class_teacher_masters_phd_ratio=("has_advanced_degree", "mean"),
        class_weekly_periods_sum=("weekly_periods", "sum"),
    ).reset_index()

    return agg
