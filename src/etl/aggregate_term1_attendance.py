"""Term 1 Attendance Feature Aggregation Module.

Aggregates observable Term 1 attendance records, absence rates, unexcused absence ratios,
and distinctly distinguishes the 25% chronic absence flag from the 30% absence rule.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_term1_attendance(raw_dir: Path) -> pd.DataFrame:
    """Extract and engineer Term 1 attendance features.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        Term 1 attendance features keyed on enrollment_id.
    """
    att_path = raw_dir / "facts" / "fact_attendance.parquet"
    table_att = pq.read_table(
        att_path,
        columns=[
            "enrollment_id",
            "term",
            "school_days_count",
            "present_days",
            "excused_absence_days",
            "unexcused_absence_days",
            "late_days",
            "attendance_rate",
            "chronic_absence_flag",
        ],
        filters=[("term", "==", 1)],
    )
    df_att = table_att.to_pandas()

    # Derived rates and deterministic flags
    total_absences = df_att["excused_absence_days"] + df_att["unexcused_absence_days"]
    df_att["term1_absence_rate"] = total_absences / df_att["school_days_count"]
    df_att["term1_unexcused_absence_ratio"] = df_att["unexcused_absence_days"] / (total_absences + 1e-6)

    # Distinct attendance flag semantics:
    # 1. Raw 25% threshold chronic absence flag (named explicitly)
    df_att["term1_chronic_absence_flag_25pct"] = df_att["chronic_absence_flag"]
    # 2. Strict 30% absence flag derived deterministically from Term 1 observables
    df_att["term1_absence_gt30_flag"] = (df_att["term1_absence_rate"] > 0.30).astype(int)

    # Rename base columns to follow clear term1 naming conventions
    df_out = df_att[[
        "enrollment_id",
        "attendance_rate",
        "present_days",
        "school_days_count",
        "excused_absence_days",
        "unexcused_absence_days",
        "late_days",
        "term1_absence_rate",
        "term1_unexcused_absence_ratio",
        "term1_chronic_absence_flag_25pct",
        "term1_absence_gt30_flag",
    ]].rename(columns={
        "attendance_rate": "term1_attendance_rate",
        "present_days": "term1_present_days",
        "school_days_count": "term1_school_days_count",
        "excused_absence_days": "term1_excused_absence_days",
        "unexcused_absence_days": "term1_unexcused_absence_days",
        "late_days": "term1_late_days",
    })

    return df_out
