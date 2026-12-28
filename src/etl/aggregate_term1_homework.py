"""Term 1 Homework Feature Aggregation Module.

Aggregates observable Term 1 homework outcomes, submission metrics, completion rates,
and homework score dispersion across subjects.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_term1_homework(raw_dir: Path) -> pd.DataFrame:
    """Extract and aggregate Term 1 homework features.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        Term 1 homework features keyed on enrollment_id.
    """
    hw_path = raw_dir / "facts" / "fact_homework.parquet"
    table_hw = pq.read_table(
        hw_path,
        columns=[
            "enrollment_id",
            "subject_id",
            "term",
            "assignments_assigned",
            "assignments_submitted",
            "late_submissions",
            "average_score",
            "completion_rate",
        ],
        filters=[("term", "==", 1)],
    )
    df_hw = table_hw.to_pandas()

    agg_hw = df_hw.groupby("enrollment_id").agg(
        term1_homework_score_mean=("average_score", "mean"),
        term1_homework_score_std=("average_score", "std"),
        term1_homework_completion_rate=("completion_rate", "mean"),
        term1_assignments_assigned_sum=("assignments_assigned", "sum"),
        term1_assignments_submitted_sum=("assignments_submitted", "sum"),
        term1_late_submissions_sum=("late_submissions", "sum"),
    ).reset_index()

    agg_hw["term1_late_submission_rate"] = (
        agg_hw["term1_late_submissions_sum"]
        / (agg_hw["term1_assignments_submitted_sum"] + 1e-6)
    )

    return agg_hw
