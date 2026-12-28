"""Student Transfer History Feature Engineering Module.

Extracts prior transfer history and current-year pre-cutoff transfers.

Strict Guardrail Enforcements:
- All transfers in Fact_Student_Transfers are 'Between_Years' transfers executed
  at the transition between academic years, strictly preceding the Term 1 cutoff.
- prior_transfer_count only includes transfers from academic years strictly less
  than the current year (transfer_year < academic_year_id).
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_transfer_history(raw_dir: Path) -> pd.DataFrame:
    """Build student transfer history features.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        Transfer history features keyed on enrollment_id.
    """
    # 1. Fact_Student_Transfers
    tr_path = raw_dir / "facts" / "fact_student_transfers.parquet"
    df_tr = pq.read_table(
        tr_path,
        columns=["transfer_id", "student_id", "academic_year_id"],
    ).to_pandas().rename(columns={"academic_year_id": "transfer_year"})

    # 2. Fact_Student_Enrollment
    enr_path = raw_dir / "facts" / "fact_student_enrollment.parquet"
    df_enr = pq.read_table(
        enr_path,
        columns=["enrollment_id", "student_id", "academic_year_id"],
    ).to_pandas()

    # Merge on student_id to evaluate timing
    m = df_enr.merge(df_tr, on="student_id", how="left")

    m["is_transfer_curr"] = (m["transfer_year"] == m["academic_year_id"]).astype(int)
    m["is_transfer_prior"] = (m["transfer_year"] < m["academic_year_id"]).astype(int)

    # Aggregate back to enrollment_id grain
    agg = m.groupby("enrollment_id").agg(
        transferred_this_year=("is_transfer_curr", "max"),
        prior_transfer_count=("is_transfer_prior", "sum"),
    ).reset_index()

    agg["transferred_this_year"] = agg["transferred_this_year"].fillna(0).astype(int)
    agg["prior_transfer_count"] = agg["prior_transfer_count"].fillna(0).astype(int)

    return agg
