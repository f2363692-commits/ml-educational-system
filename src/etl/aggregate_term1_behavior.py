"""Term 1 Behavior Feature Aggregation Module.

Aggregates observable Term 1 behavioral metrics, classroom engagement scores,
disciplinary incident counts, and positive reinforcement events.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_term1_behavior(raw_dir: Path) -> pd.DataFrame:
    """Extract and engineer Term 1 behavioral features.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        Term 1 behavioral features keyed on enrollment_id.
    """
    beh_path = raw_dir / "facts" / "fact_behavior.parquet"
    table_beh = pq.read_table(
        beh_path,
        columns=[
            "enrollment_id",
            "term",
            "disciplinary_incidents",
            "severe_incidents",
            "positive_behavior_events",
            "lateness_count",
            "classroom_engagement_score",
            "behavior_score",
        ],
        filters=[("term", "==", 1)],
    )
    df_beh = table_beh.to_pandas()

    df_beh["term1_disciplinary_severity_index"] = (
        df_beh["disciplinary_incidents"] + 2 * df_beh["severe_incidents"]
    )

    df_out = df_beh[[
        "enrollment_id",
        "behavior_score",
        "classroom_engagement_score",
        "disciplinary_incidents",
        "severe_incidents",
        "positive_behavior_events",
        "lateness_count",
        "term1_disciplinary_severity_index",
    ]].rename(columns={
        "behavior_score": "term1_behavior_score",
        "classroom_engagement_score": "term1_classroom_engagement_score",
        "disciplinary_incidents": "term1_disciplinary_incidents",
        "severe_incidents": "term1_severe_incidents",
        "positive_behavior_events": "term1_positive_behavior_events",
        "lateness_count": "term1_behavior_lateness_count",
    })

    return df_out
