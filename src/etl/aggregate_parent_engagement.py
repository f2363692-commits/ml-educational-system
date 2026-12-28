"""Term 1 Parent Engagement Feature Aggregation Module.

Aggregates observable Term 1 parent communication metrics, portal activity,
meeting attendance, and mobile application engagement indices.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def build_parent_engagement(raw_dir: Path) -> pd.DataFrame:
    """Extract and engineer Term 1 parent engagement features.

    Parameters
    ----------
    raw_dir : Path
        Directory containing raw parquet tables.

    Returns
    -------
    pd.DataFrame
        Term 1 parent engagement features keyed on enrollment_id.
    """
    pe_path = raw_dir / "facts" / "fact_parent_engagement.parquet"
    table_pe = pq.read_table(
        pe_path,
        columns=[
            "enrollment_id",
            "term",
            "parent_login_count",
            "days_since_last_parent_login",
            "meeting_attendance_count",
            "meetings_scheduled_count",
            "notification_response_rate",
            "parent_app_engagement_index",
            "school_contact_count",
        ],
        filters=[("term", "==", 1)],
    )
    df_pe = table_pe.to_pandas()

    df_pe["term1_meeting_attendance_ratio"] = (
        df_pe["meeting_attendance_count"]
        / (df_pe["meetings_scheduled_count"] + 1e-6)
    )

    df_out = df_pe[[
        "enrollment_id",
        "parent_login_count",
        "days_since_last_parent_login",
        "meeting_attendance_count",
        "meetings_scheduled_count",
        "term1_meeting_attendance_ratio",
        "notification_response_rate",
        "parent_app_engagement_index",
        "school_contact_count",
    ]].rename(columns={
        "parent_login_count": "term1_parent_login_count",
        "days_since_last_parent_login": "term1_days_since_last_parent_login",
        "meeting_attendance_count": "term1_meeting_attendance_count",
        "meetings_scheduled_count": "term1_meetings_scheduled_count",
        "notification_response_rate": "term1_notification_response_rate",
        "parent_app_engagement_index": "term1_parent_app_engagement_index",
        "school_contact_count": "term1_school_contact_count",
    })

    return df_out
