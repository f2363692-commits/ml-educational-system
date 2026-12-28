"""Student Longitudinal Historical Feature Engineering Module.

Computes exact prior-year and cumulative historical metrics strictly using observations
prior to the target academic year (source_year < target_year).

Strict Guardrail Enforcements:
- prior_year_* features require source_year == target_year - 1 exactly.
- If year t-1 was not observed (first year or gap), prior_year_* is NaN.
- previous_observed_* captures non-consecutive historical observations with
  years_since_previous_observation.
- Cumulative metrics use expanding windows strictly preceding the current row.
"""
from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np


def build_historical_features(db_path: Path) -> pd.DataFrame:
    """Extract and compute longitudinal historical features.

    Parameters
    ----------
    db_path : Path
        Path to the authoritative SQLite database.

    Returns
    -------
    pd.DataFrame
        Historical lagged and cumulative features keyed on enrollment_id.
    """
    conn = sqlite3.connect(db_path)
    
    # Query student-level annual outcomes with window functions
    sql = """
    WITH annual_summary AS (
        SELECT 
            e.enrollment_id,
            e.student_id,
            e.academic_year_id,
            e.promotion_status,
            ar.final_gpa_score,
            ar.term1_gpa,
            ar.at_risk,
            ar.term2_failed_subjects_count,
            att.att_rate AS annual_attendance_rate,
            beh.beh_score AS annual_behavior_score,
            hw.hw_score AS annual_homework_score
        FROM Fact_Student_Enrollment e
        JOIN Fact_Academic_Records ar ON e.enrollment_id = ar.enrollment_id
        LEFT JOIN (
            SELECT enrollment_id, AVG(attendance_rate) AS att_rate
            FROM Fact_Attendance GROUP BY enrollment_id
        ) att ON e.enrollment_id = att.enrollment_id
        LEFT JOIN (
            SELECT enrollment_id, AVG(behavior_score) AS beh_score
            FROM Fact_Behavior GROUP BY enrollment_id
        ) beh ON e.enrollment_id = beh.enrollment_id
        LEFT JOIN (
            SELECT enrollment_id, AVG(average_score) AS hw_score
            FROM Fact_Homework GROUP BY enrollment_id
        ) hw ON e.enrollment_id = hw.enrollment_id
    )
    SELECT 
        enrollment_id,
        student_id,
        academic_year_id,
        -- Exact Prior Year (source_year == target_year - 1)
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN LAG(final_gpa_score, 1) OVER w ELSE NULL END AS prior_year_final_gpa,
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN LAG(term1_gpa, 1) OVER w ELSE NULL END AS prior_year_term1_gpa,
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN LAG(at_risk, 1) OVER w ELSE NULL END AS prior_year_at_risk,
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN LAG(term2_failed_subjects_count, 1) OVER w ELSE NULL END AS prior_year_failed_subjects,
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN (CASE WHEN LAG(promotion_status, 1) OVER w = 'Repeated' THEN 1 ELSE 0 END) 
             ELSE NULL END AS prior_year_repeated,
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN LAG(annual_attendance_rate, 1) OVER w ELSE NULL END AS prior_year_attendance_rate,
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN LAG(annual_behavior_score, 1) OVER w ELSE NULL END AS prior_year_behavior_score,
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN LAG(annual_homework_score, 1) OVER w ELSE NULL END AS prior_year_homework_score,
        CASE WHEN LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
             THEN LAG(academic_year_id, 1) OVER w ELSE NULL END AS prior_year_source_year,
             
        -- Gap-tolerant Previous Observation
        LAG(final_gpa_score, 1) OVER w AS previous_observed_final_gpa,
        (academic_year_id - LAG(academic_year_id, 1) OVER w) AS years_since_previous_observation,
        
        -- Trend: change from (t-2) to (t-1)
        CASE WHEN (LAG(academic_year_id, 1) OVER w = academic_year_id - 1 
                   AND LAG(academic_year_id, 2) OVER w = academic_year_id - 2)
             THEN (LAG(final_gpa_score, 1) OVER w - LAG(final_gpa_score, 2) OVER w)
             ELSE NULL END AS historical_gpa_trend,
             
        -- Cumulative History (strictly years < t)
        AVG(final_gpa_score) OVER (
            PARTITION BY student_id ORDER BY academic_year_id 
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS cumulative_historical_gpa_mean,
        COUNT(final_gpa_score) OVER (
            PARTITION BY student_id ORDER BY academic_year_id 
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_enrollment_count,
        SUM(CASE WHEN promotion_status = 'Repeated' THEN 1 ELSE 0 END) OVER (
            PARTITION BY student_id ORDER BY academic_year_id 
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_repeat_count
    FROM annual_summary
    WINDOW w AS (PARTITION BY student_id ORDER BY academic_year_id);
    """
    df = pd.read_sql_query(sql, conn)
    conn.close()
    
    # Cast counts properly
    df["prior_enrollment_count"] = df["prior_enrollment_count"].fillna(0).astype(int)
    df["prior_repeat_count"] = df["prior_repeat_count"].fillna(0).astype(int)
    
    return df
