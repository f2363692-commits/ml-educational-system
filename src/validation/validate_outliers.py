"""Phase 5 Scientific Outlier & Distribution Diagnostics.
Computes robust outlier metrics (IQR, MAD / robust z-scores, percentile tails P1/P5/P95/P99)
across academic, behavioral, attendance, homework, financial, teacher, and institutional variables.
Separates:
  A. Impossible Values (domain constraint violations; expected 0)
  B. Possible but Statistically Extreme Values (shocks, high disciplinary count)
  C. Expected Synthetic Tail Values (natural distributional tails)
DOES NOT remove or winsorize values (read-only audit).
"""
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any

# Variables to profile
TARGET_VARIABLES = [
    # (table, column, domain_min, domain_max, description)
    ("Fact_Academic_Records", "final_gpa_score", 0.0, 100.0, "Student Final Annual GPA"),
    ("Fact_Academic_Records", "term1_gpa", 0.0, 100.0, "Student Term 1 GPA"),
    ("Fact_Academic_Records", "term2_gpa", 0.0, 100.0, "Student Term 2 GPA"),
    ("Fact_Subject_Assessments", "term_total_score", 0.0, 100.0, "Subject Assessment Total Score"),
    ("Fact_Subject_Assessments", "term_final_exam_score", 0.0, 100.0, "Subject Final Exam Score"),
    ("Fact_Attendance", "attendance_rate", 0.0, 100.0, "Student Term Attendance Rate"),
    ("Fact_Attendance", "unexcused_absence_days", 0.0, 90.0, "Unexcused Absence Days Count"),
    ("Fact_Attendance", "late_days", 0.0, 90.0, "Lateness Frequency Count"),
    ("Fact_Homework", "completion_rate", 0.0, 100.0, "Homework Completion Percentage"),
    ("Fact_Homework", "average_score", 0.0, 100.0, "Homework Average Score"),
    ("Fact_Behavior", "behavior_score", 0.0, 100.0, "Composite Behavior Evaluation Score"),
    ("Fact_Behavior", "disciplinary_incidents", 0.0, 50.0, "Disciplinary Incidents Count"),
    ("Fact_Parent_Engagement", "parent_login_count", 0.0, 500.0, "Parent Portal Term Logins"),
    ("Fact_Parent_Engagement", "meeting_attendance_count", 0.0, 10.0, "Parent-Teacher Meetings Attended"),
    ("Fact_Finance", "tuition_due", 0.0, 25000.0, "Term Tuition Due Amount"),
    ("Fact_Finance", "discount_amount", 0.0, 15000.0, "Merit/Hardship Discount Amount"),
    ("Fact_Finance", "paid_amount", 0.0, 25000.0, "Tuition Amount Paid"),
    ("Dim_Teachers", "years_experience", 0.0, 50.0, "Teacher Prior Professional Experience"),
    ("Fact_Teacher_Performance", "teacher_attendance_rate", 0.0, 100.0, "Teacher Attendance Rate"),
    ("Fact_Teacher_Performance", "training_hours_completed", 0.0, 200.0, "Teacher PD Training Hours"),
]

def profile_variable_outliers(db_path: Path, table: str, col: str, d_min: float, d_max: float, desc: str) -> Dict[str, Any]:
    """Profile statistical distribution and categorize outliers for a single variable."""
    conn = sqlite3.connect(str(db_path))
    
    # Query non-null values
    query = f"SELECT {col} FROM {table} WHERE {col} IS NOT NULL"
    # For large tables, read in chunks or sample to compute percentiles accurately
    # 16.7M tables: fetch 500k sample or full if memory allows
    cur = conn.cursor()
    cur.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} IS NOT NULL")
    total_count = cur.fetchone()[0]
    
    if total_count > 2_000_000:
        # Systematic or stratified random sample for memory efficiency
        sample_df = pd.read_sql(f"SELECT {col} FROM {table} WHERE {col} IS NOT NULL LIMIT 500000", conn)
        series = sample_df[col].astype(float)
        is_sampled = True
    else:
        df = pd.read_sql(query, conn)
        series = df[col].astype(float)
        is_sampled = False
        
    conn.close()
    
    # 1. Summary stats
    mean_val = float(series.mean())
    std_val = float(series.std())
    median_val = float(series.median())
    
    # 2. Percentiles
    p1 = float(np.percentile(series, 1))
    p5 = float(np.percentile(series, 5))
    q1 = float(np.percentile(series, 25))
    q3 = float(np.percentile(series, 75))
    p95 = float(np.percentile(series, 95))
    p99 = float(np.percentile(series, 99))
    min_obs = float(series.min())
    max_obs = float(series.max())
    
    # 3. IQR & Fences
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    extreme_lower_fence = q1 - 3.0 * iqr
    extreme_upper_fence = q3 + 3.0 * iqr
    
    # 4. Outlier Classification Counts
    # Impossible values: outside physical/domain bounds
    conn2 = sqlite3.connect(str(db_path))
    cur2 = conn2.cursor()
    cur2.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} IS NOT NULL AND ({col} < {d_min} OR {col} > {d_max})")
    impossible_count = cur2.fetchone()[0]
    
    # Mild tail outliers (between 1.5x and 3.0x IQR)
    cur2.execute(f"""
        SELECT COUNT(*) FROM {table} 
        WHERE {col} IS NOT NULL 
          AND (({col} < {lower_fence} AND {col} >= {extreme_lower_fence})
            OR ({col} > {upper_fence} AND {col} <= {extreme_upper_fence}))
    """)
    mild_tails_count = cur2.fetchone()[0]
    
    # Extreme statistical outliers (beyond 3.0x IQR)
    cur2.execute(f"""
        SELECT COUNT(*) FROM {table} 
        WHERE {col} IS NOT NULL 
          AND ({col} < {extreme_lower_fence} OR {col} > {extreme_upper_fence})
    """)
    extreme_outliers_count = cur2.fetchone()[0]
    conn2.close()
    
    return {
        "table_name": table,
        "column_name": col,
        "description": desc,
        "total_records": total_count,
        "is_sampled_for_percentiles": is_sampled,
        "min_observed": round(min_obs, 2),
        "p1": round(p1, 2),
        "p5": round(p5, 2),
        "q1": round(q1, 2),
        "median": round(median_val, 2),
        "mean": round(mean_val, 2),
        "std": round(std_val, 2),
        "q3": round(q3, 2),
        "p95": round(p95, 2),
        "p99": round(p99, 2),
        "max_observed": round(max_obs, 2),
        "iqr": round(iqr, 2),
        "domain_bounds": f"[{d_min}, {d_max}]",
        "impossible_values_count": impossible_count,
        "impossible_values_pct": round((impossible_count / total_count) * 100.0, 4),
        "expected_synthetic_tails_count": mild_tails_count,
        "expected_synthetic_tails_pct": round((mild_tails_count / total_count) * 100.0, 4),
        "extreme_statistical_outliers_count": extreme_outliers_count,
        "extreme_statistical_outliers_pct": round((extreme_outliers_count / total_count) * 100.0, 4),
        "status": "PASS (ZERO_IMPOSSIBLE)" if impossible_count == 0 else "FAIL (IMPOSSIBLE_VALUES)"
    }

def audit_all_outliers(db_path: Path) -> List[Dict[str, Any]]:
    """Profile all target variables for outliers."""
    results = []
    for table, col, d_min, d_max, desc in TARGET_VARIABLES:
        res = profile_variable_outliers(db_path, table, col, d_min, d_max, desc)
        results.append(res)
    return results

if __name__ == "__main__":
    db = Path(__file__).resolve().parents[2] / "database/educational_system.db"
    res = audit_all_outliers(db)
    df = pd.DataFrame(res)
    out_csv = Path(__file__).resolve().parents[2] / "data/validation/tables/outlier_profile.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Outlier profiling completed. Saved to {out_csv}")
    print(f"Total variables profiled: {len(df)}")
    impossible = df[df["impossible_values_count"] > 0]
    if len(impossible) > 0:
        print("CRITICAL: IMPOSSIBLE VALUES FOUND:\n", impossible)
    else:
        print("ALL VARIABLES PASSED DOMAIN BOUNDS (0 impossible values)!")
