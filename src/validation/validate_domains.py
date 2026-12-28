"""Phase 5 Domain & Range Validator.
Validates that all numerical scores, rates, counts, categories, and identifiers strictly adhere
to configured pedagogical and physical domain boundaries without silent clipping.
"""
import sqlite3
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any

DOMAIN_RULES = [
    # Table, Column/Check, SQL condition for valid records, Expected description, Severity
    ("Fact_Academic_Records", "final_gpa_score", "final_gpa_score BETWEEN 0.0 AND 100.0", "0.0 <= Final_GPA <= 100.0", "CRITICAL"),
    ("Fact_Academic_Records", "term1_gpa", "term1_gpa BETWEEN 0.0 AND 100.0", "0.0 <= Term1_GPA <= 100.0", "CRITICAL"),
    ("Fact_Academic_Records", "term2_gpa", "term2_gpa BETWEEN 0.0 AND 100.0", "0.0 <= Term2_GPA <= 100.0", "CRITICAL"),
    ("Fact_Academic_Records", "at_risk", "at_risk IN (0, 1)", "Binary At_Risk in {0, 1}", "CRITICAL"),
    ("Fact_Academic_Records", "term1_failed_subjects_count", "term1_failed_subjects_count >= 0", "Non-negative Term 1 failed subjects", "CRITICAL"),
    ("Fact_Academic_Records", "term2_failed_subjects_count", "term2_failed_subjects_count >= 0", "Non-negative Term 2 failed subjects", "CRITICAL"),
    ("Fact_Attendance", "attendance_rate", "attendance_rate BETWEEN 0.0 AND 100.0", "0.0 <= Attendance Rate <= 100.0", "CRITICAL"),
    ("Fact_Attendance", "school_days_count", "school_days_count > 0", "School days > 0", "CRITICAL"),
    ("Fact_Attendance", "present_days", "present_days <= school_days_count", "Present days <= school days", "CRITICAL"),
    ("Fact_Attendance", "unexcused_absence_days", "unexcused_absence_days >= 0", "Unexcused days >= 0", "CRITICAL"),
    ("Fact_Attendance", "days_balance", "present_days + excused_absence_days + unexcused_absence_days = school_days_count", "Absence + present = school days", "CRITICAL"),
    ("Fact_Attendance", "term", "term IN (1, 2)", "Term in {1, 2}", "CRITICAL"),
    ("Fact_Behavior", "behavior_score", "behavior_score BETWEEN 0.0 AND 100.0", "0.0 <= Behavior Score <= 100.0", "CRITICAL"),
    ("Fact_Behavior", "severe_incidents", "severe_incidents <= disciplinary_incidents", "Severe incidents <= disciplinary incidents", "CRITICAL"),
    ("Fact_Behavior", "disciplinary_incidents", "disciplinary_incidents >= 0", "Disciplinary incidents >= 0", "CRITICAL"),
    ("Fact_Homework", "completion_rate", "completion_rate BETWEEN 0.0 AND 100.0", "0.0 <= Homework Completion <= 100.0", "CRITICAL"),
    ("Fact_Homework", "assignments_submitted", "assignments_submitted <= assignments_assigned", "Submitted <= assigned homework", "CRITICAL"),
    ("Fact_Homework", "late_submissions", "late_submissions <= assignments_submitted", "Late submissions <= submitted", "CRITICAL"),
    ("Fact_Parent_Engagement", "meetings_balance", "meeting_attendance_count <= meetings_scheduled_count", "Meetings attended <= scheduled", "CRITICAL"),
    ("Fact_Parent_Engagement", "notification_response_rate", "notification_response_rate IS NULL OR notification_response_rate BETWEEN 0.0 AND 100.0", "0.0 <= Response Rate <= 100.0 or NULL", "CRITICAL"),
    ("Fact_Finance", "net_tuition_due", "net_tuition_due >= 0.0", "Net tuition >= 0", "CRITICAL"),
    ("Fact_Finance", "paid_amount", "paid_amount >= 0.0", "Paid amount >= 0", "CRITICAL"),
    ("Fact_Finance", "balance_remaining", "balance_remaining >= 0.0", "Balance remaining >= 0", "CRITICAL"),
    ("Fact_Finance", "payment_status", "payment_status IN ('Fully_Paid', 'Partially_Paid', 'Unpaid')", "Valid payment status category", "CRITICAL"),
    ("Dim_Schools", "capacity", "capacity BETWEEN 2600 AND 5200", "Capacity within approved range [2600, 5200]", "CRITICAL"),
    ("Dim_Schools", "school_type", "school_type IN ('Public', 'Private')", "School type in {'Public', 'Private'}", "CRITICAL"),
    ("Fact_Student_Enrollment", "grade_level_id", "grade_level_id BETWEEN 1 AND 12", "Grade level in [1, 12]", "CRITICAL"),
    ("Fact_Student_Enrollment", "promotion_status", "promotion_status IN ('Promoted', 'Repeated', 'Withdrawn', 'Graduated')", "Valid promotion status category", "CRITICAL"),
    ("Dim_Teachers", "years_experience", "years_experience >= 0", "Non-negative teacher experience", "CRITICAL"),
    ("Dim_Teachers", "qualification_level", "qualification_level IN ('Bachelor', 'Master', 'PhD', 'Higher_Diploma')", "Valid teacher qualification category", "MAJOR"),
    ("Fact_Subject_Assessments", "term_total_score", "term_total_score BETWEEN 0.0 AND 100.0", "0.0 <= Assessment Total <= 100.0", "CRITICAL"),
    ("Fact_Subject_Assessments", "term_final_exam_score", "term_final_exam_score BETWEEN 0.0 AND 100.0", "0.0 <= Exam Score <= 100.0", "CRITICAL"),
    ("Fact_Subject_Assessments", "coursework_score", "coursework_score BETWEEN 0.0 AND 100.0", "0.0 <= Coursework Score <= 100.0", "CRITICAL"),
]

def validate_domains(db_path: Path) -> List[Dict[str, Any]]:
    """Execute domain and range validations against the SQLite database."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    
    results = []
    
    for table, col_or_check, valid_cond, expected_desc, severity in DOMAIN_RULES:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        total_rows = cur.fetchone()[0]
        
        cur.execute(f"SELECT COUNT(*) FROM {table} WHERE NOT ({valid_cond})")
        violations = cur.fetchone()[0]
        
        pct_violation = round((violations / total_rows) * 100.0, 4) if total_rows > 0 else 0.0
        status = "PASS" if violations == 0 else ("FAIL" if severity == "CRITICAL" else "WARN")
        
        results.append({
            "table_name": table,
            "column_or_check": col_or_check,
            "expected_rule": expected_desc,
            "total_rows": total_rows,
            "violations_count": violations,
            "violation_pct": pct_violation,
            "severity": severity,
            "status": status
        })
        
    conn.close()
    return results

if __name__ == "__main__":
    db = Path(__file__).resolve().parents[2] / "database/educational_system.db"
    res = validate_domains(db)
    df = pd.DataFrame(res)
    out_csv = Path(__file__).resolve().parents[2] / "data/validation/tables/domain_validation.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Domain validation completed. Saved to {out_csv}")
    print(f"Total domain rules evaluated: {len(df)}")
    violations_df = df[df["violations_count"] > 0]
    if len(violations_df) > 0:
        print("VIOLATIONS FOUND:\n", violations_df)
    else:
        print("ALL DOMAIN CHECKS PASSED (0 violations)!")
