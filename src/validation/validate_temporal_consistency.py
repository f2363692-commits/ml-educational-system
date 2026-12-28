"""Phase 5 Longitudinal & Temporal Consistency Validator.
Validates enrollment progression, repetition, withdrawal termination, graduation,
transfer timing, and quantifies left/right censoring across the 20 academic years.
"""
import sqlite3
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any

def validate_temporal_consistency(db_path: Path) -> List[Dict[str, Any]]:
    """Execute comprehensive temporal and longitudinal lifecycle checks."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    
    checks = []
    
    # 1. Academic Years Ordering & Range
    cur.execute("SELECT MIN(year_id), MAX(year_id), COUNT(*) FROM Dim_Academic_Years")
    min_y, max_y, count_y = cur.fetchone()
    checks.append({
        "check_category": "Calendar & Years",
        "check_name": "Academic Years Count & Boundary",
        "metric_value": f"Count={count_y}, Range=[{min_y}, {max_y}]",
        "violations_count": 0 if (count_y == 20 and min_y == 1 and max_y == 20) else 1,
        "status": "PASS" if (count_y == 20 and min_y == 1 and max_y == 20) else "FAIL",
        "details": "Exactly 20 sequential academic years (2006/2007 to 2025/2026)"
    })
    
    # 2. Grade 13 or Out of Bounds
    cur.execute("SELECT COUNT(*) FROM Fact_Student_Enrollment WHERE grade_level_id NOT BETWEEN 1 AND 12")
    grade_violations = cur.fetchone()[0]
    checks.append({
        "check_category": "Progression Lifecycle",
        "check_name": "Grade Level Boundaries [1, 12]",
        "metric_value": f"Violations={grade_violations}",
        "violations_count": grade_violations,
        "status": "PASS" if grade_violations == 0 else "FAIL",
        "details": "Zero enrollments with Grade > 12 (No Grade 13)"
    })
    
    # 3. Withdrawal Termination Consistency
    # A student who withdrew in year Y must NOT have any enrollment in year > Y
    cur.execute("""
        SELECT COUNT(*) 
        FROM Fact_Student_Enrollment e1
        JOIN Fact_Student_Enrollment e2 ON e1.student_id = e2.student_id
        WHERE e1.promotion_status = 'Withdrawn'
          AND e2.academic_year_id > e1.academic_year_id
    """)
    withdrawn_violations = cur.fetchone()[0]
    checks.append({
        "check_category": "Progression Lifecycle",
        "check_name": "Withdrawn Student Terminality",
        "metric_value": f"Subsequent Enrollments={withdrawn_violations}",
        "violations_count": withdrawn_violations,
        "status": "PASS" if withdrawn_violations == 0 else "FAIL",
        "details": "Withdrawn students cleanly terminate and never re-enroll"
    })
    
    # 4. Graduation Termination Consistency
    # A student who graduated in year Y must NOT have any enrollment in year > Y
    cur.execute("""
        SELECT COUNT(*) 
        FROM Fact_Student_Enrollment e1
        JOIN Fact_Student_Enrollment e2 ON e1.student_id = e2.student_id
        WHERE e1.promotion_status = 'Graduated'
          AND e2.academic_year_id > e1.academic_year_id
    """)
    graduated_violations = cur.fetchone()[0]
    checks.append({
        "check_category": "Progression Lifecycle",
        "check_name": "Graduated Student Terminality",
        "metric_value": f"Subsequent Enrollments={graduated_violations}",
        "violations_count": graduated_violations,
        "status": "PASS" if graduated_violations == 0 else "FAIL",
        "details": "Graduated students cleanly terminate from secondary system"
    })

    # 5. Graduation Grade Consistency
    # Graduated status should only occur at Grade 12
    cur.execute("SELECT COUNT(*) FROM Fact_Student_Enrollment WHERE promotion_status = 'Graduated' AND grade_level_id != 12")
    non_g12_graduations = cur.fetchone()[0]
    checks.append({
        "check_category": "Progression Lifecycle",
        "check_name": "Graduation Grade Eligibility",
        "metric_value": f"Non-Grade-12 Graduations={non_g12_graduations}",
        "violations_count": non_g12_graduations,
        "status": "PASS" if non_g12_graduations == 0 else "FAIL",
        "details": "Graduation occurs strictly at Grade 12"
    })
    
    # 6. Repetition Progression Consistency
    # If a student repeated in year Y, their next enrollment in year Y+1 must have grade_level_id == prev_grade_level_id
    cur.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT student_id, academic_year_id, grade_level_id, promotion_status,
                   LEAD(grade_level_id) OVER (PARTITION BY student_id ORDER BY academic_year_id) as next_grade,
                   LEAD(academic_year_id) OVER (PARTITION BY student_id ORDER BY academic_year_id) as next_year
            FROM Fact_Student_Enrollment
        ) t
        WHERE promotion_status = 'Repeated' 
          AND next_year = academic_year_id + 1
          AND next_grade != grade_level_id
    """)
    repeat_violations = cur.fetchone()[0]
    checks.append({
        "check_category": "Progression Lifecycle",
        "check_name": "Repeated Students Grade Retention",
        "metric_value": f"Grade Advances on Repeat={repeat_violations}",
        "violations_count": repeat_violations,
        "status": "PASS" if repeat_violations == 0 else "FAIL",
        "details": "Repeated students strictly remain in the same grade level"
    })

    # 7. Promoted Progression Consistency
    # If a student was promoted in year Y, their next enrollment in year Y+1 must have grade_level_id == prev_grade_level_id + 1
    cur.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT student_id, academic_year_id, grade_level_id, promotion_status,
                   LEAD(grade_level_id) OVER (PARTITION BY student_id ORDER BY academic_year_id) as next_grade,
                   LEAD(academic_year_id) OVER (PARTITION BY student_id ORDER BY academic_year_id) as next_year
            FROM Fact_Student_Enrollment
        ) t
        WHERE promotion_status = 'Promoted' 
          AND next_year = academic_year_id + 1
          AND next_grade != grade_level_id + 1
    """)
    promoted_violations = cur.fetchone()[0]
    checks.append({
        "check_category": "Progression Lifecycle",
        "check_name": "Promoted Students Grade Increment",
        "metric_value": f"Irregular Advancements={promoted_violations}",
        "violations_count": promoted_violations,
        "status": "PASS" if promoted_violations == 0 else "FAIL",
        "details": "Promoted students strictly advance by exactly 1 grade level"
    })

    # 8. Transfer Distinct Schools Constraint
    cur.execute("SELECT COUNT(*) FROM Fact_Student_Transfers WHERE from_school_id = to_school_id")
    same_school_transfers = cur.fetchone()[0]
    checks.append({
        "check_category": "Transfer Dynamics",
        "check_name": "Transfer Distinct Schools",
        "metric_value": f"Same-School Transfers={same_school_transfers}",
        "violations_count": same_school_transfers,
        "status": "PASS" if same_school_transfers == 0 else "FAIL",
        "details": "All transfers occur between distinct source and destination schools"
    })

    # 9. School-Year Metrics Coverage (All 20 schools x 20 years = 400 rows)
    cur.execute("SELECT COUNT(*) FROM Fact_School_Year_Metrics")
    sym_count = cur.fetchone()[0]
    checks.append({
        "check_category": "Macro Coverage",
        "check_name": "School-Year Metrics Coverage",
        "metric_value": f"Total Rows={sym_count}",
        "violations_count": 0 if sym_count == 400 else 1,
        "status": "PASS" if sym_count == 400 else "FAIL",
        "details": "Exactly 400 school-year observations (20 schools x 20 years)"
    })

    # 10. Censoring Quantification (Left & Right Censored Student Histories)
    cur.execute("""
        SELECT 
            SUM(CASE WHEN min_year = 1 THEN 1 ELSE 0 END) as left_censored,
            SUM(CASE WHEN max_year = 20 AND final_status NOT IN ('Graduated', 'Withdrawn') THEN 1 ELSE 0 END) as right_censored,
            COUNT(*) as total_students
        FROM (
            SELECT student_id, 
                   MIN(academic_year_id) as min_year, 
                   MAX(academic_year_id) as max_year,
                   promotion_status as final_status
            FROM Fact_Student_Enrollment
            GROUP BY student_id
        )
    """)
    left_c, right_c, total_s = cur.fetchone()
    checks.append({
        "check_category": "Censoring Diagnostics",
        "check_name": "Left-Censored Cohort (Pre-2006 Enrollees)",
        "metric_value": f"Count={left_c:,} ({left_c/total_s*100:.2f}%)",
        "violations_count": 0,
        "status": "INFO (EXPECTED)",
        "details": "Students already active in Year 1 (2006/2007)"
    })
    checks.append({
        "check_category": "Censoring Diagnostics",
        "check_name": "Right-Censored Cohort (Post-2026 Continuing)",
        "metric_value": f"Count={right_c:,} ({right_c/total_s*100:.2f}%)",
        "violations_count": 0,
        "status": "INFO (EXPECTED)",
        "details": "Students active in Year 20 (2025/2026) continuing education beyond study window"
    })

    conn.close()
    return checks

if __name__ == "__main__":
    db = Path(__file__).resolve().parents[2] / "database/educational_system.db"
    res = validate_temporal_consistency(db)
    df = pd.DataFrame(res)
    out_csv = Path(__file__).resolve().parents[2] / "data/validation/tables/temporal_validation.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Temporal consistency validation completed. Saved to {out_csv}")
    print(df.to_string(index=False))
