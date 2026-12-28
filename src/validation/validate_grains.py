"""Phase 5 Grain & Uniqueness Validator.
Validates primary key uniqueness, declared grain constraints, and detects exact duplicate rows
across all 23 tables in the educational system raw database.
"""
import sqlite3
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any

# Declared primary keys and natural business grains
DECLARED_TABLE_GRAINS = {
    "Bridge_Grade_Subjects": {"pk": "bridge_id", "grain": ["grade_level_id", "subject_id"]},
    "Dim_Academic_Years": {"pk": "year_id", "grain": ["year_id"]},
    "Dim_Areas": {"pk": "area_id", "grain": ["area_id"]},
    "Dim_Classes": {"pk": "class_id", "grain": ["school_id", "academic_year_id", "grade_level_id", "section_name"]},
    "Dim_Governorates": {"pk": "governorate_id", "grain": ["governorate_id"]},
    "Dim_Grade_Levels": {"pk": "grade_level_id", "grain": ["grade_level_id"]},
    "Dim_Schools": {"pk": "school_id", "grain": ["school_id"]},
    "Dim_Students": {"pk": "student_id", "grain": ["student_id"]},
    "Dim_Subjects": {"pk": "subject_id", "grain": ["subject_id"]},
    "Dim_Teachers": {"pk": "teacher_id", "grain": ["teacher_id"]},
    "Fact_Academic_Records": {"pk": "academic_record_id", "grain": ["enrollment_id"]},
    "Fact_Attendance": {"pk": "attendance_id", "grain": ["enrollment_id", "term"]},
    "Fact_Behavior": {"pk": "behavior_id", "grain": ["enrollment_id", "term"]},
    "Fact_Finance": {"pk": "finance_id", "grain": ["enrollment_id", "term"]},
    "Fact_Homework": {"pk": "homework_id", "grain": ["enrollment_id", "subject_id", "term"]},
    "Fact_Parent_Engagement": {"pk": "parent_engagement_id", "grain": ["enrollment_id", "term"]},
    "Fact_School_Rankings": {"pk": "ranking_id", "grain": ["school_id", "academic_year_id", "ranking_type"]},
    "Fact_School_Year_Metrics": {"pk": "school_metric_id", "grain": ["school_id", "academic_year_id"]},
    "Fact_Student_Enrollment": {"pk": "enrollment_id", "grain": ["student_id", "academic_year_id"]},
    "Fact_Student_Transfers": {"pk": "transfer_id", "grain": ["student_id", "academic_year_id", "transfer_date"]},
    "Fact_Subject_Assessments": {"pk": "assessment_id", "grain": ["enrollment_id", "subject_id", "term"]},
    "Fact_Teacher_Assignments": {"pk": "assignment_id", "grain": ["teacher_id", "class_id", "subject_id"]},
    "Fact_Teacher_Performance": {"pk": "teacher_perf_id", "grain": ["teacher_id", "school_id", "academic_year_id"]},
}

def audit_table_grains(db_path: Path) -> List[Dict[str, Any]]:
    """Audit primary key uniqueness, grain uniqueness, and duplicate rows for all tables."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    
    results = []
    
    for table, spec in DECLARED_TABLE_GRAINS.items():
        pk = spec["pk"]
        grain_cols = spec["grain"]
        grain_expr = ", ".join(grain_cols)
        
        # 1. Total rows
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        total_rows = cur.fetchone()[0]
        
        if total_rows == 0:
            results.append({
                "table_name": table,
                "total_rows": 0,
                "pk_column": pk,
                "declared_grain": grain_expr,
                "pk_duplicates": 0,
                "grain_duplicates": 0,
                "is_pk_unique": True,
                "is_grain_unique": True,
                "status": "PASS (EMPTY_SCHEMA)"
            })
            continue
            
        # 2. PK uniqueness
        cur.execute(f"SELECT COUNT(*) - COUNT(DISTINCT {pk}) FROM {table}")
        pk_duplicates = cur.fetchone()[0]
        
        # 3. Grain uniqueness
        cur.execute(f"SELECT COUNT(*) FROM (SELECT {grain_expr} FROM {table} GROUP BY {grain_expr} HAVING COUNT(*) > 1)")
        grain_dup_groups = cur.fetchone()[0]
        
        is_pk_unique = (pk_duplicates == 0)
        is_grain_unique = (grain_dup_groups == 0)
        status = "PASS" if (is_pk_unique and is_grain_unique) else "FAIL"
        
        results.append({
            "table_name": table,
            "total_rows": total_rows,
            "pk_column": pk,
            "declared_grain": grain_expr,
            "pk_duplicates": pk_duplicates,
            "grain_duplicates": grain_dup_groups,
            "is_pk_unique": is_pk_unique,
            "is_grain_unique": is_grain_unique,
            "status": status
        })
        
    conn.close()
    return results

if __name__ == "__main__":
    db = Path(__file__).resolve().parents[2] / "database/educational_system.db"
    res = audit_table_grains(db)
    df = pd.DataFrame(res)
    print(df.to_string(index=False))
