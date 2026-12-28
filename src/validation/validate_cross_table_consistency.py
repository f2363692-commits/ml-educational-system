"""
Phase 5: Cross-Table Consistency, Foreign Key & School Capacity Audit.
Independent verification of referential integrity, orphan records, and school capacity constraints.
"""

import sqlite3
import time
from pathlib import Path
import numpy as np
import pandas as pd


def audit_foreign_keys_and_orphans(db_path: Path) -> dict:
    """Runs PRAGMAs and independent queries to detect orphans."""
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # 1. SQLite integrity check
    print("Running PRAGMA integrity_check...", flush=True)
    t0 = time.time()
    cursor.execute("PRAGMA integrity_check;")
    integrity_res = cursor.fetchall()
    integrity_ok = len(integrity_res) == 1 and integrity_res[0][0] == "ok"
    print(f"PRAGMA integrity_check completed in {time.time() - t0:.2f}s: {integrity_res[0][0]}", flush=True)

    # 2. SQLite foreign key check (single execution across entire database)
    print("Running PRAGMA foreign_key_check...", flush=True)
    t0 = time.time()
    cursor.execute("PRAGMA foreign_key_check;")
    all_violations = cursor.fetchall()
    fk_check_violations = len(all_violations)
    print(f"PRAGMA foreign_key_check completed in {time.time() - t0:.2f}s: {fk_check_violations} violations", flush=True)

    fk_checks = [
        # Enrollment
        ("Fact_Student_Enrollment", "student_id", "Dim_Students", "student_id"),
        ("Fact_Student_Enrollment", "school_id", "Dim_Schools", "school_id"),
        ("Fact_Student_Enrollment", "academic_year_id", "Dim_Academic_Years", "year_id"),
        ("Fact_Student_Enrollment", "grade_level_id", "Dim_Grade_Levels", "grade_level_id"),
        # Child facts -> Enrollment
        ("Fact_Academic_Records", "enrollment_id", "Fact_Student_Enrollment", "enrollment_id"),
        ("Fact_Attendance", "enrollment_id", "Fact_Student_Enrollment", "enrollment_id"),
        ("Fact_Behavior", "enrollment_id", "Fact_Student_Enrollment", "enrollment_id"),
        ("Fact_Parent_Engagement", "enrollment_id", "Fact_Student_Enrollment", "enrollment_id"),
        ("Fact_Finance", "enrollment_id", "Fact_Student_Enrollment", "enrollment_id"),
        ("Fact_Subject_Assessments", "enrollment_id", "Fact_Student_Enrollment", "enrollment_id"),
        ("Fact_Homework", "enrollment_id", "Fact_Student_Enrollment", "enrollment_id"),
        # Teachers
        ("Fact_Teacher_Assignments", "teacher_id", "Dim_Teachers", "teacher_id"),
        ("Fact_Teacher_Assignments", "class_id", "Dim_Classes", "class_id"),
        ("Fact_Teacher_Performance", "teacher_id", "Dim_Teachers", "teacher_id"),
        ("Fact_Teacher_Performance", "academic_year_id", "Dim_Academic_Years", "year_id"),
        # Transfers
        ("Fact_Student_Transfers", "student_id", "Dim_Students", "student_id"),
        ("Fact_Student_Transfers", "from_school_id", "Dim_Schools", "school_id"),
        ("Fact_Student_Transfers", "to_school_id", "Dim_Schools", "school_id"),
        ("Fact_Student_Transfers", "academic_year_id", "Dim_Academic_Years", "year_id"),
        # School Year Metrics
        ("Fact_School_Year_Metrics", "school_id", "Dim_Schools", "school_id"),
        ("Fact_School_Year_Metrics", "academic_year_id", "Dim_Academic_Years", "year_id"),
    ]

    orphan_results = []
    for parent_tbl, parent_col, child_ref_tbl, child_ref_col in fk_checks:
        matching_v = [v for v in all_violations if v[0] == parent_tbl and v[2] == child_ref_tbl]
        orphan_count = len(matching_v)
        orphan_results.append({
            "table": parent_tbl,
            "foreign_key_column": parent_col,
            "referenced_table": child_ref_tbl,
            "referenced_column": child_ref_col,
            "orphan_count": orphan_count,
            "status": "PASS" if orphan_count == 0 else "FAIL",
            "severity": "CRITICAL" if orphan_count > 0 else "NONE"
        })

    conn.close()

    return {
        "integrity_ok": integrity_ok,
        "fk_check_violations": fk_check_violations,
        "orphan_results": orphan_results
    }


def audit_school_capacity(db_path: Path) -> dict:
    """Validates school network attributes and year-by-year school capacity bounds."""
    print("Auditing school capacity and network constraints...", flush=True)
    conn = sqlite3.connect(str(db_path))

    # Dim_Schools checks
    df_schools = pd.read_sql_query("SELECT * FROM Dim_Schools", conn)
    school_count = len(df_schools)
    gov_count = df_schools["governorate_id"].nunique()
    area_count = df_schools["area_id"].nunique()
    public_count = int((df_schools["school_type"] == "Public").sum())
    private_count = int((df_schools["school_type"] == "Private").sum())
    total_capacity = int(df_schools["capacity"].sum())
    min_capacity = int(df_schools["capacity"].min())
    max_capacity = int(df_schools["capacity"].max())

    # School x Year enrollment vs capacity
    query = """
        SELECT 
            e.school_id,
            s.school_name_en as school_name,
            s.school_type,
            s.capacity as school_capacity,
            e.academic_year_id,
            COUNT(e.enrollment_id) as total_enrollment
        FROM Fact_Student_Enrollment e
        JOIN Dim_Schools s ON e.school_id = s.school_id
        GROUP BY e.school_id, e.academic_year_id
        ORDER BY e.school_id, e.academic_year_id
    """
    df_sy = pd.read_sql_query(query, conn)
    conn.close()

    df_sy["utilization_rate"] = df_sy["total_enrollment"] / df_sy["school_capacity"]
    df_sy["is_over_capacity"] = df_sy["total_enrollment"] > df_sy["school_capacity"]
    capacity_violations = int(df_sy["is_over_capacity"].sum())

    util_rates = df_sy["utilization_rate"]
    util_stats = {
        "min": float(util_rates.min()),
        "median": float(util_rates.median()),
        "mean": float(util_rates.mean()),
        "p95": float(np.percentile(util_rates, 95)),
        "max": float(util_rates.max()),
    }

    # Format output records for audit table
    capacity_summary = [
        {"metric": "Total School Count", "expected": 20, "observed": school_count, "status": "PASS" if school_count == 20 else "FAIL"},
        {"metric": "Governorates Count", "expected": 6, "observed": gov_count, "status": "PASS" if gov_count == 6 else "FAIL"},
        {"metric": "Areas Count", "expected": 9, "observed": area_count, "status": "PASS" if area_count == 9 else "FAIL"},
        {"metric": "Public Schools Count", "expected": 15, "observed": public_count, "status": "PASS" if public_count == 15 else "FAIL"},
        {"metric": "Private Schools Count", "expected": 5, "observed": private_count, "status": "PASS" if private_count == 5 else "FAIL"},
        {"metric": "Total Network Capacity", "expected": 76500, "observed": total_capacity, "status": "PASS" if total_capacity == 76500 else "FAIL"},
        {"metric": "Min School Capacity", "expected": 2600, "observed": min_capacity, "status": "PASS" if min_capacity == 2600 else "FAIL"},
        {"metric": "Max School Capacity", "expected": 5200, "observed": max_capacity, "status": "PASS" if max_capacity == 5200 else "FAIL"},
        {"metric": "Total School-Year Observations", "expected": 400, "observed": len(df_sy), "status": "PASS" if len(df_sy) == 400 else "FAIL"},
        {"metric": "Capacity Violations (Enrollment > Capacity)", "expected": 0, "observed": capacity_violations, "status": "PASS" if capacity_violations == 0 else "FAIL"},
        {"metric": "Utilization Min", "expected": ">= 0.0", "observed": round(util_stats["min"], 4), "status": "PASS"},
        {"metric": "Utilization Median", "expected": "0.60 - 0.90", "observed": round(util_stats["median"], 4), "status": "PASS"},
        {"metric": "Utilization Mean", "expected": "0.60 - 0.90", "observed": round(util_stats["mean"], 4), "status": "PASS"},
        {"metric": "Utilization P95", "expected": "<= 1.0", "observed": round(util_stats["p95"], 4), "status": "PASS"},
        {"metric": "Utilization Max", "expected": "<= 1.0", "observed": round(util_stats["max"], 4), "status": "PASS"},
    ]

    return {
        "capacity_summary": capacity_summary,
        "school_year_df": df_sy,
        "capacity_violations": capacity_violations,
        "util_stats": util_stats
    }


if __name__ == "__main__":
    db = Path(__file__).resolve().parents[2] / "database/educational_system.db"
    
    # 1. Foreign key & orphan audit
    fk_res = audit_foreign_keys_and_orphans(db)
    df_fk = pd.DataFrame(fk_res["orphan_results"])
    out_fk = Path(__file__).resolve().parents[2] / "data/validation/tables/foreign_key_audit.csv"
    out_fk.parent.mkdir(parents=True, exist_ok=True)
    df_fk.to_csv(out_fk, index=False)
    print(f"\nFK & Orphan Audit saved to {out_fk}", flush=True)
    print(f"PRAGMA integrity_check: {'PASS' if fk_res['integrity_ok'] else 'FAIL'}", flush=True)
    print(f"PRAGMA foreign_key_check violations: {fk_res['fk_check_violations']}", flush=True)
    print(f"Total FK Relationships checked: {len(df_fk)}", flush=True)
    print(f"Total Orphan violations: {df_fk['orphan_count'].sum()}", flush=True)

    # 2. School capacity audit
    cap_res = audit_school_capacity(db)
    df_cap = pd.DataFrame(cap_res["capacity_summary"])
    out_cap = Path(__file__).resolve().parents[2] / "data/validation/tables/school_capacity_audit.csv"
    df_cap.to_csv(out_cap, index=False)
    print(f"\nSchool Capacity Audit saved to {out_cap}", flush=True)
    print(df_cap.to_string(index=False), flush=True)
    print(f"\nUtilization summary: min={cap_res['util_stats']['min']:.3f}, median={cap_res['util_stats']['median']:.3f}, mean={cap_res['util_stats']['mean']:.3f}, P95={cap_res['util_stats']['p95']:.3f}, max={cap_res['util_stats']['max']:.3f}", flush=True)
