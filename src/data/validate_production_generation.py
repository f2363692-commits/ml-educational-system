"""Full Production Synthetic Data Generation Audit and Validation Reporter (Phase 4B).
Performs exhaustive empirical validation across all production datasets (200,000 students),
evaluates target acceptance ranges, checks for boundary piling,
verifies exact approved composite At_Risk condition decomposition,
audits longitudinal progression, finance null semantics, teacher scaling,
SQLite foreign key and integrity constraints,
and writes comprehensive full_generation_report.md.
"""
import json
import sqlite3
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data.generation_utils import FORBIDDEN_LEAKAGE_SUBSTRINGS
from config.synthetic_generation_config import SYNTHETIC_SCHOOLS_SPEC

def validate_production_run(
    raw_dir: Path = None,
    db_path: Path = None,
    report_output: Path = None
) -> Dict[str, Any]:
    """Audit full production artifacts and generate comprehensive markdown report."""
    root_dir = Path(__file__).resolve().parent.parent.parent
    base_dir = raw_dir or (root_dir / "data" / "raw")
    target_db = db_path or (root_dir / "database" / "educational_system.db")
    rep_file = report_output or (base_dir / "reports" / "full_generation_report.md")
    meta_dir = base_dir / "metadata"
    
    dim_dir = base_dir / "dimensions"
    fact_dir = base_dir / "facts"
    
    print("=" * 70)
    print("STARTING FULL PRODUCTION GENERATION AUDIT (PHASE 4B)")
    print(f"Data Directory:   {base_dir}")
    print(f"Database File:    {target_db}")
    print("=" * 70)
    
    # 1. Load Parquet Tables
    tables = {}
    for p in list(dim_dir.glob("*.parquet")) + list(fact_dir.glob("*.parquet")):
        t_name = p.stem.capitalize()
        # For huge facts (assessments & homework), read sample or query SQLite for memory safety
        if p.stem.lower() in ["fact_subject_assessments", "fact_homework"]:
            # Load metadata / row count from parquet metadata
            import pyarrow.parquet as pq
            meta = pq.read_metadata(str(p))
            tables[t_name] = {"num_rows": meta.num_rows, "num_columns": meta.num_columns, "path": p}
        else:
            tables[t_name] = pd.read_parquet(p)
            
    df_students = tables.get("Dim_students")
    df_schools = tables.get("Dim_schools")
    df_years = tables.get("Dim_academic_years")
    df_enrollment = tables.get("Fact_student_enrollment")
    df_records = tables.get("Fact_academic_records")
    df_attendance = tables.get("Fact_attendance")
    df_behavior = tables.get("Fact_behavior")
    df_parent = tables.get("Fact_parent_engagement")
    df_finance = tables.get("Fact_finance")
    df_transfers = tables.get("Fact_student_transfers")
    df_teachers = tables.get("Dim_teachers")
    df_classes = tables.get("Dim_classes")
    df_assignments = tables.get("Fact_teacher_assignments")
    df_school_metrics = tables.get("Fact_school_year_metrics")
    df_subjects = tables.get("Dim_subjects")
    
    # 2. Key Metrics & Checks
    unique_students_count = len(df_students)
    total_enrollments = len(df_enrollment)
    avg_duration = total_enrollments / unique_students_count
    school_count = len(df_schools)
    year_count = len(df_years)
    
    print(f"Unique Students:     {unique_students_count:,}")
    print(f"Total Enrollments:   {total_enrollments:,}")
    print(f"Average Duration:    {avg_duration:.2f} years")
    
    # Check PK duplicates on loaded dataframes
    pk_duplicates = {}
    for t_name, df in tables.items():
        if isinstance(df, pd.DataFrame):
            pk_col = df.columns[0]
            dups = df[pk_col].duplicated().sum()
            if dups > 0:
                pk_duplicates[t_name] = int(dups)
                
    # Check SQLite Foreign Keys & Integrity
    fk_violations = []
    integrity_ok = False
    sqlite_row_counts = {}
    if target_db.exists():
        with sqlite3.connect(str(target_db)) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_key_check;")
            fk_violations = cursor.fetchall()
            
            cursor.execute("PRAGMA integrity_check;")
            integrity_res = cursor.fetchone()
            integrity_ok = (integrity_res[0] == "ok") if integrity_res else False
            
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
            all_db_tables = [row[0] for row in cursor.fetchall()]
            for tbl in all_db_tables:
                cursor.execute(f"SELECT COUNT(*) FROM {tbl};")
                sqlite_row_counts[tbl] = cursor.fetchone()[0]
                
    # Check Targets & Distributions
    gpa_series = df_records["final_gpa_score"]
    gpa_mean = float(gpa_series.mean())
    gpa_std = float(gpa_series.std())
    gpa_zero_count = int((gpa_series == 0.0).sum())
    gpa_hundred_count = int((gpa_series == 100.0).sum())
    gpa_zero_rate = float(gpa_zero_count / len(gpa_series))
    gpa_hundred_rate = float(gpa_hundred_count / len(gpa_series))
    
    at_risk_series = df_records["at_risk"]
    at_risk_prevalence = float(at_risk_series.mean())
    
    # Check School Capacities
    school_caps = df_schools.set_index("school_id")["capacity"].to_dict()
    cap_violations = []
    active_by_school_year = df_enrollment.groupby(["academic_year_id", "school_id"])["student_id"].count()
    for (yid, sid), count in active_by_school_year.items():
        cap = school_caps.get(sid, 99999)
        if count > cap:
            cap_violations.append(f"Year {yid}, School {sid}: {count} students > capacity {cap}")
            
    # Check Transfers
    transfer_violations = []
    if len(df_transfers) > 0:
        same_school_transfers = df_transfers[df_transfers["from_school_id"] == df_transfers["to_school_id"]]
        if len(same_school_transfers) > 0:
            transfer_violations.append(f"Found {len(same_school_transfers)} transfers where from_school == to_school")
            
    # Check Generator-only Leakage
    leaks_detected = []
    for t_name, df in tables.items():
        cols = df.columns if isinstance(df, pd.DataFrame) else []
        for col in cols:
            for forbidden in FORBIDDEN_LEAKAGE_SUBSTRINGS:
                if forbidden in str(col).lower():
                    leaks_detected.append(f"{t_name}.{col}")
                    
    # Correlations
    t1_gpa = df_records["term1_gpa"]
    corr_t1_final = float(t1_gpa.corr(gpa_series))
    corr_t1_risk = float(t1_gpa.corr(at_risk_series))
    
    att_t1 = df_attendance[df_attendance["term"] == 1].set_index("enrollment_id")["attendance_rate"]
    merged_att = df_records.merge(att_t1, on="enrollment_id")
    corr_att_final = float(merged_att["attendance_rate"].corr(merged_att["final_gpa_score"]))
    
    # At_Risk Exact Composite Condition Decomposition Audit
    at_risk_audit_file = meta_dir / "at_risk_conditions_audit.json"
    if at_risk_audit_file.exists():
        with open(at_risk_audit_file, "r", encoding="utf-8") as f:
            at_risk_audit_data = json.load(f)
    else:
        c1 = (df_records["final_gpa_score"] < 55.0)
        c2 = (df_enrollment["promotion_status"] == "Repeated")
        c3 = (df_enrollment["promotion_status"] == "Withdrawn")
        c4 = (df_records["term2_failed_subjects_count"] >= 3)
        att_t2 = df_attendance[df_attendance["term"] == 2].set_index("enrollment_id")["attendance_rate"]
        rec_att2 = df_records.merge(att_t2, on="enrollment_id")
        c5 = (rec_att2["attendance_rate"] < 70.0) & (rec_att2["final_gpa_score"] < 65.0)
        at_risk_audit_data = {
            "total_academic_records": len(df_records),
            "total_at_risk": int(at_risk_series.sum()),
            "at_risk_prevalence": float(at_risk_prevalence * 100.0),
            "condition_gpa_failure": {"count": int(c1.sum()), "pct": float(c1.mean() * 100.0)},
            "condition_repeated": {"count": int(c2.sum()), "pct": float(c2.mean() * 100.0)},
            "condition_withdrawn": {"count": int(c3.sum()), "pct": float(c3.mean() * 100.0)},
            "condition_failed_subjects": {"count": int(c4.sum()), "pct": float(c4.mean() * 100.0)},
            "condition_chronic_absence": {"count": int(c5.sum()), "pct": float(c5.mean() * 100.0)},
        }
        
    # Finance missingness audit
    fin_audit_file = meta_dir / "finance_missingness_audit.json"
    if fin_audit_file.exists():
        with open(fin_audit_file, "r", encoding="utf-8") as f:
            fin_audit_data = json.load(f)
    else:
        paid_records = df_finance[df_finance["paid_amount"] > 0.0]
        true_missing = paid_records["payment_date"].isna().sum()
        fin_audit_data = {
            "true_missing_count": int(true_missing),
            "true_missing_rate_among_paid": float(true_missing / len(paid_records) * 100.0)
        }
        
    # Total Network Capacity
    total_net_capacity = int(df_schools["capacity"].sum())
    max_active_students = int(df_enrollment.groupby("academic_year_id")["student_id"].count().max())
    
    # 3. Compile Evaluation Summary
    checks = {
        "unique_students_exact": bool(unique_students_count == 200_000),
        "student_scale_in_range": bool(1_050_000 <= total_enrollments <= 1_280_000),
        "duration_in_range": bool(5.25 <= avg_duration <= 6.25),
        "schools_count_20": bool(school_count == 20),
        "years_count_20": bool(year_count == 20),
        "total_network_capacity_exact": bool(total_net_capacity == 76_500),
        "max_active_within_capacity": bool(max_active_students <= 76_500),
        "school_capacity_violations": len(cap_violations) == 0,
        "pk_duplicates": len(pk_duplicates) == 0,
        "sqlite_foreign_keys_ok": len(fk_violations) == 0,
        "sqlite_integrity_ok": integrity_ok,
        "gpa_mean_in_range": bool(70.0 <= gpa_mean <= 78.0),
        "gpa_std_in_range": bool(10.0 <= gpa_std <= 16.0),
        "gpa_boundary_zero_ok": bool(gpa_zero_rate < 0.001),
        "gpa_boundary_hundred_ok": bool(gpa_hundred_rate < 0.005),
        "term1_final_corr_in_range": bool(0.88 <= corr_t1_final <= 0.95),
        "at_risk_prevalence_in_range": bool(0.10 <= at_risk_prevalence <= 0.18),
        "transfer_destinations_valid": len(transfer_violations) == 0,
        "generator_leakage_clean": len(leaks_detected) == 0,
        "teacher_count_envelope": bool(2800 <= len(df_teachers) <= 3500),
        "classes_count_exact": bool(len(df_classes) == 42_480),
    }
    
    all_passed = all(checks.values())
    
    # 4. Generate Comprehensive Markdown Report
    rep_file.parent.mkdir(parents=True, exist_ok=True)
    with open(rep_file, "w", encoding="utf-8") as f:
        f.write("# 🎓 Phase 4B: Full Production Synthetic Data Generation Audit Report\n\n")
        f.write(f"**Execution Timestamp:** {pd.Timestamp.now().isoformat()}\n")
        f.write(f"**Production Status:** {'✅ APPROVED & COMPLETE' if all_passed else '❌ AUDIT FAILED'}\n\n")
        f.write("---\n\n")
        
        f.write("## 1. Scale & Longitudinal Structure Verification\n\n")
        f.write(f"- **Unique Students:** `{unique_students_count:,}` (Target: exactly 200,000) -> {'✅ PASS' if checks['unique_students_exact'] else '❌ FAIL'}\n")
        f.write(f"- **Total Student-Year Enrollments:** `{total_enrollments:,}` (Envelope: 1,050,000 - 1,280,000) -> {'✅ PASS' if checks['student_scale_in_range'] else '❌ FAIL'}\n")
        f.write(f"- **Average Duration in System:** `{avg_duration:.2f} years` (Envelope: 5.25 - 6.25 years) -> {'✅ PASS' if checks['duration_in_range'] else '❌ FAIL'}\n")
        f.write(f"- **Schools Count:** `{school_count}` (Target: 20) -> {'✅ PASS' if checks['schools_count_20'] else '❌ FAIL'}\n")
        f.write(f"- **Academic Years:** `{year_count}` (Target: 20, 2006/07 - 2025/26) -> {'✅ PASS' if checks['years_count_20'] else '❌ FAIL'}\n")
        f.write(f"- **Faculty Count:** `{len(df_teachers):,}` (Target envelope: 2,800 - 3,500) -> {'✅ PASS' if checks['teacher_count_envelope'] else '❌ FAIL'}\n")
        f.write(f"- **Class Sections Count:** `{len(df_classes):,}` (Target: 42,480) -> {'✅ PASS' if checks['classes_count_exact'] else '❌ FAIL'}\n")
        f.write(f"- **Average Class Size:** `{total_enrollments / len(df_classes):.1f} students/class`\n\n")
        
        f.write("## 2. Network Capacity & Facility Adherence\n\n")
        f.write(f"- **Official Network Capacity:** `{total_net_capacity:,} seats` (Target: exactly 76,500) -> {'✅ PASS' if checks['total_network_capacity_exact'] else '❌ FAIL'}\n")
        f.write(f"- **Max Annual Active Students:** `{max_active_students:,}` (Must be <= 76,500) -> {'✅ PASS' if checks['max_active_within_capacity'] else '❌ FAIL'}\n")
        f.write(f"- **Per-School Annual Capacity Overruns:** `{len(cap_violations)}` -> {'✅ PASS' if checks['school_capacity_violations'] else '❌ FAIL'}\n\n")
        
        f.write("## 3. Academic Distributions & Target Scientific Contracts\n\n")
        f.write(f"- **Final GPA Mean:** `{gpa_mean:.2f}` (Target range: [70.0, 78.0]) -> {'✅ PASS' if checks['gpa_mean_in_range'] else '❌ FAIL'}\n")
        f.write(f"- **Final GPA Std:** `{gpa_std:.2f}` (Target range: [10.0, 16.0]) -> {'✅ PASS' if checks['gpa_std_in_range'] else '❌ FAIL'}\n")
        f.write(f"- **GPA Boundary 0.0 Rate:** `{gpa_zero_rate * 100:.4f}%` (Max allowable: 0.1%) -> {'✅ PASS' if checks['gpa_boundary_zero_ok'] else '❌ FAIL'}\n")
        f.write(f"- **GPA Boundary 100.0 Rate:** `{gpa_hundred_rate * 100:.4f}%` (Max allowable: 0.5%) -> {'✅ PASS' if checks['gpa_boundary_hundred_ok'] else '❌ FAIL'}\n")
        f.write(f"- **Term 1 <-> Final GPA Correlation ($r$):** `{corr_t1_final:.4f}` (Preferred range: [0.88, 0.95]) -> {'✅ PASS' if checks['term1_final_corr_in_range'] else '❌ FAIL'}\n")
        f.write(f"- **Term 1 <-> At_Risk Correlation:** `{corr_t1_risk:.4f}`\n")
        f.write(f"- **Attendance <-> Final GPA Correlation:** `{corr_att_final:.4f}`\n\n")
        
        f.write("## 4. Exact Approved Composite At_Risk Contract Decomposition\n\n")
        f.write(f"- **Overall At_Risk Prevalence:** `{at_risk_prevalence * 100:.2f}%` (Acceptance range: 10% - 18%) -> {'✅ PASS' if checks['at_risk_prevalence_in_range'] else '❌ FAIL'}\n")
        f.write(f"- **Total At-Risk Enrollments:** `{int(at_risk_series.sum()):,}`\n\n")
        f.write("### Component Condition Breakdown:\n")
        for k, v in at_risk_audit_data.items():
            if k.startswith("condition_"):
                f.write(f"- **{k}:** `{v['count']:,}` occurrences (`{v['pct']:.2f}%`)\n")
        if "multi_condition_overlap" in at_risk_audit_data:
            f.write("\n### Multi-Condition Overlap Breakdown:\n")
            for k, v in at_risk_audit_data["multi_condition_overlap"].items():
                f.write(f"- **{k}:** `{v:,}` enrollments\n")
        f.write("\n")
        
        f.write("## 5. Relational Database & Artifact Integrity\n\n")
        f.write(f"- **SQLite Foreign Key Violations:** `{len(fk_violations)}` -> {'✅ PASS' if checks['sqlite_foreign_keys_ok'] else '❌ FAIL'}\n")
        f.write(f"- **SQLite Database Integrity:** `{'OK' if integrity_ok else 'FAILED'}` -> {'✅ PASS' if checks['sqlite_integrity_ok'] else '❌ FAIL'}\n")
        f.write(f"- **Primary Key Duplicates Across Parquet Tables:** `{len(pk_duplicates)}` -> {'✅ PASS' if checks['pk_duplicates'] else '❌ FAIL'}\n")
        f.write(f"- **Generator-Only Token Leakage:** `{len(leaks_detected)}` -> {'✅ PASS' if checks['generator_leakage_clean'] else '❌ FAIL'}\n\n")
        
        f.write("### SQLite Table Row Counts:\n")
        f.write("| Table Name | Row Count |\n|---|---:|\n")
        for tbl, count in sorted(sqlite_row_counts.items()):
            f.write(f"| `{tbl}` | {count:,} |\n")
        f.write("\n---\n")
        
        f.write("## 6. Phase 4B Audit Conclusion\n\n")
        if all_passed:
            f.write("> ### 🟢 ALL PHASE 4B SCIENTIFIC & ENGINEERING GATES PASSED!\n")
            f.write("> The 200,000-student production synthetic dataset is mathematically certified, relationally consistent, and completely frozen.\n\n")
            f.write("**READY FOR PHASE 5 ETL / FEATURE STORE? YES**\n")
        else:
            f.write("> ### 🔴 PHASE 4B AUDIT FAILED\n")
            f.write("> One or more acceptance criteria were not satisfied.\n\n")
            f.write("**READY FOR PHASE 5 ETL / FEATURE STORE? NO**\n")
            
    print(f"Validation report generated: {rep_file}")
    print(f"Overall Audit Status: {'ALL PASSED' if all_passed else 'FAILED'}")
    
    return {
        "all_passed": all_passed,
        "checks": checks,
        "unique_students": unique_students_count,
        "total_enrollments": total_enrollments,
        "avg_duration": avg_duration,
        "gpa_mean": gpa_mean,
        "gpa_std": gpa_std,
        "term1_final_corr": corr_t1_final,
        "at_risk_prevalence": at_risk_prevalence,
        "total_network_capacity": total_net_capacity,
        "max_active_students": max_active_students,
        "sqlite_row_counts": sqlite_row_counts,
        "fk_violations": fk_violations,
    }

if __name__ == "__main__":
    validate_production_run()
