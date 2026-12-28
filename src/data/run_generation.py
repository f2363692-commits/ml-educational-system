"""Master Synthetic Educational Data Generation Pipeline.
Coordinates modular generation of all dimensions, longitudinal student progression,
instructional assignments, behavioral logs, academic outcomes, and macro metrics.
Supports both Pilot (10,000 students) and Full Production Scale (200,000 students).
"""
import gc
import json
import sqlite3
import sys
import time
import pandas as pd
from pathlib import Path
from typing import Dict, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config.synthetic_generation_config import seeds, scale
from src.data.generation_utils import (
    save_dataframe_to_parquet,
    insert_dataframe_to_sqlite,
    audit_dataframe_leakage,
    get_peak_memory_mb,
)
from src.data.generate_dimensions import generate_all_dimensions
from src.data.generate_teachers import generate_teachers
from src.data.generate_students import generate_students
from src.data.generate_enrollments import generate_classes, simulate_longitudinal_enrollments
from src.data.generate_academics import (
    generate_academics,
    generate_and_stream_academics_homework,
    derive_at_risk_from_persisted_outcomes,
)
from src.data.generate_attendance import generate_attendance
from src.data.generate_homework import generate_homework
from src.data.generate_behavior import generate_behavior
from src.data.generate_parent_engagement import generate_parent_engagement
from src.data.generate_finance import generate_finance
from src.data.derive_teacher_performance import generate_teacher_assignments, derive_teacher_performance
from src.data.derive_school_metrics import derive_school_year_metrics

def run_synthetic_generation(
    num_students: int = 200_000,
    output_dir: Path = None,
    db_path: Path = None,
    schema_path: Path = None,
    is_pilot: bool = False
) -> Dict[str, Any]:
    """Execute complete end-to-end data generation pipeline."""
    start_time = time.time()
    
    root_dir = Path(__file__).resolve().parent.parent.parent
    base_output = output_dir or (root_dir / "data" / ("pilot" if is_pilot else "raw"))
    target_db = db_path or (root_dir / "database" / ("educational_system_pilot.db" if is_pilot else "educational_system.db"))
    schema_file = schema_path or (root_dir / "database" / "schema.sql")
    
    dim_dir = base_output / "dimensions"
    fact_dir = base_output / "facts"
    meta_dir = base_output / "metadata"
    rep_dir = base_output / "reports"
    
    for d in [dim_dir, fact_dir, meta_dir, rep_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    print("=" * 70)
    print(f"STARTING SYNTHETIC DATA GENERATION ENGINE ({'PILOT' if is_pilot else 'FULL PRODUCTION'})")
    print(f"Target Unique Students: {num_students:,}")
    print(f"Target Output Directory: {base_output}")
    print(f"Target SQLite Database:  {target_db}")
    print("=" * 70)
    
    # 1. Initialize SQLite Database Schema
    if target_db.exists():
        target_db.unlink()
    with open(schema_file, "r", encoding="utf-8") as f:
        schema_ddl = f.read()
    with sqlite3.connect(str(target_db)) as conn:
        conn.executescript(schema_ddl)
    print("[STEP 0] SQLite schema initialized.")
    
    table_sizes: Dict[str, int] = {}
    table_row_counts: Dict[str, int] = {}
    leakage_violations = []
    
    def process_and_save(table_name: str, df: pd.DataFrame, is_dimension: bool = True):
        # 1. Leakage audit
        leaks = audit_dataframe_leakage(df, table_name)
        if leaks:
            leakage_violations.extend(leaks)
            raise ValueError(f"CRITICAL LEAKAGE DETECTED in {table_name}: {leaks}")
            
        # 2. Save Parquet
        sub_dir = dim_dir if is_dimension else fact_dir
        p_path = sub_dir / f"{table_name.lower()}.parquet"
        file_size = save_dataframe_to_parquet(df, p_path)
        table_sizes[table_name] = file_size
        
        # 3. Stream to SQLite
        insert_dataframe_to_sqlite(df, table_name, target_db)
        table_row_counts[table_name] = len(df)
        print(f"  -> [{table_name:<26}] {len(df):>9,} rows | {file_size / 1024:>7.1f} KB Parquet")

    # Step 1: Foundational Dimensions
    print("\n--- Generating Foundational Dimensions ---")
    dimensions = generate_all_dimensions()
    for name, df in dimensions.items():
        process_and_save(name, df, is_dimension=True)
        
    # Step 2: Teachers
    print("\n--- Generating Teachers & Classes ---")
    num_teachers = 400 if is_pilot else 3000
    df_teachers, latent_teacher_effects = generate_teachers(num_teachers=num_teachers, seed=seeds.teacher_seed)
    process_and_save("Dim_Teachers", df_teachers, is_dimension=True)
    
    df_classes = generate_classes(dimensions["Dim_Schools"], num_years=20, is_pilot=is_pilot)
    process_and_save("Dim_Classes", df_classes, is_dimension=True)
    
    # Step 3: Students
    print("\n--- Generating Students & Longitudinal Cohorts ---")
    df_students, student_latent_traits = generate_students(
        num_unique_students=num_students,
        df_schools=dimensions["Dim_Schools"],
        seed=seeds.student_seed
    )
    process_and_save("Dim_Students", df_students, is_dimension=True)
    
    # Step 4: Longitudinal Enrollments & Transfers
    df_enrollment, df_transfers, cohort_tracking = simulate_longitudinal_enrollments(
        df_students=df_students,
        student_latent_traits=student_latent_traits,
        df_schools=dimensions["Dim_Schools"],
        df_classes=df_classes,
        seed=seeds.enrollment_seed
    )
    process_and_save("Fact_Student_Enrollment", df_enrollment, is_dimension=False)
    process_and_save("Fact_Student_Transfers", df_transfers, is_dimension=False)
    
    # Step 5: Teacher Assignments
    print("\n--- Generating Teacher Assignments ---")
    df_assignments = generate_teacher_assignments(
        df_teachers=df_teachers,
        df_schools=dimensions["Dim_Schools"],
        df_classes=df_classes,
        df_subjects=dimensions["Dim_Subjects"],
        seed=seeds.teacher_seed
    )
    process_and_save("Fact_Teacher_Assignments", df_assignments, is_dimension=False)
    
    # Step 6 & 7: Academic Assessments, Homework & Records
    print("\n--- Generating Academic Assessments, Homework & Records ---")
    school_year_hw_rates = None
    if not is_pilot:
        # Memory-safe streaming mode for full production scale (16M+ rows)
        (
            assess_size, 
            hw_size, 
            df_academic_records, 
            at_risk_audit, 
            school_year_hw_rates,
            num_assess,
            num_hw
        ) = generate_and_stream_academics_homework(
            df_enrollment=df_enrollment,
            df_bridge=dimensions["Bridge_Grade_Subjects"],
            df_subjects=dimensions["Dim_Subjects"],
            df_schools=dimensions["Dim_Schools"],
            cohort_tracking=cohort_tracking,
            fact_dir=fact_dir,
            target_db=target_db,
            seed_academic=seeds.academic_seed,
            seed_homework=seeds.homework_seed,
            audit_output_path=meta_dir / "at_risk_conditions_audit.json",
            chunk_size=50_000,
        )
        table_sizes["Fact_Subject_Assessments"] = assess_size
        table_sizes["Fact_Homework"] = hw_size
        table_row_counts["Fact_Subject_Assessments"] = num_assess
        table_row_counts["Fact_Homework"] = num_hw
        df_homework = None
    else:
        # In-memory generation for pilot
        df_assessments, df_academic_records, at_risk_audit = generate_academics(
            df_enrollment=df_enrollment,
            df_bridge=dimensions["Bridge_Grade_Subjects"],
            df_subjects=dimensions["Dim_Subjects"],
            df_schools=dimensions["Dim_Schools"],
            cohort_tracking=cohort_tracking,
            seed=seeds.academic_seed,
            audit_output_path=meta_dir / "at_risk_conditions_audit.json"
        )
        process_and_save("Fact_Subject_Assessments", df_assessments, is_dimension=False)
        
        df_homework = generate_homework(df_assessments, cohort_tracking, seed=seeds.homework_seed)
        process_and_save("Fact_Homework", df_homework, is_dimension=False)
        del df_assessments
        gc.collect()
    
    # Step 7: Attendance, Behavior, Parent Engagement, Finance
    print("\n--- Generating Behavioral, Operational & Financial Facts ---")
    df_attendance = generate_attendance(df_enrollment, cohort_tracking, seed=seeds.attendance_seed)
    process_and_save("Fact_Attendance", df_attendance, is_dimension=False)
    
    # Derive canonical At_Risk from persisted outcomes (Version 2 Contract)
    print("\n--- Finalizing Fact_Academic_Records with Canonical At_Risk Contract V2 ---")
    df_academic_records, at_risk_audit_v2 = derive_at_risk_from_persisted_outcomes(
        df_academic_records=df_academic_records,
        df_enrollment=df_enrollment,
        df_attendance=df_attendance,
        audit_output_path=meta_dir / "at_risk_conditions_audit_v2.json"
    )
    process_and_save("Fact_Academic_Records", df_academic_records, is_dimension=False)
    
    df_behavior = generate_behavior(df_enrollment, cohort_tracking, seed=seeds.behavior_seed)
    process_and_save("Fact_Behavior", df_behavior, is_dimension=False)
    del df_behavior
    gc.collect()
    
    df_parent = generate_parent_engagement(df_enrollment, cohort_tracking, seed=seeds.parent_seed)
    process_and_save("Fact_Parent_Engagement", df_parent, is_dimension=False)
    del df_parent
    gc.collect()
    
    df_finance, finance_audit = generate_finance(
        df_enrollment, 
        dimensions["Dim_Schools"], 
        cohort_tracking, 
        seed=seeds.finance_seed,
        audit_output_path=meta_dir / "finance_missingness_audit.json"
    )
    process_and_save("Fact_Finance", df_finance, is_dimension=False)
    del df_finance
    gc.collect()
    
    # Step 8: Derived Instructional & Macro Metrics
    print("\n--- Deriving Instructional & Macro School Metrics ---")
    df_teacher_perf = derive_teacher_performance(df_assignments, df_academic_records, df_enrollment, seed=seeds.teacher_seed)
    process_and_save("Fact_Teacher_Performance", df_teacher_perf, is_dimension=False)
    del df_teacher_perf, df_assignments
    gc.collect()
    
    df_school_metrics = derive_school_year_metrics(
        df_enrollment=df_enrollment,
        df_academic_records=df_academic_records,
        df_attendance=df_attendance,
        df_homework=df_homework,
        df_schools=dimensions["Dim_Schools"],
        num_years=20,
        school_year_hw_rates=school_year_hw_rates
    )
    process_and_save("Fact_School_Year_Metrics", df_school_metrics, is_dimension=False)
    
    # Capacity Audit
    caps = dimensions["Dim_Schools"].set_index("school_id")["capacity"].to_dict()
    counts_by_school_year = df_enrollment.groupby(["academic_year_id", "school_id"])["student_id"].count()
    annual_active = df_enrollment.groupby("academic_year_id")["student_id"].count()
    school_cap_violations = []
    for (yid, sid), count in counts_by_school_year.items():
        max_c = caps[sid]
        if count > max_c:
            school_cap_violations.append({
                "academic_year_id": int(yid),
                "school_id": int(sid),
                "enrolled": int(count),
                "capacity": int(max_c)
            })
            
    capacity_audit = {
        "total_network_capacity": int(dimensions["Dim_Schools"]["capacity"].sum()),
        "target_capacity": 76500,
        "capacity_matches_contract": bool(dimensions["Dim_Schools"]["capacity"].sum() == 76500),
        "min_school_capacity": int(dimensions["Dim_Schools"]["capacity"].min()),
        "max_school_capacity": int(dimensions["Dim_Schools"]["capacity"].max()),
        "max_annual_active_students": int(annual_active.max()),
        "max_annual_within_capacity": bool(annual_active.max() <= 76500),
        "annual_active_counts": {str(y): int(c) for y, c in annual_active.items()},
        "school_capacity_violations_count": len(school_cap_violations),
        "school_capacity_violations": school_cap_violations,
    }
    with open(meta_dir / "capacity_audit.json", "w", encoding="utf-8") as f:
        json.dump(capacity_audit, f, indent=2)
        
    with open(meta_dir / "table_row_counts.json", "w", encoding="utf-8") as f:
        json.dump(table_row_counts, f, indent=2)
        
    total_time = round(time.time() - start_time, 2)
    peak_ram = round(get_peak_memory_mb(), 1)
    sqlite_size = target_db.stat().st_size
    total_parquet_size = sum(table_sizes.values())
    
    print("=" * 70)
    print("GENERATION RUN COMPLETED SUCCESSFULLY!")
    print(f"Total Elapsed Time:    {total_time} seconds")
    print(f"Peak Working RAM:      {peak_ram} MB")
    print(f"Total Parquet Size:    {total_parquet_size / (1024 * 1024):.2f} MB")
    print(f"SQLite Database Size:  {sqlite_size / (1024 * 1024):.2f} MB")
    print("=" * 70)
    
    metadata = {
        "is_pilot": is_pilot,
        "num_unique_students": num_students,
        "total_enrollments": len(df_enrollment),
        "total_transfers": len(df_transfers),
        "elapsed_seconds": total_time,
        "peak_ram_mb": peak_ram,
        "parquet_size_bytes": total_parquet_size,
        "sqlite_size_bytes": sqlite_size,
        "table_row_counts": table_row_counts,
        "leakage_violations_count": len(leakage_violations),
    }
    
    with open(meta_dir / "generation_run_summary.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        
    return metadata

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run synthetic data generation pipeline")
    parser.add_argument("--pilot", action="store_true", help="Run in pilot mode (10,000 students)")
    parser.add_argument("--full", action="store_true", help="Run in full production mode (200,000 students)")
    args = parser.parse_args()
    
    if args.pilot:
        run_synthetic_generation(num_students=10_000, is_pilot=True)
    else:
        run_synthetic_generation(num_students=200_000, is_pilot=False)
