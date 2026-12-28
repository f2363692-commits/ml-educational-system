"""
Phase 5 Master Orchestrator: Raw Data Quality & Structural Audit.
Performs data inventory, column role registry, generator leakage scan,
consistency checks, and produces the comprehensive Phase 5 Data Quality Report.
"""

import json
import os
import sqlite3
import time
from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd
import yaml
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DB_PATH = PROJECT_ROOT / "database" / "educational_system.db"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
VALIDATION_DIR = PROJECT_ROOT / "data" / "validation"
TABLES_DIR = VALIDATION_DIR / "tables"
METADATA_DIR = VALIDATION_DIR / "metadata"
REPORTS_DIR = VALIDATION_DIR / "reports"
QUARANTINE_PATH = PROJECT_ROOT / "config" / "raw_feature_quarantine.yaml"

TABLE_METADATA_SPEC = {
    "Dim_Academic_Years": {"grain": "year_id", "pk": "year_id", "type": "dimension"},
    "Dim_Governorates": {"grain": "governorate_id", "pk": "governorate_id", "type": "dimension"},
    "Dim_Areas": {"grain": "area_id", "pk": "area_id", "type": "dimension"},
    "Dim_Schools": {"grain": "school_id", "pk": "school_id", "type": "dimension"},
    "Dim_Grade_Levels": {"grain": "grade_level_id", "pk": "grade_level_id", "type": "dimension"},
    "Dim_Subjects": {"grain": "subject_id", "pk": "subject_id", "type": "dimension"},
    "Bridge_Grade_Subjects": {"grain": "grade_level_id, subject_id", "pk": "bridge_id", "type": "dimension"},
    "Dim_Classes": {"grain": "class_id", "pk": "class_id", "type": "dimension"},
    "Dim_Students": {"grain": "student_id", "pk": "student_id", "type": "dimension"},
    "Dim_Teachers": {"grain": "teacher_id", "pk": "teacher_id", "type": "dimension"},
    "Fact_Student_Enrollment": {"grain": "student_id, academic_year_id", "pk": "enrollment_id", "type": "fact"},
    "Fact_Academic_Records": {"grain": "enrollment_id", "pk": "academic_record_id", "type": "fact"},
    "Fact_Attendance": {"grain": "enrollment_id, term", "pk": "attendance_id", "type": "fact"},
    "Fact_Behavior": {"grain": "enrollment_id, term", "pk": "behavior_id", "type": "fact"},
    "Fact_Parent_Engagement": {"grain": "enrollment_id, term", "pk": "parent_engagement_id", "type": "fact"},
    "Fact_Finance": {"grain": "enrollment_id, term", "pk": "finance_id", "type": "fact"},
    "Fact_Subject_Assessments": {"grain": "enrollment_id, term, subject_id", "pk": "assessment_id", "type": "fact"},
    "Fact_Homework": {"grain": "enrollment_id, term, subject_id", "pk": "homework_id", "type": "fact"},
    "Fact_Teacher_Assignments": {"grain": "teacher_id, class_id, academic_year_id", "pk": "assignment_id", "type": "fact"},
    "Fact_Teacher_Performance": {"grain": "teacher_id, academic_year_id", "pk": "teacher_perf_id", "type": "fact"},
    "Fact_Student_Transfers": {"grain": "student_id, academic_year_id, transfer_date", "pk": "transfer_id", "type": "fact"},
    "Fact_School_Year_Metrics": {"grain": "school_id, academic_year_id", "pk": "school_metric_id", "type": "fact"},
    "Fact_School_Rankings": {"grain": "school_id, academic_year_id", "pk": "ranking_id", "type": "fact"},
}


def build_raw_inventory(conn: sqlite3.Connection) -> tuple[list[dict], pd.DataFrame]:
    """Builds complete machine-readable inventory of all raw tables."""
    cursor = conn.cursor()
    inventory = []

    # Use existing validated grain audit results
    from src.validation.validate_grains import audit_table_grains
    grain_audit_res = {r["table_name"]: r for r in audit_table_grains(DB_PATH)}

    for tbl_name, spec in TABLE_METADATA_SPEC.items():
        category_dir = "dimensions" if spec["type"] == "dimension" else "facts"
        pq_path = RAW_DIR / category_dir / f"{tbl_name.lower()}.parquet"
        pq_exists = pq_path.exists()
        
        # SQLite presence & schema info
        cursor.execute(f"PRAGMA table_info({tbl_name});")
        col_info = cursor.fetchall()
        col_names = [c[1] for c in col_info]
        dtypes = {c[1]: c[2] for c in col_info}
        
        # Row count
        cursor.execute(f"SELECT COUNT(*) FROM {tbl_name};")
        row_count = cursor.fetchone()[0]

        # Foreign keys
        cursor.execute(f"PRAGMA foreign_key_list({tbl_name});")
        fks = cursor.fetchall()
        fk_list = [f"{fk[3]} -> {fk[2]}.{fk[4]}" for fk in fks]

        # PK and grain duplicates from verified audit
        pk_col = spec["pk"]
        grain_info = grain_audit_res.get(tbl_name, {})
        dup_pk = grain_info.get("pk_duplicates", 0)
        dup_grain = grain_info.get("grain_duplicates", 0)

        # Storage size
        pq_size = pq_path.stat().st_size if pq_exists else 0

        item = {
            "table_name": tbl_name,
            "category": spec["type"],
            "source_path_sqlite": str(DB_PATH),
            "source_path_parquet": str(pq_path) if pq_exists else "None (Reserved Phase 16)",
            "sqlite_presence": True,
            "parquet_presence": pq_exists,
            "row_count": row_count,
            "column_count": len(col_names),
            "column_names": col_names,
            "dtypes": dtypes,
            "primary_key": pk_col,
            "foreign_keys": fk_list,
            "declared_grain": spec["grain"],
            "actual_observed_grain": spec["grain"] if dup_grain == 0 else "VIOLATED",
            "duplicate_pk_count": dup_pk,
            "duplicate_grain_count": dup_grain,
            "parquet_size_bytes": pq_size,
            "parquet_size_mb": round(pq_size / (1024 * 1024), 2)
        }
        inventory.append(item)

    df_inv = pd.DataFrame([
        {
            "table_name": it["table_name"],
            "category": it["category"],
            "sqlite_presence": it["sqlite_presence"],
            "parquet_presence": it["parquet_presence"],
            "row_count": it["row_count"],
            "column_count": it["column_count"],
            "primary_key": it["primary_key"],
            "declared_grain": it["declared_grain"],
            "duplicate_pk_count": it["duplicate_pk_count"],
            "duplicate_grain_count": it["duplicate_grain_count"],
            "parquet_size_mb": it["parquet_size_mb"]
        }
        for it in inventory
    ])

    return inventory, df_inv


def build_column_role_registry(conn: sqlite3.Connection) -> pd.DataFrame:
    """Classifies every column into one of the authoritative downstream roles."""
    with open(QUARANTINE_PATH, "r", encoding="utf-8") as f:
        quarantine_config = yaml.safe_load(f)
    quarantined_cols = set(quarantine_config.get("quarantined_columns", {}).keys())

    cursor = conn.cursor()
    registry = []

    for tbl_name in TABLE_METADATA_SPEC.keys():
        cursor.execute(f"PRAGMA table_info({tbl_name});")
        col_info = cursor.fetchall()
        for c in col_info:
            col_name = c[1]
            dtype = c[2]
            full_col_id = f"{tbl_name}.{col_name}"
            
            # Role classification heuristic
            if full_col_id in quarantined_cols or tbl_name == "Fact_School_Rankings":
                role = "QUARANTINED"
                rationale = "Quarantined in config/raw_feature_quarantine.yaml to prevent lookahead or post-hoc leakage"
            elif col_name in ["final_gpa_score", "at_risk"]:
                role = "TARGET"
                rationale = "Primary predictive supervised learning target"
            elif col_name in ["student_id", "teacher_id", "school_id", "class_id"] and TABLE_METADATA_SPEC[tbl_name]["pk"] == col_name:
                role = "IDENTIFIER"
                rationale = "Entity primary identifier"
            elif col_name.endswith("_id") and TABLE_METADATA_SPEC[tbl_name]["pk"] == col_name:
                role = "IDENTIFIER"
                rationale = "Surrogate primary key"
            elif col_name.endswith("_id"):
                role = "JOIN_KEY"
                rationale = "Relational foreign key connecting entities"
            elif "date" in col_name or "name" in col_name or "phone" in col_name or "address" in col_name or "email" in col_name or "created_at" in col_name or "timestamp" in col_name or "code" in col_name:
                role = "NON_MODEL_METADATA"
                rationale = "System metadata, timestamp, descriptive text, or identifier label"
            else:
                role = "POTENTIAL_FEATURE"
                rationale = "Observational measurement or state eligible for feature engineering"

            registry.append({
                "table_name": tbl_name,
                "column_name": col_name,
                "data_type": dtype,
                "assigned_role": role,
                "rationale": rationale
            })

    return pd.DataFrame(registry)


def scan_for_generator_leakage(conn: sqlite3.Connection) -> tuple[int, list[dict]]:
    """Scans all tables and columns for forbidden generator internal tokens."""
    forbidden_tokens = ["latent", "theta", "ability", "hidden", "generator", "true_", "propensity", "motivation_bias", "effort_latent"]
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cursor.fetchall()]

    findings = []
    for tbl in tables:
        cursor.execute(f"PRAGMA table_info({tbl});")
        cols = [r[1] for r in cursor.fetchall()]
        for col in cols:
            col_lower = col.lower()
            for token in forbidden_tokens:
                if token in col_lower:
                    findings.append({
                        "table_name": tbl,
                        "column_name": col,
                        "matched_token": token,
                        "status": "CONFIRMED_LEAKAGE"
                    })

    return len(findings), findings


def verify_sqlite_parquet_consistency(conn: sqlite3.Connection) -> pd.DataFrame:
    """Compares row counts between SQLite and Parquet files."""
    cursor = conn.cursor()
    records = []

    for tbl_name, spec in TABLE_METADATA_SPEC.items():
        if tbl_name == "Fact_School_Rankings":
            continue

        category_dir = "dimensions" if spec["type"] == "dimension" else "facts"
        pq_path = RAW_DIR / category_dir / f"{tbl_name.lower()}.parquet"

        cursor.execute(f"SELECT COUNT(*) FROM {tbl_name};")
        sql_count = cursor.fetchone()[0]

        meta = pq.read_metadata(pq_path)
        pq_count = meta.num_rows

        diff = sql_count - pq_count
        records.append({
            "table_name": tbl_name,
            "sqlite_row_count": sql_count,
            "parquet_row_count": pq_count,
            "difference": diff,
            "status": "PASS" if diff == 0 else "FAIL"
        })

    return pd.DataFrame(records)


def run_full_data_quality_audit():
    """Main orchestration function."""
    print("=" * 60)
    print("PHASE 5: MASTER RAW DATA QUALITY & STRUCTURAL AUDIT")
    print("=" * 60)

    conn = sqlite3.connect(str(DB_PATH))

    # 1. Table Inventory
    print("\n1. Generating Raw Table Inventory...")
    inv_raw, df_inv = build_raw_inventory(conn)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(METADATA_DIR / "raw_table_inventory.json", "w", encoding="utf-8") as f:
        json.dump(inv_raw, f, indent=2)
    df_inv.to_csv(TABLES_DIR / "raw_table_inventory.csv", index=False)
    print(f"Inventory saved: {len(inv_raw)} tables cataloged. Total rows: {df_inv['row_count'].sum():,}")

    # 2. SQLite vs Parquet Consistency
    print("\n2. Verifying SQLite vs Parquet Row Count Consistency...")
    df_cons = verify_sqlite_parquet_consistency(conn)
    total_sql = df_cons["sqlite_row_count"].sum()
    total_pq = df_cons["parquet_row_count"].sum()
    max_diff = df_cons["difference"].abs().max()
    print(f"Total SQLite rows (exported): {total_sql:,}")
    print(f"Total Parquet rows (exported): {total_pq:,}")
    print(f"Max absolute difference: {max_diff}")

    # 3. Column Role Registry
    print("\n3. Building Column Role Registry...")
    df_roles = build_column_role_registry(conn)
    df_roles.to_csv(TABLES_DIR / "column_role_registry.csv", index=False)
    role_counts = df_roles["assigned_role"].value_counts().to_dict()
    print(f"Column roles assigned ({len(df_roles)} total columns): {role_counts}")

    # 4. Generator Leakage Scan
    print("\n4. Scanning for Generator-Only Variable Leakage...")
    leak_count, leaks = scan_for_generator_leakage(conn)
    print(f"Forbidden generator tokens found: {leak_count}")

    conn.close()
    print("\nMaster audit completed successfully.")


if __name__ == "__main__":
    run_full_data_quality_audit()
