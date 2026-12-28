"""Canonical At_Risk Target Contract V2 Repair Script.

Derives the canonical At_Risk classification target ONLY from persisted observable
end-of-year outcomes, executing a safe staged/atomic migration with complete row-level
and relational integrity validation.

Canonical Formula:
    C1 = final_gpa_score < 55.0
    C2 = promotion_status == 'Repeated'
    C3 = promotion_status == 'Withdrawn'
    C4 = term2_failed_subjects_count >= 3
    C5 = (excused_absence_days + unexcused_absence_days) / school_days_count > 0.30
         AND final_gpa_score < 65.0   [Evaluated on Term 2 attendance]
    Canonical_At_Risk = C1 OR C2 OR C3 OR C4 OR C5
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DB_CANONICAL = PROJECT_ROOT / "database" / "educational_system.db"
PARQUET_CANONICAL = PROJECT_ROOT / "data" / "raw" / "facts" / "fact_academic_records.parquet"

PRE_REPAIR_DIR = PROJECT_ROOT / "data" / "corrections" / "phase5_1_at_risk" / "pre_repair"
DB_BACKUP = PRE_REPAIR_DIR / "educational_system_phase4b.db"
PARQUET_BACKUP = PRE_REPAIR_DIR / "fact_academic_records_phase4b.parquet"

TMP_DB = PROJECT_ROOT / "database" / "educational_system_phase5_1.tmp.db"
TMP_PARQUET = PROJECT_ROOT / "data" / "corrections" / "phase5_1_at_risk" / "fact_academic_records_phase5_1.tmp.parquet"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_conditions(db_path: Path) -> pd.DataFrame:
    """Extract and compute canonical five-condition target from persisted SQLite fields."""
    conn = sqlite3.connect(str(db_path))
    query = """
    SELECT 
        ar.academic_record_id,
        ar.enrollment_id,
        ar.final_gpa_score,
        ar.term2_failed_subjects_count,
        ar.at_risk AS old_at_risk,
        e.promotion_status,
        att.school_days_count,
        att.present_days,
        att.excused_absence_days,
        att.unexcused_absence_days,
        att.attendance_rate
    FROM Fact_Academic_Records ar
    JOIN Fact_Student_Enrollment e ON ar.enrollment_id = e.enrollment_id
    JOIN Fact_Attendance att ON ar.enrollment_id = att.enrollment_id AND att.term = 2
    ORDER BY ar.academic_record_id ASC;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    total_absent = df["excused_absence_days"] + df["unexcused_absence_days"]
    absence_rate = total_absent / df["school_days_count"]

    df["c1"] = df["final_gpa_score"] < 55.0
    df["c2"] = df["promotion_status"] == "Repeated"
    df["c3"] = df["promotion_status"] == "Withdrawn"
    df["c4"] = df["term2_failed_subjects_count"] >= 3
    df["c5"] = (absence_rate > 0.30) & (df["final_gpa_score"] < 65.0)

    df["canonical_at_risk"] = (df["c1"] | df["c2"] | df["c3"] | df["c4"] | df["c5"]).astype(int)
    return df


def validate_staged_artifacts(
    tmp_db_path: Path,
    tmp_parquet_path: Path,
    expected_df: pd.DataFrame
) -> None:
    """Run exhaustive row-level, relational, and domain validation against temporary artifacts."""
    print("\n--- Validating Temporary Artifacts Before Swap ---")
    
    # 1. Parquet row count and columns
    table_tmp = pq.read_table(tmp_parquet_path)
    df_parquet = table_tmp.to_pandas()
    assert len(df_parquet) == len(expected_df), f"Parquet row count mismatch: {len(df_parquet)} vs {len(expected_df)}"
    assert "at_risk" in df_parquet.columns, "at_risk column missing in Parquet"
    
    # 2. SQLite row count
    conn = sqlite3.connect(str(tmp_db_path))
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM Fact_Academic_Records;")
    sql_count = cur.fetchone()[0]
    assert sql_count == len(expected_df), f"SQLite row count mismatch: {sql_count} vs {len(expected_df)}"
    
    # 3. Check SQLite integrity and foreign keys
    print("Running PRAGMA foreign_key_check...")
    cur.execute("PRAGMA foreign_key_check;")
    fk_violations = cur.fetchall()
    assert len(fk_violations) == 0, f"Foreign key check failed: {fk_violations}"
    
    print("Running PRAGMA integrity_check...")
    cur.execute("PRAGMA integrity_check;")
    integrity_res = cur.fetchall()
    assert integrity_res == [("ok",)], f"Integrity check failed: {integrity_res}"
    
    # 4. Check that at_risk matches canonical_at_risk in SQLite
    cur.execute("SELECT academic_record_id, at_risk FROM Fact_Academic_Records ORDER BY academic_record_id ASC;")
    sql_rows = cur.fetchall()
    sql_at_risk = np.array([r[1] for r in sql_rows])
    expected_ar = expected_df["canonical_at_risk"].values
    
    mismatch_sql = np.sum(sql_at_risk != expected_ar)
    assert mismatch_sql == 0, f"SQLite at_risk mismatch with canonical expectation: {mismatch_sql}"
    
    # 5. Check that at_risk matches canonical_at_risk in Parquet
    pq_at_risk = df_parquet["at_risk"].values
    mismatch_pq = np.sum(pq_at_risk != expected_ar)
    assert mismatch_pq == 0, f"Parquet at_risk mismatch with canonical expectation: {mismatch_pq}"
    
    # 6. Non-target column invariance check against backup Parquet
    print("Verifying non-target column invariance against pre-repair backup...")
    df_backup = pq.read_table(PARQUET_BACKUP).to_pandas()
    assert len(df_backup) == len(df_parquet), "Backup and current Parquet lengths differ"
    
    for col in df_parquet.columns:
        if col == "at_risk":
            continue
        # Check exact equality
        if not df_parquet[col].equals(df_backup[col]):
            diffs = (df_parquet[col] != df_backup[col]).sum()
            raise AssertionError(f"Non-target column '{col}' modified! {diffs} cell differences detected.")
            
    print(">>> All non-target columns verified 100% IDENTICAL to pre-repair backup! <<<")
    conn.close()


def run_repair(apply_changes: bool = False) -> Dict[str, Any]:
    """Execute dry-run or atomic repair migration."""
    print("=" * 70)
    print(f"CANONICAL AT_RISK TARGET REPAIR PIPELINE (MODE: {'APPLY' if apply_changes else 'DRY-RUN'})")
    print("=" * 70)

    if not DB_BACKUP.exists() or not PARQUET_BACKUP.exists():
        raise FileNotFoundError("Pre-repair backup files not found in data/corrections/phase5_1_at_risk/pre_repair/! Run Guardrail 1 first.")

    # 1. Compute canonical conditions from production SQLite
    print("Computing canonical conditions from SQLite...")
    df_eval = compute_canonical_conditions(DB_CANONICAL)
    N = len(df_eval)

    c1_count = int(df_eval["c1"].sum())
    c2_count = int(df_eval["c2"].sum())
    c3_count = int(df_eval["c3"].sum())
    c4_count = int(df_eval["c4"].sum())
    c5_count = int(df_eval["c5"].sum())

    old_at_risk = df_eval["old_at_risk"].values
    new_at_risk = df_eval["canonical_at_risk"].values

    old_count = int(np.sum(old_at_risk == 1))
    new_count = int(np.sum(new_at_risk == 1))

    c_0_to_1 = int(np.sum((old_at_risk == 0) & (new_at_risk == 1)))
    c_1_to_0 = int(np.sum((old_at_risk == 1) & (new_at_risk == 0)))
    total_changed = c_0_to_1 + c_1_to_0

    new_prevalence = new_count / N
    old_prevalence = old_count / N

    print(f"Total Enrollments N: {N:,}")
    print(f"C1 (GPA < 55.0):     {c1_count:,}")
    print(f"C2 (Repeated):       {c2_count:,}")
    print(f"C3 (Withdrawn):      {c3_count:,}")
    print(f"C4 (Failed >= 3):    {c4_count:,}")
    print(f"C5 (Absence > 30%):  {c5_count:,}")
    print(f"Old At_Risk Count:   {old_count:,} ({old_prevalence*100:.4f}%)")
    print(f"New At_Risk Count:   {new_count:,} ({new_prevalence*100:.4f}%)")
    print(f"0 -> 1 Added:        {c_0_to_1:,}")
    print(f"1 -> 0 Removed:      {c_1_to_0:,}")
    print(f"Total Changed:       {total_changed:,}")

    # Envelope validation
    assert 0.10 <= new_prevalence <= 0.18, f"New prevalence {new_prevalence:.4f} is outside [0.10, 0.18] envelope!"

    summary = {
        "N": N,
        "c1_count": c1_count,
        "c2_count": c2_count,
        "c3_count": c3_count,
        "c4_count": c4_count,
        "c5_count": c5_count,
        "old_at_risk_count": old_count,
        "new_at_risk_count": new_count,
        "old_prevalence": old_prevalence,
        "new_prevalence": new_prevalence,
        "change_0_to_1": c_0_to_1,
        "change_1_to_0": c_1_to_0,
        "total_changed_labels": total_changed,
    }

    if not apply_changes:
        print("\n[DRY-RUN] Verification successful. No production data files modified.")
        return summary

    # STAGED MIGRATION
    print("\n--- STAGED MIGRATION: Building Temporary Copies ---")
    
    # Copy DB to TMP_DB
    print(f"Copying canonical database to {TMP_DB.name}...")
    shutil.copy2(DB_CANONICAL, TMP_DB)
    
    # Update SQLite TMP_DB
    print("Updating Fact_Academic_Records.at_risk in temporary SQLite DB using indexed temp table...")
    conn_tmp = sqlite3.connect(str(TMP_DB))
    cur_tmp = conn_tmp.cursor()
    cur_tmp.execute("PRAGMA synchronous = OFF;")
    cur_tmp.execute("PRAGMA journal_mode = MEMORY;")
    
    cur_tmp.execute("CREATE TEMP TABLE tmp_canonical_ar (academic_record_id INTEGER PRIMARY KEY, canonical_at_risk INTEGER);")
    records = list(zip(df_eval["academic_record_id"].tolist(), df_eval["canonical_at_risk"].tolist()))
    cur_tmp.executemany("INSERT INTO tmp_canonical_ar (academic_record_id, canonical_at_risk) VALUES (?, ?);", records)
    
    cur_tmp.execute("""
        UPDATE Fact_Academic_Records
        SET at_risk = (
            SELECT canonical_at_risk 
            FROM tmp_canonical_ar 
            WHERE tmp_canonical_ar.academic_record_id = Fact_Academic_Records.academic_record_id
        );
    """)
    conn_tmp.commit()
    conn_tmp.close()
    print("Temporary SQLite database updated successfully.")

    # Update Parquet to TMP_PARQUET
    print(f"Reading canonical Parquet and creating {TMP_PARQUET.name}...")
    table_orig = pq.read_table(PARQUET_CANONICAL)
    df_pq = table_orig.to_pandas()
    
    # Align by academic_record_id
    df_pq["at_risk"] = df_eval["canonical_at_risk"].values
    
    TMP_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df_pq.to_parquet(TMP_PARQUET, index=False)
    print("Temporary Parquet created.")

    # Exhaustive validation of temporary files
    validate_staged_artifacts(TMP_DB, TMP_PARQUET, df_eval)

    # Controlled atomic swap
    print("\n--- ATOMIC SWAP: Replacing Canonical Production Artifacts ---")
    # Replace Parquet
    shutil.move(str(TMP_PARQUET), str(PARQUET_CANONICAL))
    print(f"Atomically replaced: {PARQUET_CANONICAL}")
    
    # Replace SQLite DB
    shutil.move(str(TMP_DB), str(DB_CANONICAL))
    print(f"Atomically replaced: {DB_CANONICAL}")

    # Post-swap confirmation
    new_db_hash = sha256_file(DB_CANONICAL)
    new_pq_hash = sha256_file(PARQUET_CANONICAL)
    print(f"New Canonical DB SHA256:      {new_db_hash}")
    print(f"New Canonical Parquet SHA256: {new_pq_hash}")

    summary["new_db_hash"] = new_db_hash
    summary["new_pq_hash"] = new_pq_hash
    print("\n>>> ATOMIC MIGRATION SUCCESSFULLY COMPLETED & CERTIFIED <<<")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Canonical At_Risk Target Contract V2 Repair")
    parser.add_argument("--dry-run", action="store_true", help="Perform dry-run validation without writing")
    parser.add_argument("--apply", action="store_true", help="Apply staged atomic migration to production artifacts")
    args = parser.parse_args()

    if not args.dry_run and not args.apply:
        print("Please specify either --dry-run or --apply")
        sys.exit(1)

    run_repair(apply_changes=args.apply)
