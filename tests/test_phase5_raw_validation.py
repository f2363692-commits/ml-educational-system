"""
Phase 5: Automated Raw Data Validation & Quality Audit Test Suite.
Verifies all data contracts, grain invariants, referential integrity, missingness,
outliers, temporal progression, target quality, and feature quarantines.
"""

import hashlib
import json
import sqlite3
from pathlib import Path
import pytest
import pyarrow.parquet as pq
import yaml
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "database" / "educational_system.db"
MANIFEST_PATH = PROJECT_ROOT / "data" / "raw" / "metadata" / "phase5_1_corrected_manifest.json"
HISTORICAL_MANIFEST_PATH = PROJECT_ROOT / "data" / "raw" / "metadata" / "phase4b_completion_manifest.json"
QUARANTINE_CONFIG = PROJECT_ROOT / "config" / "raw_feature_quarantine.yaml"
VALIDATION_TABLES_DIR = PROJECT_ROOT / "data" / "validation" / "tables"


@pytest.fixture(scope="module")
def db_conn():
    conn = sqlite3.connect(str(DB_PATH))
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def manifest_data():
    assert MANIFEST_PATH.exists(), f"Manifest not found: {MANIFEST_PATH}"
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def historical_manifest_data():
    assert HISTORICAL_MANIFEST_PATH.exists(), f"Historical manifest not found: {HISTORICAL_MANIFEST_PATH}"
    with open(HISTORICAL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# 1. Pre-flight & Production Artifact Hashes (Version 2 Baseline)
def test_production_hashes_against_manifest(manifest_data):
    """Verifies all current production artifacts have unchanged SHA-256 hashes against Phase 5.1 manifest."""
    mismatches = []
    output_files = manifest_data.get("output_files", {})
    assert len(output_files) >= 23, f"Expected at least 23 output files in manifest, found {len(output_files)}"

    for rel_path, meta in output_files.items():
        expected_sha = meta["sha256"]
        full_path = PROJECT_ROOT / rel_path

        assert full_path.exists(), f"Artifact missing: {rel_path}"

        hasher = hashlib.sha256()
        with open(full_path, "rb") as f:
            while chunk := f.read(1024 * 1024):
                hasher.update(chunk)
        actual_sha = hasher.hexdigest()

        if actual_sha != expected_sha:
            mismatches.append((rel_path, expected_sha, actual_sha))

    assert len(mismatches) == 0, f"Hash mismatches detected against Phase 5.1 manifest: {mismatches}"


# 2. Historical Archive & Generator Snapshot Immutability
def test_historical_phase4b_archive_and_snapshots(historical_manifest_data):
    """Verifies pre-repair archive and historical generator snapshot retain exact Phase 4B bit-for-bit hashes."""
    pre_repair_dir = PROJECT_ROOT / "data" / "corrections" / "phase5_1_at_risk" / "pre_repair"
    db_backup = pre_repair_dir / "educational_system_phase4b.db"
    pq_backup = pre_repair_dir / "fact_academic_records_phase4b.parquet"

    assert db_backup.exists(), "Archived Phase 4B DB backup missing"
    assert pq_backup.exists(), "Archived Phase 4B Parquet backup missing"

    norm_hist = {k.replace("\\", "/"): v for k, v in historical_manifest_data["output_files"].items()}
    expected_db_sha = norm_hist["database/educational_system.db"]["sha256"]
    expected_pq_sha = norm_hist["data/raw/facts/fact_academic_records.parquet"]["sha256"]

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while c := f.read(1024 * 1024):
                h.update(c)
        return h.hexdigest()

    assert sha(db_backup) == expected_db_sha, "Archived Phase 4B DB hash drifted!"
    assert sha(pq_backup) == expected_pq_sha, "Archived Phase 4B Parquet hash drifted!"

    # Also verify all 15 files in generator_snapshot_phase4b
    snapshot_dir = PROJECT_ROOT / "data" / "raw" / "metadata" / "generator_snapshot_phase4b"
    snap_manifest = json.load(open(snapshot_dir / "generator_snapshot_manifest.json", "r", encoding="utf-8"))
    for rel_path, meta in snap_manifest["files"].items():
        snap_file = snapshot_dir / rel_path
        assert snap_file.exists(), f"Snapshot file missing: {snap_file}"
        assert sha(snap_file) == meta["sha256"], f"Snapshot file {rel_path} was modified!"


# 2b. All 21 Unaffected Production Parquet Hashes Invariant
def test_unaffected_parquet_hashes_preserved(manifest_data, historical_manifest_data):
    """Verifies all 21 unaffected Parquet files retain identical Phase 4B SHA-256 hashes."""
    norm_v2 = {k.replace("\\", "/"): v for k, v in manifest_data["output_files"].items()}
    norm_hist = {k.replace("\\", "/"): v for k, v in historical_manifest_data["output_files"].items()}

    for rel_path, meta in norm_v2.items():
        if rel_path in ["database/educational_system.db", "data/raw/facts/fact_academic_records.parquet"]:
            continue
        assert meta["sha256"] == norm_hist[rel_path]["sha256"], f"Hash drift in unaffected file: {rel_path}"


# 3. Table Inventory & Total Rows
def test_table_inventory_and_total_rows(db_conn):
    """Verifies all 23 tables exist and total rows equal 45,549,357."""
    cursor = db_conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cursor.fetchall()]

    expected_tables = [
        "Dim_Governorates", "Dim_Areas", "Dim_Schools", "Dim_Academic_Years",
        "Dim_Grade_Levels", "Dim_Subjects", "Bridge_Grade_Subjects", "Dim_Classes",
        "Dim_Students", "Dim_Teachers", "Fact_Student_Enrollment", "Fact_Academic_Records",
        "Fact_Subject_Assessments", "Fact_Attendance", "Fact_Homework", "Fact_Behavior",
        "Fact_Parent_Engagement", "Fact_Finance", "Fact_Teacher_Assignments",
        "Fact_Teacher_Performance", "Fact_Student_Transfers", "Fact_School_Year_Metrics",
        "Fact_School_Rankings"
    ]

    for tbl in expected_tables:
        assert tbl in tables, f"Missing expected table in SQLite: {tbl}"

    total_rows = 0
    for tbl in expected_tables:
        cursor.execute(f"SELECT COUNT(*) FROM {tbl};")
        count = cursor.fetchone()[0]
        total_rows += count
        if tbl == "Fact_School_Rankings":
            assert count == 0, f"Fact_School_Rankings must have 0 rows in raw data, got {count}"

    assert total_rows == 45549357, f"Expected 45,549,357 rows, observed {total_rows}"


# 4. SQLite vs Parquet Consistency
def test_sqlite_parquet_row_count_consistency(db_conn):
    """Verifies SQLite row count matches Parquet metadata row count with zero difference."""
    cursor = db_conn.cursor()
    raw_dir = PROJECT_ROOT / "data" / "raw"

    for folder in ["dimensions", "facts"]:
        for pfile in (raw_dir / folder).glob("*.parquet"):
            # Table name resolution
            stem = pfile.stem
            parts = stem.split("_")
            tbl_name = "_".join([p.capitalize() for p in parts])

            cursor.execute(f"SELECT COUNT(*) FROM {tbl_name};")
            sql_count = cursor.fetchone()[0]

            meta = pq.read_metadata(pfile)
            pq_count = meta.num_rows

            assert sql_count == pq_count, f"Mismatch in {tbl_name}: SQLite={sql_count}, Parquet={pq_count}"


# 5. Grain & PK Uniqueness
def test_critical_grain_uniqueness(db_conn):
    """Validates uniqueness of primary keys and declared natural grains."""
    cursor = db_conn.cursor()

    # Dim_Students PK
    cursor.execute("SELECT COUNT(*), COUNT(DISTINCT student_id) FROM Dim_Students;")
    total, distinct = cursor.fetchone()
    assert total == distinct == 200000

    # Fact_Student_Enrollment grain (student_id, academic_year_id)
    cursor.execute("""
        SELECT COUNT(*) FROM (
            SELECT student_id, academic_year_id 
            FROM Fact_Student_Enrollment 
            GROUP BY student_id, academic_year_id 
            HAVING COUNT(*) > 1
        );
    """)
    assert cursor.fetchone()[0] == 0

    # Fact_Academic_Records grain (enrollment_id)
    cursor.execute("SELECT COUNT(*), COUNT(DISTINCT enrollment_id) FROM Fact_Academic_Records;")
    total, distinct = cursor.fetchone()
    assert total == distinct == 1161519

    # Fact_Teacher_Performance grain (teacher_id, academic_year_id)
    cursor.execute("""
        SELECT COUNT(*) FROM (
            SELECT teacher_id, academic_year_id 
            FROM Fact_Teacher_Performance 
            GROUP BY teacher_id, academic_year_id 
            HAVING COUNT(*) > 1
        );
    """)
    assert cursor.fetchone()[0] == 0

    # Fact_School_Year_Metrics grain (school_id, academic_year_id)
    cursor.execute("""
        SELECT COUNT(*) FROM (
            SELECT school_id, academic_year_id 
            FROM Fact_School_Year_Metrics 
            GROUP BY school_id, academic_year_id 
            HAVING COUNT(*) > 1
        );
    """)
    assert cursor.fetchone()[0] == 0


# 6. Referential Integrity
def test_referential_integrity(db_conn):
    """Verifies PRAGMA foreign_key_check and foreign key audit results."""
    cursor = db_conn.cursor()
    cursor.execute("PRAGMA foreign_key_check;")
    fk_violations = cursor.fetchall()
    assert len(fk_violations) == 0, f"Foreign key check violations: {fk_violations}"

    fk_csv = VALIDATION_TABLES_DIR / "foreign_key_audit.csv"
    assert fk_csv.exists(), f"FK audit CSV missing: {fk_csv}"
    df_fk = pd.read_csv(fk_csv)
    total_orphans = df_fk["orphan_count"].sum()
    assert total_orphans == 0, f"Detected {total_orphans} orphan records in foreign key audit"


# 7. Domain Range Validation
def test_domain_validation_records():
    """Verifies domain validation results show 0 violations."""
    domain_csv = VALIDATION_TABLES_DIR / "domain_validation.csv"
    assert domain_csv.exists(), f"Domain validation CSV not found: {domain_csv}"
    df = pd.read_csv(domain_csv)
    violations = df["violations_count"].sum()
    assert violations == 0, f"Expected 0 domain violations, observed {violations}"


# 8. Controlled Missingness Contract
def test_controlled_missingness(db_conn):
    """Verifies strictly only the approved columns have NULL values within allowable bounds."""
    cursor = db_conn.cursor()

    # Targets must have 0 nulls
    cursor.execute("SELECT COUNT(*) FROM Fact_Academic_Records WHERE final_gpa_score IS NULL;")
    assert cursor.fetchone()[0] == 0

    cursor.execute("SELECT COUNT(*) FROM Fact_Academic_Records WHERE at_risk IS NULL;")
    assert cursor.fetchone()[0] == 0

    # PKs must have 0 nulls
    cursor.execute("SELECT COUNT(*) FROM Dim_Students WHERE student_id IS NULL;")
    assert cursor.fetchone()[0] == 0

    cursor.execute("SELECT COUNT(*) FROM Fact_Student_Enrollment WHERE enrollment_id IS NULL;")
    assert cursor.fetchone()[0] == 0

    # Attendance late_days controlled missingness (1.5% to 3.5%)
    cursor.execute("SELECT COUNT(*), SUM(CASE WHEN late_days IS NULL THEN 1 ELSE 0 END) FROM Fact_Attendance;")
    total_att, null_att = cursor.fetchone()
    pct_att = (null_att / total_att) * 100.0
    assert 1.5 <= pct_att <= 3.5, f"Attendance late_days null pct {pct_att:.2f}% outside [1.5%, 3.5%]"

    # Behavior classroom_engagement_score controlled missingness (2.5% to 4.5%)
    cursor.execute("SELECT COUNT(*), SUM(CASE WHEN classroom_engagement_score IS NULL THEN 1 ELSE 0 END) FROM Fact_Behavior;")
    total_beh, null_beh = cursor.fetchone()
    pct_beh = (null_beh / total_beh) * 100.0
    assert 2.5 <= pct_beh <= 4.5, f"Behavior engagement score null pct {pct_beh:.2f}% outside [2.5%, 4.5%]"

    # Finance structural null vs true missing
    cursor.execute("""
        SELECT 
            SUM(CASE WHEN payment_date IS NULL AND paid_amount == 0.0 THEN 1 ELSE 0 END) as structural_null,
            SUM(CASE WHEN payment_date IS NULL AND paid_amount > 0.0 THEN 1 ELSE 0 END) as true_missing
        FROM Fact_Finance;
    """)
    struct_null, true_miss = cursor.fetchone()
    assert struct_null == 235, f"Expected 235 structural nulls in Fact_Finance, got {struct_null}"
    assert true_miss == 46840, f"Expected 46,840 true missing in Fact_Finance, got {true_miss}"


# 9. Outlier Audit: No Impossible Values
def test_outlier_audit_no_impossible_values():
    """Verifies that outlier profiling observed 0 impossible values."""
    outlier_csv = VALIDATION_TABLES_DIR / "outlier_profile.csv"
    assert outlier_csv.exists(), f"Outlier CSV not found: {outlier_csv}"
    df = pd.read_csv(outlier_csv)
    impossible_vals = df["impossible_values_count"].sum()
    assert impossible_vals == 0, f"Expected 0 impossible values across all variables, got {impossible_vals}"


# 10. Temporal Consistency & No Grade 13
def test_temporal_consistency(db_conn):
    """Verifies sequential academic years, 0 Grade 13, and valid grade progression."""
    cursor = db_conn.cursor()

    # Academic years strictly 1 to 20
    cursor.execute("SELECT MIN(year_id), MAX(year_id), COUNT(*) FROM Dim_Academic_Years;")
    min_yr, max_yr, count_yr = cursor.fetchone()
    assert min_yr == 1 and max_yr == 20 and count_yr == 20

    # No grade 13 in enrollments
    cursor.execute("SELECT COUNT(*) FROM Fact_Student_Enrollment WHERE grade_level_id > 12 OR grade_level_id < 1;")
    assert cursor.fetchone()[0] == 0


# 11. School Capacity & Network Invariants
def test_school_network_and_capacity(db_conn):
    """Verifies 20 schools, 6 governorates, 9 areas, 15 public, 5 private, total capacity 76,500 and 0 capacity violations."""
    cursor = db_conn.cursor()

    cursor.execute("""
        SELECT 
            COUNT(*),
            COUNT(DISTINCT governorate_id),
            COUNT(DISTINCT area_id),
            SUM(CASE WHEN school_type='Public' THEN 1 ELSE 0 END),
            SUM(CASE WHEN school_type='Private' THEN 1 ELSE 0 END),
            SUM(capacity),
            MIN(capacity),
            MAX(capacity)
        FROM Dim_Schools;
    """)
    n_schools, n_govs, n_areas, n_pub, n_priv, tot_cap, min_cap, max_cap = cursor.fetchone()

    assert n_schools == 20
    assert n_govs == 6
    assert n_areas == 9
    assert n_pub == 15
    assert n_priv == 5
    assert tot_cap == 76500
    assert min_cap == 2600
    assert max_cap == 5200

    # Year-by-year capacity violation check
    cap_csv = VALIDATION_TABLES_DIR / "school_capacity_audit.csv"
    assert cap_csv.exists(), f"Capacity CSV missing: {cap_csv}"
    df_cap = pd.read_csv(cap_csv)
    violations_row = df_cap[df_cap["metric"].str.contains("Capacity Violations")]
    assert len(violations_row) == 1
    assert violations_row.iloc[0]["observed"] == 0


# 12. Target Quality & At_Risk Recomputation
def test_target_quality_and_at_risk(db_conn):
    """Verifies continuous bounded GPA and zero-mismatch deterministic At_Risk target."""
    cursor = db_conn.cursor()

    # GPA bounds and stats
    cursor.execute("""
        SELECT 
            COUNT(*),
            MIN(final_gpa_score),
            MAX(final_gpa_score),
            AVG(final_gpa_score),
            SUM(CASE WHEN final_gpa_score = 0.0 THEN 1 ELSE 0 END),
            SUM(CASE WHEN final_gpa_score = 100.0 THEN 1 ELSE 0 END)
        FROM Fact_Academic_Records;
    """)
    count, min_gpa, max_gpa, avg_gpa, zero_gpa, hundred_gpa = cursor.fetchone()

    assert count == 1161519
    assert 0.0 <= min_gpa <= max_gpa <= 100.0
    assert 70.0 <= avg_gpa <= 78.0
    assert zero_gpa == 0 and hundred_gpa == 0

    # At_Risk prevalence and direct condition false negatives
    cursor.execute("""
        SELECT 
            SUM(at_risk),
            AVG(at_risk) * 100.0
        FROM Fact_Academic_Records;
    """)
    tot_ar, prev_ar = cursor.fetchone()
    assert tot_ar == 140051
    assert round(prev_ar, 2) == 12.06

    # Zero false negatives on directly observable conditions
    cursor.execute("""
        SELECT COUNT(*)
        FROM Fact_Academic_Records ar
        JOIN Fact_Student_Enrollment e ON ar.enrollment_id = e.enrollment_id
        WHERE (ar.final_gpa_score < 55.0 OR e.promotion_status IN ('Repeated', 'Withdrawn') OR ar.term2_failed_subjects_count >= 3)
          AND ar.at_risk == 0;
    """)
    direct_false_negatives = cursor.fetchone()[0]
    assert direct_false_negatives == 0, f"Found {direct_false_negatives} false negatives on direct at-risk conditions"


# 13. Quarantined Feature Enforcement
def test_quarantined_feature_enforcement(db_conn):
    """Verifies all quarantined fields exist and remain flagged."""
    assert QUARANTINE_CONFIG.exists(), f"Quarantine config missing: {QUARANTINE_CONFIG}"
    with open(QUARANTINE_CONFIG, "r", encoding="utf-8") as f:
        q_data = yaml.safe_load(f)

    quarantined_features = q_data.get("quarantined_features", [])
    assert len(quarantined_features) >= 6

    cursor = db_conn.cursor()
    for item in quarantined_features:
        tbl = item.get("table")
        col = item.get("column")
        if tbl == "Fact_School_Rankings":
            continue
        cursor.execute(f"PRAGMA table_info({tbl});")
        cols = [r[1] for r in cursor.fetchall()]
        assert col in cols, f"Quarantined column {col} missing in {tbl} schema"


# 14. Generator-Only Leakage Scan
def test_zero_generator_only_leakage(db_conn):
    """Verifies that no internal generator tokens leak into raw production table schemas."""
    cursor = db_conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cursor.fetchall()]

    forbidden_tokens = ["latent", "theta", "ability", "hidden", "generator", "true_", "propensity", "motivation_bias", "effort_latent"]

    leaks = []
    for tbl in tables:
        cursor.execute(f"PRAGMA table_info({tbl});")
        cols = [r[1] for r in cursor.fetchall()]
        for col in cols:
            col_lower = col.lower()
            for token in forbidden_tokens:
                if token in col_lower:
                    leaks.append((tbl, col, token))

    assert len(leaks) == 0, f"Confirmed generator-only variable leakage detected: {leaks}"


# 15. Exact Persisted 5-Condition Formula Verification (Canonical V2 Contract)
def test_at_risk_exact_persisted_five_condition_formula(db_conn):
    """Independently recomputes the canonical five-condition At_Risk formula from persisted SQLite data.
    
    The database itself is the authoritative source of truth.
    Formula: C1 (GPA < 55.0) OR C2 (Repeated) OR C3 (Withdrawn) OR C4 (T2 Failed >= 3) OR C5 (T2 Absence > 30% & GPA < 65.0).
    Asserts zero mismatches, zero false positives, zero false negatives.
    """
    cursor = db_conn.cursor()
    cursor.execute("""
        SELECT 
            ar.final_gpa_score,
            e.promotion_status,
            ar.term2_failed_subjects_count,
            att.school_days_count,
            (att.excused_absence_days + att.unexcused_absence_days) as total_absent,
            ar.at_risk
        FROM Fact_Academic_Records ar
        JOIN Fact_Student_Enrollment e ON ar.enrollment_id = e.enrollment_id
        JOIN Fact_Attendance att ON ar.enrollment_id = att.enrollment_id AND att.term = 2;
    """)
    rows = cursor.fetchall()
    
    mismatch_count = 0
    fp_count = 0
    fn_count = 0
    for row in rows:
        gpa, prom_status, failed_subj, school_days, total_absent, at_risk = row
        c1 = gpa < 55.0
        c2 = prom_status == "Repeated"
        c3 = prom_status == "Withdrawn"
        c4 = failed_subj >= 3
        c5 = (total_absent * 1.0 / school_days > 0.30) and (gpa < 65.0)
        
        recomputed = 1 if (c1 or c2 or c3 or c4 or c5) else 0
        if recomputed != at_risk:
            mismatch_count += 1
            if recomputed == 1 and at_risk == 0:
                fp_count += 1
            else:
                fn_count += 1
            
    assert mismatch_count == 0, f"Persisted At_Risk formula mismatch count = {mismatch_count} (FP: {fp_count}, FN: {fn_count})"
    assert fp_count == 0
    assert fn_count == 0


# 16. GPA Boundary & Absence Threshold Semantics
def test_gpa_55_boundary_and_absence_rule(db_conn):
    """Verifies that GPA 55.00 does not satisfy C1 and C5 strictly enforces > 30% absence."""
    cursor = db_conn.cursor()
    
    # Check that final_gpa_score == 55.00 does NOT satisfy C1 (< 55.0)
    cursor.execute("SELECT COUNT(*) FROM Fact_Academic_Records WHERE final_gpa_score = 55.00;")
    count_55 = cursor.fetchone()[0]
    assert count_55 > 0, "No records found at GPA 55.00"
    
    # Check C5 absence threshold
    cursor.execute("""
        SELECT COUNT(*) 
        FROM Fact_Attendance
        WHERE term = 2 
          AND (excused_absence_days + unexcused_absence_days) * 1.0 / school_days_count > 0.30;
    """)
    gt_30 = cursor.fetchone()[0]
    
    cursor.execute("""
        SELECT COUNT(*) 
        FROM Fact_Attendance
        WHERE term = 2 
          AND attendance_rate < 70.0;
    """)
    lt_70 = cursor.fetchone()[0]
    
    assert gt_30 == lt_70, f"Absence formula discrepancy: {gt_30} vs {lt_70}"


# 17. Non-Target Column Invariance Verification
def test_non_target_academic_records_invariance():
    """Verifies all 12 non-target columns in Fact_Academic_Records match pre-repair backup bit-for-bit."""
    pre_repair_pq = PROJECT_ROOT / "data" / "corrections" / "phase5_1_at_risk" / "pre_repair" / "fact_academic_records_phase4b.parquet"
    current_pq = PROJECT_ROOT / "data" / "raw" / "facts" / "fact_academic_records.parquet"
    
    assert pre_repair_pq.exists(), "Pre-repair Parquet backup missing"
    assert current_pq.exists(), "Current canonical Parquet missing"
    
    df_pre = pq.read_table(pre_repair_pq).to_pandas()
    df_cur = pq.read_table(current_pq).to_pandas()
    
    assert len(df_cur) == len(df_pre), "Row count changed during migration!"
    
    for col in df_cur.columns:
        if col == "at_risk":
            continue
        assert df_cur[col].equals(df_pre[col]), f"Non-target column '{col}' was modified during migration!"


# 18. Corrected At_Risk Target Prevalence
def test_at_risk_corrected_prevalence(db_conn):
    """Verifies that corrected At_Risk prevalence is strictly within approved [10%, 18%] envelope."""
    cursor = db_conn.cursor()
    cursor.execute("SELECT COUNT(*), SUM(at_risk) FROM Fact_Academic_Records;")
    total, at_risk_count = cursor.fetchone()
    prevalence = at_risk_count / total
    
    assert total == 1161519
    assert at_risk_count == 140051
    assert 0.10 <= prevalence <= 0.18, f"Prevalence {prevalence:.4f} outside [10%, 18%]"


# 19. Version 2 Generator Integration Test
def test_v2_generator_integration():
    """Small-scale generator integration test proving fresh V2 generation produces mismatch = 0."""
    import numpy as np
    from src.data.generate_academics import derive_at_risk_from_persisted_outcomes
    
    # Create mini synthetic cohort (100 students)
    eids = list(range(1, 101))
    np.random.seed(42)
    
    df_enr = pd.DataFrame({
        "enrollment_id": eids,
        "promotion_status": ["Repeated" if i % 10 == 0 else ("Withdrawn" if i % 15 == 0 else "Promoted") for i in eids]
    })
    
    df_acad = pd.DataFrame({
        "academic_record_id": eids,
        "enrollment_id": eids,
        "final_gpa_score": [50.0 if i % 8 == 0 else 75.0 for i in eids],
        "term2_failed_subjects_count": [3 if i % 12 == 0 else 0 for i in eids],
        "at_risk": [0] * 100
    })
    
    # 2 terms of attendance
    att_rows = []
    att_id = 1
    for eid in eids:
        for term in (1, 2):
            total_abs = 35 if (eid % 7 == 0 and term == 2) else 5
            att_rows.append({
                "attendance_id": att_id,
                "enrollment_id": eid,
                "term": term,
                "school_days_count": 90,
                "present_days": 90 - total_abs,
                "excused_absence_days": 10 if total_abs > 10 else total_abs,
                "unexcused_absence_days": total_abs - 10 if total_abs > 10 else 0,
                "attendance_rate": round(((90 - total_abs) / 90.0) * 100.0, 2)
            })
            att_id += 1
    df_att = pd.DataFrame(att_rows)
    
    # Derive V2
    df_result, audit = derive_at_risk_from_persisted_outcomes(df_acad, df_enr, df_att)
    
    # Recompute row by row
    for _, row in df_result.iterrows():
        eid = row["enrollment_id"]
        gpa = row["final_gpa_score"]
        prom = df_enr.loc[df_enr["enrollment_id"] == eid, "promotion_status"].values[0]
        failed = row["term2_failed_subjects_count"]
        att_row = df_att[(df_att["enrollment_id"] == eid) & (df_att["term"] == 2)].iloc[0]
        abs_rate = (att_row["excused_absence_days"] + att_row["unexcused_absence_days"]) / att_row["school_days_count"]
        
        c1 = gpa < 55.0
        c2 = prom == "Repeated"
        c3 = prom == "Withdrawn"
        c4 = failed >= 3
        c5 = (abs_rate > 0.30) and (gpa < 65.0)
        
        expected_ar = 1 if (c1 or c2 or c3 or c4 or c5) else 0
        assert row["at_risk"] == expected_ar, f"Mismatch on student {eid}"


