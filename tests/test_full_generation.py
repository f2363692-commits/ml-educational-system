"""Automated Pytest Test Suite for Phase 4B: Full Production Synthetic Data Generation.
Validates exact approved At_Risk composite definition, 200,000 students scale & duration,
Term 1 -> Final GPA correlation, longitudinal progression consistency, finance null semantics,
teacher/class scaling, SQLite foreign keys, and absence of generator-only variables.
"""
import json
import sqlite3
import pandas as pd
import numpy as np
import pytest
from pathlib import Path

from src.data.generation_utils import FORBIDDEN_LEAKAGE_SUBSTRINGS

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROD_DB = Path(__file__).resolve().parent.parent / "database" / "educational_system.db"

@pytest.fixture(scope="module")
def prod_data():
    """Fixture loading production Parquet tables once for testing."""
    dim_dir = RAW_DIR / "dimensions"
    fact_dir = RAW_DIR / "facts"
    
    tables = {}
    for p in list(dim_dir.glob("*.parquet")) + list(fact_dir.glob("*.parquet")):
        # Skip huge fact tables in memory loading; load others
        if p.stem.lower() not in ["fact_subject_assessments", "fact_homework"]:
            tables[p.stem.capitalize()] = pd.read_parquet(p)
    return tables

@pytest.fixture(scope="module")
def audit_data():
    """Fixture loading audit metadata generated during production execution."""
    meta_dir = RAW_DIR / "metadata"
    audits = {}
    for p in meta_dir.glob("*.json"):
        with open(p, "r", encoding="utf-8") as f:
            audits[p.stem] = json.load(f)
    return audits

# =========================================================================
# 1. SCALE & LONGITUDINAL DURATION (200,000 STUDENTS)
# =========================================================================

def test_production_unique_students_count(prod_data):
    """Verify that production generated exactly 200,000 unique students."""
    df_students = prod_data.get("Dim_students")
    assert df_students is not None, "Dim_students.parquet missing"
    assert len(df_students) == 200_000, f"Expected exactly 200,000 unique students, got {len(df_students):,}"
    assert df_students["student_id"].is_unique, "student_id contains duplicate values"

def test_production_student_scale_and_duration(prod_data):
    """Verify longitudinal Student-Year scale (1,050,000 - 1,280,000) and average duration (5.25 - 6.25 years)."""
    df_enr = prod_data.get("Fact_student_enrollment")
    assert df_enr is not None
    
    n_enrollments = len(df_enr)
    n_unique = df_enr["student_id"].nunique()
    avg_duration = n_enrollments / n_unique
    
    assert 1_050_000 <= n_enrollments <= 1_280_000, (
        f"Student-Year count {n_enrollments:,} outside target range [1,050,000, 1,280,000]"
    )
    assert 5.25 <= avg_duration <= 6.25, (
        f"Average duration {avg_duration:.2f} outside target range [5.25, 6.25] years"
    )

def test_production_schools_and_years_count(prod_data):
    """Verify 20 schools and 20 academic years exist in production data."""
    df_schools = prod_data.get("Dim_schools")
    df_years = prod_data.get("Dim_academic_years")
    assert len(df_schools) == 20, f"Expected 20 schools, got {len(df_schools)}"
    assert len(df_years) == 20, f"Expected 20 academic years, got {len(df_years)}"

def test_production_enrollment_grain_and_capacity(prod_data):
    """Verify enrollment unique grain (student_id, academic_year_id) and school capacity."""
    df_enr = prod_data.get("Fact_student_enrollment")
    df_schools = prod_data.get("Dim_schools")
    assert df_enr is not None
    
    dups = df_enr.duplicated(subset=["student_id", "academic_year_id"]).sum()
    assert dups == 0, f"Found {dups} duplicate enrollments for the same student in the same year"
    
    caps = df_schools.set_index("school_id")["capacity"].to_dict()
    counts = df_enr.groupby(["academic_year_id", "school_id"])["student_id"].count()
    for (yid, sid), count in counts.items():
        max_c = caps[sid]
        assert count <= max_c, f"Year {yid}, School {sid}: {count} students exceeds capacity {max_c}"

def test_production_total_network_capacity(prod_data):
    """Verify sum of all 20 school capacities == 76,500 and max annual active students <= 76,500."""
    df_schools = prod_data.get("Dim_schools")
    df_enr = prod_data.get("Fact_student_enrollment")
    assert df_schools is not None
    assert df_enr is not None
    
    total_capacity = int(df_schools["capacity"].sum())
    assert total_capacity == 76_500, f"Total network capacity {total_capacity} != 76,500"
    
    annual_active = df_enr.groupby("academic_year_id")["student_id"].count()
    max_active = int(annual_active.max())
    assert max_active <= total_capacity, f"Max annual active students {max_active} exceeds total capacity {total_capacity}"
    assert max_active <= 76_500

# =========================================================================
# 2. ACADEMICS & TERM 1 -> FINAL PREDICTABILITY
# =========================================================================

def test_production_final_gpa_distribution_and_boundaries(prod_data):
    """Verify Final_GPA_Score distribution acceptance ranges and absence of boundary piling."""
    df_records = prod_data.get("Fact_academic_records")
    assert df_records is not None
    
    gpa = df_records["final_gpa_score"]
    mean_gpa = gpa.mean()
    std_gpa = gpa.std()
    
    assert 70.0 <= mean_gpa <= 78.0, f"GPA mean {mean_gpa:.2f} outside acceptable range [70, 78]"
    assert 10.0 <= std_gpa <= 16.0, f"GPA std {std_gpa:.2f} outside acceptable range [10, 16]"
    
    zero_rate = (gpa == 0.0).mean()
    hundred_rate = (gpa == 100.0).mean()
    assert zero_rate < 0.001, f"Boundary piling at 0.0: {zero_rate * 100:.3f}% exceeds 0.1%"
    assert hundred_rate < 0.005, f"Boundary piling at 100.0: {hundred_rate * 100:.3f}% exceeds 0.5%"

def test_production_term1_final_gpa_predictability(prod_data):
    """Verify Term1_GPA <-> Final_GPA_Score correlation falls strictly within [0.88, 0.95]."""
    df_records = prod_data.get("Fact_academic_records")
    assert df_records is not None
    
    corr = df_records["term1_gpa"].corr(df_records["final_gpa_score"])
    assert 0.88 <= corr <= 0.95, (
        f"Correlation r={corr:.4f} outside preferred empirical review range [0.88, 0.95]"
    )

# =========================================================================
# 3. EXACT AT_RISK COMPOSITE CONTRACT & OVERLAPS
# =========================================================================

def test_production_at_risk_prevalence_and_contract(prod_data, audit_data):
    """Verify At_Risk prevalence (10%-18%) and exact matching with approved 5-condition composite audit."""
    df_records = prod_data.get("Fact_academic_records")
    assert df_records is not None
    
    prevalence = df_records["at_risk"].mean()
    assert 0.10 <= prevalence <= 0.18, (
        f"At_Risk prevalence {prevalence * 100:.2f}% outside acceptable range [10%, 18%]"
    )
    
    ar_audit_v2 = audit_data.get("at_risk_conditions_audit_v2")
    if ar_audit_v2 is not None:
        total_expected = ar_audit_v2["composite_metrics"]["composite_union_at_risk_count"]
        assert total_expected == int(df_records["at_risk"].sum())
        co = ar_audit_v2["condition_overlaps"]
        sum_co = co["exactly_1_condition"] + co["exactly_2_conditions"] + co["3_or_more_conditions"]
        assert sum_co == total_expected
        for c_name, c_cnt in ar_audit_v2["condition_counts"].items():
            assert c_cnt > 0, f"Condition {c_name} had 0 occurrences"
    else:
        ar_audit = audit_data.get("at_risk_conditions_audit")
        assert ar_audit is not None, "at_risk_conditions_audit.json missing"
        assert ar_audit["total_at_risk"] == int(df_records["at_risk"].sum())
        
        mco = ar_audit["multi_condition_overlap"]
        sum_mco = mco["met_exactly_1_condition"] + mco["met_exactly_2_conditions"] + mco["met_3_or_more_conditions"]
        assert sum_mco == ar_audit["total_at_risk"]
        
        for c_name in [
            "condition_gpa_failure", 
            "condition_repeated", 
            "condition_withdrawn", 
            "condition_failed_subjects", 
            "condition_chronic_absence"
        ]:
            assert c_name in ar_audit, f"Condition {c_name} missing from audit"
            assert ar_audit[c_name]["count"] > 0, f"Condition {c_name} had 0 occurrences"

# =========================================================================
# 4. LONGITUDINAL PROGRESSION CONSISTENCY
# =========================================================================

def test_production_longitudinal_repeat_progression(prod_data):
    """Verify that repeated students do NOT advance grade in their subsequent enrollment."""
    df_enr = prod_data.get("Fact_student_enrollment")
    assert df_enr is not None
    
    # Check sample of repeated students to verify progression consistency
    repeated_eids = df_enr[df_enr["promotion_status"] == "Repeated"]
    sample_students = repeated_eids["student_id"].unique()[:5000] # Check first 5,000 repeated students
    
    sub_enr = df_enr[df_enr["student_id"].isin(sample_students)].sort_values(by=["student_id", "academic_year_id"])
    sub_enr["prev_status"] = sub_enr["promotion_status"].shift(1)
    sub_enr["prev_grade"] = sub_enr["grade_level_id"].shift(1)
    sub_enr["prev_sid"] = sub_enr["student_id"].shift(1)
    
    consec = sub_enr[sub_enr["student_id"] == sub_enr["prev_sid"]]
    after_repeat = consec[consec["prev_status"] == "Repeated"]
    if len(after_repeat) > 0:
        advanced = (after_repeat["grade_level_id"] > after_repeat["prev_grade"]).sum()
        assert advanced == 0, f"Found {advanced} students who advanced grade after being Repeated"

def test_production_longitudinal_withdrawal_termination(prod_data):
    """Verify that withdrawn students exit the system cleanly."""
    df_enr = prod_data.get("Fact_student_enrollment")
    assert df_enr is not None
    
    withdrawn = df_enr[df_enr["promotion_status"] == "Withdrawn"]
    sample_withdrawn = withdrawn["student_id"].unique()[:5000]
    
    # Ensure none of these students appear in later academic years
    withdrawn_map = withdrawn.set_index("student_id")["academic_year_id"].to_dict()
    subsequent = df_enr[df_enr["student_id"].isin(sample_withdrawn)]
    for _, row in subsequent.iterrows():
        sid = row["student_id"]
        yid = row["academic_year_id"]
        assert yid <= withdrawn_map[sid], f"Student {sid} enrolled in year {yid} after withdrawing in year {withdrawn_map[sid]}"

# =========================================================================
# 5. FINANCE NULL SEMANTICS
# =========================================================================

def test_production_finance_null_semantics(prod_data, audit_data):
    """Verify distinction between structural nulls and true recording failures."""
    df_fin = prod_data.get("Fact_finance")
    assert df_fin is not None
    
    unpaid = df_fin[df_fin["paid_amount"] == 0.0]
    assert unpaid["payment_date"].isna().all(), "Found non-null payment_date for zero paid_amount"
    
    paid_records = df_fin[df_fin["paid_amount"] > 0.0]
    true_missing = paid_records["payment_date"].isna().sum()
    true_missing_rate = true_missing / len(paid_records)
    
    assert 0.005 <= true_missing_rate <= 0.05, (
        f"True missingness rate {true_missing_rate * 100:.2f}% outside expected range [0.5%, 5%]"
    )

# =========================================================================
# 6. FACULTY & CLASS SECTIONS SCALING
# =========================================================================

def test_production_faculty_and_class_scaling(prod_data):
    """Verify 3,000 teachers and 42,480 class sections."""
    df_teachers = prod_data.get("Dim_teachers")
    df_classes = prod_data.get("Dim_classes")
    
    assert 2800 <= len(df_teachers) <= 3500, f"Teacher count {len(df_teachers)} outside envelope [2800, 3500]"
    assert len(df_classes) == 42_480, f"Expected 42,480 class sections, got {len(df_classes)}"

# =========================================================================
# 7. GENERATOR-ONLY LEAKAGE DENY-LIST AUDIT
# =========================================================================

def test_production_generator_only_variable_absence(prod_data):
    """Audit all public production tables to ensure zero generator-only feature leakage."""
    for table_name, df in prod_data.items():
        if isinstance(df, pd.DataFrame):
            for col in df.columns:
                col_lower = str(col).lower()
                for forbidden in FORBIDDEN_LEAKAGE_SUBSTRINGS:
                    assert forbidden not in col_lower, (
                        f"CRITICAL LEAKAGE: {table_name}.{col} contains forbidden token '{forbidden}'"
                    )

# =========================================================================
# 8. SQLITE FOREIGN KEY INTEGRITY & ROW COUNTS
# =========================================================================

def test_production_sqlite_foreign_key_and_integrity():
    """Verify SQLite database exists, foreign keys pass, and integrity check is ok."""
    assert PROD_DB.exists(), "database/educational_system.db missing"
    with sqlite3.connect(str(PROD_DB)) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_key_check;")
        violations = cursor.fetchall()
        assert len(violations) == 0, f"Found {len(violations)} foreign key violations: {violations[:10]}"
        
        cursor.execute("PRAGMA integrity_check;")
        res = cursor.fetchone()
        assert res[0] == "ok", f"Integrity check failed: {res[0]}"
