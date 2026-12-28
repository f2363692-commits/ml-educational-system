"""Automated Pytest Test Suite for Phase 4A.1: Pilot Scientific Contract Correction.
Validates exact approved At_Risk composite definition, student scale & duration,
Term 1 -> Final GPA correlation, longitudinal progression consistency, finance null semantics,
teacher/class scaling, and school subject heterogeneity.
"""
import json
import sqlite3
import pandas as pd
import numpy as np
import pytest
from pathlib import Path

from src.data.generation_utils import FORBIDDEN_LEAKAGE_SUBSTRINGS

PILOT_DIR = Path(__file__).resolve().parent.parent / "data" / "pilot"
PILOT_DB = Path(__file__).resolve().parent.parent / "database" / "educational_system_pilot.db"

@pytest.fixture(scope="module")
def pilot_data():
    """Fixture loading pilot Parquet tables once for testing."""
    dim_dir = PILOT_DIR / "dimensions"
    fact_dir = PILOT_DIR / "facts"
    
    tables = {}
    for p in list(dim_dir.glob("*.parquet")) + list(fact_dir.glob("*.parquet")):
        tables[p.stem.capitalize()] = pd.read_parquet(p)
    return tables

@pytest.fixture(scope="module")
def audit_data():
    """Fixture loading audit metadata generated during pilot execution."""
    meta_dir = PILOT_DIR / "metadata"
    audits = {}
    for p in meta_dir.glob("*.json"):
        with open(p, "r", encoding="utf-8") as f:
            audits[p.stem] = json.load(f)
    return audits

# =========================================================================
# 1. SCALE & LONGITUDINAL DURATION
# =========================================================================

def test_pilot_unique_students_count(pilot_data):
    """Verify that pilot generated exactly 10,000 unique students."""
    df_students = pilot_data.get("Dim_students")
    assert df_students is not None, "Dim_students.parquet missing"
    assert len(df_students) == 10_000, f"Expected exactly 10,000 unique students, got {len(df_students)}"
    assert df_students["student_id"].is_unique, "student_id contains duplicate values"

def test_pilot_student_scale_and_duration(pilot_data):
    """Verify longitudinal Student-Year scale (52,500 - 64,000) and average duration (5.25 - 6.25 years)."""
    df_enr = pilot_data.get("Fact_student_enrollment")
    assert df_enr is not None
    
    n_enrollments = len(df_enr)
    n_unique = df_enr["student_id"].nunique()
    avg_duration = n_enrollments / n_unique
    
    assert 52_500 <= n_enrollments <= 64_000, (
        f"Student-Year count {n_enrollments:,} outside target range [52,500, 64,000]"
    )
    assert 5.25 <= avg_duration <= 6.25, (
        f"Average duration {avg_duration:.2f} outside target range [5.25, 6.25] years"
    )

def test_pilot_schools_and_years_count(pilot_data):
    """Verify 20 schools and 20 academic years exist in pilot data."""
    df_schools = pilot_data.get("Dim_schools")
    df_years = pilot_data.get("Dim_academic_years")
    assert len(df_schools) == 20, f"Expected 20 schools, got {len(df_schools)}"
    assert len(df_years) == 20, f"Expected 20 academic years, got {len(df_years)}"

def test_pilot_enrollment_grain_and_capacity(pilot_data):
    """Verify enrollment unique grain (student_id, academic_year_id) and school capacity."""
    df_enr = pilot_data.get("Fact_student_enrollment")
    df_schools = pilot_data.get("Dim_schools")
    assert df_enr is not None
    
    # 1. Grain uniqueness: one row per student per academic year
    dups = df_enr.duplicated(subset=["student_id", "academic_year_id"]).sum()
    assert dups == 0, f"Found {dups} duplicate enrollments for the same student in the same year"
    
    # 2. School capacity check
    caps = df_schools.set_index("school_id")["capacity"].to_dict()
    counts = df_enr.groupby(["academic_year_id", "school_id"])["student_id"].count()
    for (yid, sid), count in counts.items():
        max_c = caps[sid]
        assert count <= max_c, f"Year {yid}, School {sid}: {count} students exceeds capacity {max_c}"

def test_pilot_total_network_capacity(pilot_data):
    """Verify sum of all 20 school capacities == 76,500 and max annual active students <= 76,500."""
    df_schools = pilot_data.get("Dim_schools")
    df_enr = pilot_data.get("Fact_student_enrollment")
    assert df_schools is not None
    assert df_enr is not None
    
    total_capacity = int(df_schools["capacity"].sum())
    assert total_capacity == 76_500, f"Total network capacity {total_capacity} != 76,500"
    
    # Active students per academic year
    annual_active = df_enr.groupby("academic_year_id")["student_id"].count()
    max_active = int(annual_active.max())
    assert max_active <= total_capacity, f"Max annual active students {max_active} exceeds total capacity {total_capacity}"
    assert max_active <= 76_500

# =========================================================================
# 2. ACADEMICS & TERM 1 -> FINAL PREDICTABILITY
# =========================================================================

def test_pilot_final_gpa_distribution_and_boundaries(pilot_data):
    """Verify Final_GPA_Score distribution acceptance ranges and absence of boundary piling."""
    df_records = pilot_data.get("Fact_academic_records")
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

def test_pilot_term1_final_gpa_predictability(pilot_data):
    """Verify Term1_GPA <-> Final_GPA_Score correlation falls strictly within [0.88, 0.95]."""
    df_records = pilot_data.get("Fact_academic_records")
    assert df_records is not None
    
    corr = df_records["term1_gpa"].corr(df_records["final_gpa_score"])
    assert 0.88 <= corr <= 0.95, (
        f"Correlation r={corr:.4f} outside preferred empirical review range [0.88, 0.95]"
    )

# =========================================================================
# 3. EXACT AT_RISK COMPOSITE CONTRACT & OVERLAPS
# =========================================================================

def test_pilot_at_risk_prevalence_and_contract(pilot_data, audit_data):
    """Verify At_Risk prevalence (10%-18%) and exact matching with approved 5-condition composite audit."""
    df_records = pilot_data.get("Fact_academic_records")
    assert df_records is not None
    
    prevalence = df_records["at_risk"].mean()
    assert 0.10 <= prevalence <= 0.18, (
        f"At_Risk prevalence {prevalence * 100:.2f}% outside acceptable range [10%, 18%]"
    )
    
    # Audit verification
    ar_audit = audit_data.get("at_risk_conditions_audit")
    assert ar_audit is not None, "at_risk_conditions_audit.json missing"
    assert ar_audit["total_at_risk"] == int(df_records["at_risk"].sum())
    
    # Check multi-condition partition sum matches total At_Risk
    mco = ar_audit["multi_condition_overlap"]
    sum_mco = mco["met_exactly_1_condition"] + mco["met_exactly_2_conditions"] + mco["met_3_or_more_conditions"]
    assert sum_mco == ar_audit["total_at_risk"]
    
    # Check that individual conditions exist and contribute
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
# 4. LONGITUDINAL PROGRESSION CONSISTENCY (REPEAT, WITHDRAW, GRADUATE)
# =========================================================================

def test_pilot_longitudinal_repeat_progression(pilot_data):
    """Verify that repeated students do NOT advance grade in their subsequent enrollment."""
    df_enr = pilot_data.get("Fact_student_enrollment")
    assert df_enr is not None
    
    # Sort enrollments chronologically per student
    df_sorted = df_enr.sort_values(by=["student_id", "academic_year_id"]).reset_index(drop=True)
    
    # For each student, check consecutive year transitions
    df_sorted["prev_student_id"] = df_sorted["student_id"].shift(1)
    df_sorted["prev_status"] = df_sorted["promotion_status"].shift(1)
    df_sorted["prev_grade"] = df_sorted["grade_level_id"].shift(1)
    
    consecutive = df_sorted[df_sorted["student_id"] == df_sorted["prev_student_id"]]
    after_repeat = consecutive[consecutive["prev_status"] == "Repeated"]
    
    if len(after_repeat) > 0:
        advanced_after_repeat = (after_repeat["grade_level_id"] > after_repeat["prev_grade"]).sum()
        assert advanced_after_repeat == 0, (
            f"Found {advanced_after_repeat} students who advanced grade level after being Repeated!"
        )

def test_pilot_longitudinal_withdrawal_and_graduation_termination(pilot_data):
    """Verify that withdrawn and graduated students exit the system cleanly."""
    df_enr = pilot_data.get("Fact_student_enrollment")
    assert df_enr is not None
    
    # Grade 12 students should never advance to Grade 13
    assert (df_enr["grade_level_id"] <= 12).all(), "Found enrollments with grade_level_id > 12"
    
    # Group by student to check last observed status
    df_sorted = df_enr.sort_values(by=["student_id", "academic_year_id"])
    last_status = df_sorted.groupby("student_id").last()
    
    # Ensure students flagged as Withdrawn in a year do not have subsequent enrollments
    withdrawn_enrs = df_enr[df_enr["promotion_status"] == "Withdrawn"]
    for _, w_row in withdrawn_enrs.iterrows():
        sid = w_row["student_id"]
        yid = w_row["academic_year_id"]
        subsequent = df_enr[(df_enr["student_id"] == sid) & (df_enr["academic_year_id"] > yid)]
        assert len(subsequent) == 0, f"Student {sid} has enrollments after withdrawing in year {yid}"

# =========================================================================
# 5. FINANCE NULL SEMANTICS
# =========================================================================

def test_pilot_finance_null_semantics(pilot_data, audit_data):
    """Verify distinction between structural nulls (unpaid/waived) and true recording failures."""
    df_fin = pilot_data.get("Fact_finance")
    assert df_fin is not None
    
    # 1. Structural nulls: paid == 0.0 or unpaid status must have payment_date is null
    unpaid = df_fin[df_fin["paid_amount"] == 0.0]
    assert unpaid["payment_date"].isna().all(), "Found non-null payment_date for zero paid_amount"
    
    # 2. True missing: payment was made (> 0.0) but date is missing
    paid_records = df_fin[df_fin["paid_amount"] > 0.0]
    true_missing = paid_records["payment_date"].isna().sum()
    true_missing_rate = true_missing / len(paid_records)
    
    # Should be small recording failure rate (~1-3%)
    assert 0.005 <= true_missing_rate <= 0.05, (
        f"True missingness rate {true_missing_rate * 100:.2f}% outside expected range [0.5%, 5%]"
    )
    
    # 3. Verify audit json
    fin_audit = audit_data.get("finance_missingness_audit")
    assert fin_audit is not None
    assert fin_audit["true_missing_count"] == int(true_missing)

# =========================================================================
# 6. TEACHER & CLASS SCALING AUDIT
# =========================================================================

def test_pilot_teacher_and_class_scaling(pilot_data):
    """Verify pilot teacher count (400), active class count (4,800), and 0 empty classes."""
    df_teachers = pilot_data.get("Dim_teachers")
    df_classes = pilot_data.get("Dim_classes")
    df_enr = pilot_data.get("Fact_student_enrollment")
    df_assign = pilot_data.get("Fact_teacher_assignments")
    
    assert len(df_teachers) == 400, f"Expected 400 teachers in pilot, got {len(df_teachers)}"
    assert len(df_classes) == 4_800, f"Expected 4,800 classes in pilot, got {len(df_classes)}"
    
    # Class occupancy: every class in Dim_classes should have at least one enrolled student
    enrolled_classes = set(df_enr["class_id"].unique())
    all_classes = set(df_classes["class_id"].unique())
    empty_classes = all_classes - enrolled_classes
    assert len(empty_classes) == 0, f"Found {len(empty_classes)} empty classes in pilot data!"
    
    # Teacher assignments must only link to valid active classes
    assigned_classes = set(df_assign["class_id"].unique())
    assert assigned_classes.issubset(all_classes), "Teacher assignments reference non-existent classes"

# =========================================================================
# 7. TRANSFER DESTINATION & SCHOOL HETEROGENEITY
# =========================================================================

def test_pilot_transfer_destination_logic(pilot_data):
    """Verify transfer destination spread and rule compliance."""
    df_transfers = pilot_data.get("Fact_student_transfers")
    assert df_transfers is not None
    
    if len(df_transfers) > 0:
        # Same school transfer forbidden
        same_school = (df_transfers["from_school_id"] == df_transfers["to_school_id"]).sum()
        assert same_school == 0, f"Found {same_school} transfers where from_school == to_school"
        assert (df_transfers["transfer_timing"] == "Between_Years").all()
        
        # Check destination school distribution: not all sent to 1 school
        dest_counts = df_transfers["to_school_id"].value_counts()
        assert len(dest_counts) >= 10, "Transfers concentrated in too few destination schools"

def test_pilot_school_subject_heterogeneity(pilot_data):
    """Verify that different schools exhibit distinct subject-level domain strengths (no universal best)."""
    df_assess = pilot_data.get("Fact_subject_assessments")
    df_subj = pilot_data.get("Dim_subjects")
    df_enr = pilot_data.get("Fact_student_enrollment")
    
    # Merge assessments with subjects and enrollment
    df_merged = df_assess.merge(
        df_subj[["subject_id", "subject_category"]], on="subject_id"
    ).merge(
        df_enr[["enrollment_id", "school_id"]], on="enrollment_id"
    )
    
    # Compute mean score per school by category
    school_cat_scores = df_merged.groupby(["school_id", "subject_category"])["term_total_score"].mean().unstack()
    
    # Check that the school with the highest STEM score is NOT the school with the highest Humanities/Languages
    top_stem_school = school_cat_scores["STEM"].idxmax() if "STEM" in school_cat_scores else None
    top_lang_school = school_cat_scores["Languages"].idxmax() if "Languages" in school_cat_scores else None
    
    # Diversity check: at least 2 different schools hold the top spot in different subject categories
    top_schools = set(school_cat_scores.idxmax(axis=0).values)
    assert len(top_schools) >= 2, f"Expected heterogeneous strengths across schools, but found top dominance: {top_schools}"

# =========================================================================
# 8. RELATIONAL INTEGRITY & LEAKAGE
# =========================================================================

def test_pilot_generator_only_variable_absence(pilot_data):
    """Verify that NO generator-only latent variable appears in any exported table."""
    leaks = []
    for t_name, df in pilot_data.items():
        for col in df.columns:
            for forbidden in FORBIDDEN_LEAKAGE_SUBSTRINGS:
                if forbidden in str(col).lower():
                    leaks.append(f"{t_name}.{col}")
    assert len(leaks) == 0, f"CRITICAL LEAKAGE: Generator-only variables found: {leaks}"

def test_pilot_sqlite_foreign_key_integrity():
    """Verify SQLite pilot database foreign key integrity."""
    assert PILOT_DB.exists(), f"Pilot SQLite database missing at: {PILOT_DB}"
    with sqlite3.connect(str(PILOT_DB)) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_key_check;")
        violations = cursor.fetchall()
        assert len(violations) == 0, f"Foreign key check failed with violations: {violations}"

def test_sqlite_network_capacity_consistency(pilot_data):
    """Verify direct SQLite Dim_Schools capacity against Parquet, config, and enrollment ceiling."""
    from config.synthetic_generation_config import SYNTHETIC_SCHOOLS_SPEC, scale
    
    assert PILOT_DB.exists(), f"Pilot SQLite database missing at: {PILOT_DB}"
    with sqlite3.connect(str(PILOT_DB)) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")
        
        # 1. School count, sum, min, max
        cursor.execute("SELECT COUNT(*), SUM(capacity), MIN(capacity), MAX(capacity) FROM Dim_Schools;")
        school_count, sqlite_total_cap, min_cap, max_cap = cursor.fetchone()
        
        assert school_count == 20, f"Expected 20 schools in SQLite, got {school_count}"
        assert sqlite_total_cap == 76_500, f"Expected SQLite capacity 76,500, got {sqlite_total_cap}"
        assert min_cap >= 2_000
        assert max_cap <= 6_000
        
        # 2. SQLite capacity sum equals Parquet capacity sum
        df_schools = pilot_data.get("Dim_schools")
        parquet_total_cap = int(df_schools["capacity"].sum())
        assert sqlite_total_cap == parquet_total_cap, (
            f"SQLite total ({sqlite_total_cap}) != Parquet total ({parquet_total_cap})"
        )
        
        # 3. SQLite capacity sum equals config capacity sum
        config_total_cap = int(sum(s["capacity"] for s in SYNTHETIC_SCHOOLS_SPEC))
        assert sqlite_total_cap == config_total_cap == scale.total_network_capacity == 76_500
        
        # 4. Max annual enrollment <= 76_500
        cursor.execute("""
            SELECT MAX(cnt) FROM (
                SELECT COUNT(*) as cnt 
                FROM Fact_Student_Enrollment 
                GROUP BY academic_year_id
            );
        """)
        max_annual = cursor.fetchone()[0]
        assert max_annual <= 76_500, f"Max annual enrollment {max_annual} exceeds 76,500"
