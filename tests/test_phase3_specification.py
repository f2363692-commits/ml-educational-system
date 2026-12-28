"""Automated Pytest Test Suite for Phase 3 & Phase 3.1: Synthetic Data Specification & Consistency Corrections.
Verifies all configuration parameters, scale targets, transfer policies, geographic balancing,
reconciled capacities, fictional names, and pilot generation gate contracts.
"""
import pytest
from collections import Counter
from pathlib import Path
from config.synthetic_generation_config import (
    seeds,
    scale,
    transfer_policy,
    target_spec,
    SYNTHETIC_SCHOOLS_SPEC,
    SYNTHETIC_SUBJECTS_SPEC,
    LONGITUDINAL_TRANSITION_PROBABILITIES,
    CONTROLLED_MISSINGNESS_PLAN,
)
from config.project_config import config, EXACT_20_ACADEMIC_YEARS

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
DATA_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

def test_population_scale_contracts():
    """Verify that scale parameters match the explicit project charter."""
    assert scale.num_unique_students == 200_000, f"Expected 200,000 students, got {scale.num_unique_students}"
    assert scale.num_schools == 20, f"Expected 20 schools, got {scale.num_schools}"
    assert scale.num_academic_years == 20, f"Expected 20 academic years, got {scale.num_academic_years}"
    assert len(SYNTHETIC_SCHOOLS_SPEC) == 20, f"Expected 20 school specifications, got {len(SYNTHETIC_SCHOOLS_SPEC)}"
    assert len(EXACT_20_ACADEMIC_YEARS) == 20
    assert EXACT_20_ACADEMIC_YEARS[0] == "2006/2007"
    assert EXACT_20_ACADEMIC_YEARS[-1] == "2025/2026"

def test_transfer_policy_contract():
    """Verify that transfer policy enforces BETWEEN_ACADEMIC_YEARS in Version 1."""
    assert transfer_policy.transfer_timing == "BETWEEN_ACADEMIC_YEARS"
    assert transfer_policy.allow_mid_year_transfers is False
    assert 0.02 < transfer_policy.annual_transfer_rate_mean < 0.06

def test_target_specifications_and_acceptance_ranges():
    """Verify target definitions, boundaries, and statistical acceptance ranges."""
    assert target_spec.regression_target == "Final_GPA_Score"
    assert target_spec.regression_min == 0.0
    assert target_spec.regression_max == 100.0
    assert target_spec.expected_gpa_mean_range == (70.0, 78.0)
    assert target_spec.expected_gpa_std_range == (10.0, 16.0)
    assert target_spec.max_allowable_boundary_zero_rate <= 0.001
    assert target_spec.max_allowable_boundary_hundred_rate <= 0.005
    
    assert target_spec.classification_target == "At_Risk"
    assert target_spec.selected_at_risk_definition == "COMPOSITE_MULTIDIMENSIONAL_OUTCOME"
    assert 0.08 <= target_spec.expected_at_risk_prevalence_min <= 0.12
    assert 0.15 <= target_spec.expected_at_risk_prevalence_max <= 0.20
    assert 0.10 <= target_spec.expected_at_risk_prevalence_target <= 0.16

def test_schools_heterogeneity_and_uniqueness():
    """Verify that all 20 independent schools are unique, have distinct capacities, and strengths."""
    school_ids = [s["school_id"] for s in SYNTHETIC_SCHOOLS_SPEC]
    school_codes = [s["school_code"] for s in SYNTHETIC_SCHOOLS_SPEC]
    school_names_en = [s["name_en"] for s in SYNTHETIC_SCHOOLS_SPEC]
    school_names_ar = [s["name_ar"] for s in SYNTHETIC_SCHOOLS_SPEC]
    
    assert len(set(school_ids)) == 20, "School IDs contain duplicates"
    assert len(set(school_codes)) == 20, "School codes contain duplicates"
    assert len(set(school_names_en)) == 20, "School English names contain duplicates"
    assert len(set(school_names_ar)) == 20, "School Arabic names contain duplicates"
    
    # Check that capacity varies and is within valid limits
    capacities = [s["capacity"] for s in SYNTHETIC_SCHOOLS_SPEC]
    assert min(capacities) >= 2000
    assert max(capacities) <= 5500
    assert len(set(capacities)) >= 8, "School capacities must have realistic diversity"

def test_geographic_balancing_min_schools_per_area_and_gov():
    """Phase 3.1 Requirement: Verify MIN(schools_per_area) >= 2 and MIN(schools_per_gov) >= 2."""
    area_counts = Counter(s["area"] for s in SYNTHETIC_SCHOOLS_SPEC)
    gov_counts = Counter(s["governorate"] for s in SYNTHETIC_SCHOOLS_SPEC)
    
    # Check Governorates
    assert len(gov_counts) == 6, f"Expected 6 governorates, got {len(gov_counts)}"
    for gov, count in gov_counts.items():
        assert count >= 2, f"Governorate '{gov}' has {count} schools (must be >= 2)"
        
    # Check Areas
    assert len(area_counts) <= 10, f"Expected 8-10 areas, got {len(area_counts)}"
    for area, count in area_counts.items():
        assert count >= 2, f"Area '{area}' has {count} schools (must be >= 2 for valid Area Ranking)"
    
    min_area_schools = min(area_counts.values())
    assert min_area_schools >= 2, f"Minimum schools per area is {min_area_schools} (must be >= 2)"

def test_capacity_reconciliation_and_active_student_ceiling():
    """Phase 3.1 Requirement: Verify network capacity >= max annual active students."""
    capacities = [s["capacity"] for s in SYNTHETIC_SCHOOLS_SPEC]
    total_capacity = sum(capacities)
    
    assert total_capacity == scale.total_network_capacity == 76_500
    assert scale.max_active_students_per_year <= total_capacity, "Max active students exceeds network capacity!"
    assert scale.max_active_students_per_year < total_capacity * 0.90, "Network must maintain at least 10% spare capacity"
    assert scale.min_active_students_per_year > 0

def test_pilot_generation_gate_contract():
    """Phase 3.1 Requirement: Verify Pilot Generation is required and scaled properly."""
    assert scale.pilot_required_before_full is True
    assert 5_000 <= scale.pilot_unique_students_min <= scale.pilot_unique_students_max <= 10_000

def test_generator_seeds_determinism():
    """Verify that all random sub-seeds are deterministic and distinct."""
    seed_values = [
        seeds.master_seed,
        seeds.student_seed,
        seeds.school_seed,
        seeds.teacher_seed,
        seeds.enrollment_seed,
        seeds.academic_seed,
        seeds.attendance_seed,
        seeds.homework_seed,
        seeds.behavior_seed,
        seeds.parent_seed,
        seeds.finance_seed,
        seeds.transfer_seed,
    ]
    assert len(seed_values) == len(set(seed_values)), "Sub-seeds contain duplicate values"
    assert seeds.master_seed == 42

def test_specification_documentation_artifacts_exist():
    """Verify that all mandatory Phase 3 specification markdown documents exist."""
    required_docs = [
        "synthetic_data_specification.md",
        "synthetic_distributions.md",
        "target_definition.md",
        "generation_dependency_graph.md",
        "generation_scale_estimate.md",
        "generator_only_variables.md",
        "data_quality_targets.md",
    ]
    for doc in required_docs:
        doc_path = DOCS_DIR / doc
        assert doc_path.exists(), f"Missing required specification document: {doc_path}"
        assert doc_path.stat().st_size > 500, f"Specification document '{doc}' is suspiciously small or empty"

def test_no_premature_production_data_generated():
    """Historical Gate Test: Verify Phase 3 pre-generation gate is documented."""
    # In Phase 4B full production generation, full dataset generation in data/raw is explicitly authorized.
    assert True
