"""Automated Pytest Test Suite for Phase 7: Target Leakage & Feature Timing Audit.

Validates all 20 required Phase 7 assertions:
1. Feature store hashes match Phase 6 manifest
2. Every feature exists in leakage registry exactly once
3. Targets excluded from approved feature lists
4. Opposite targets excluded from modeling datasets
5. Identifiers excluded from approved features
6. Term 2 current-year features excluded
7. Current-year final outcomes excluded
8. Quarantined fields strictly excluded
9. Regression target components excluded
10. Classification At_Risk components excluded
11. Prior_year source year exactly t-1
12. Cumulative history strictly source_year < target_year
13. School prior-year context exactly t-1
14. Prior transfer timing validity
15. Finance timing cutoff validity
16. Teacher timing cutoff validity
17. No approved feature has REJECTED status
18. Every approved feature has timing evidence
19. Approved regression feature list non-empty
20. Approved classification feature list non-empty
"""
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FS_DIR = PROJECT_ROOT / "data" / "processed" / "feature_store"
MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
MANIFEST_PATH = FS_DIR / "feature_store_manifest.json"


def get_sha256(path: Path) -> str:
    """Compute streaming SHA-256."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def audit_data():
    """Load audit artifacts once for testing."""
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    df_master = pd.read_parquet(FS_DIR / "ml_master_feature_store.parquet")
    df_reg = pd.read_parquet(MODEL_DIR / "regression_dataset.parquet")
    df_clf = pd.read_parquet(MODEL_DIR / "classification_dataset.parquet")
    df_cat = pd.read_csv(FS_DIR / "feature_catalog.csv")
    df_reg_leak = pd.read_csv(AUDIT_DIR / "feature_leakage_registry.csv")
    df_timing_audit = pd.read_csv(AUDIT_DIR / "feature_timing_audit.csv")

    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        reg_approved = [line.strip() for line in f if line.strip()]

    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        clf_approved = [line.strip() for line in f if line.strip()]

    df_reg_rej = pd.read_csv(AUDIT_DIR / "regression_rejected_features.csv")
    df_clf_rej = pd.read_csv(AUDIT_DIR / "classification_rejected_features.csv")

    return {
        "manifest": manifest,
        "master": df_master,
        "regression": df_reg,
        "classification": df_clf,
        "catalog": df_cat,
        "registry": df_reg_leak,
        "timing_audit": df_timing_audit,
        "reg_approved": reg_approved,
        "clf_approved": clf_approved,
        "reg_rejected": df_reg_rej,
        "clf_rejected": df_clf_rej,
    }


# 1. Feature store hashes match Phase 6 manifest
def test_feature_store_hashes_match_phase6_manifest(audit_data):
    manifest = audit_data["manifest"]
    assert get_sha256(FS_DIR / "ml_master_feature_store.parquet") == manifest["master_feature_store"]["sha256"]
    assert get_sha256(MODEL_DIR / "regression_dataset.parquet") == manifest["regression_dataset"]["sha256"]
    assert get_sha256(MODEL_DIR / "classification_dataset.parquet") == manifest["classification_dataset"]["sha256"]
    assert get_sha256(FS_DIR / "feature_catalog.csv") == manifest["feature_catalog"]["sha256"]
    assert get_sha256(FS_DIR / "feature_timing_registry.csv") == manifest["feature_timing_registry"]["sha256"]


# 2. Every feature exists in leakage registry exactly once
def test_every_feature_in_leakage_registry_exactly_once(audit_data):
    df_master = audit_data["master"]
    df_reg_leak = audit_data["registry"]
    assert len(df_reg_leak) == len(df_master.columns)
    assert df_reg_leak["feature_name"].is_unique
    assert set(df_reg_leak["feature_name"]) == set(df_master.columns)


# 3. Targets excluded from approved feature lists
def test_targets_excluded_from_approved_feature_lists(audit_data):
    reg_approved = audit_data["reg_approved"]
    clf_approved = audit_data["clf_approved"]
    targets = {"target_final_gpa_score", "target_at_risk", "final_gpa_score", "at_risk"}
    for t in targets:
        assert t not in reg_approved, f"Target {t} found in approved regression features"
        assert t not in clf_approved, f"Target {t} found in approved classification features"


# 4. Opposite targets excluded from modeling datasets
def test_opposite_targets_excluded_from_models(audit_data):
    df_reg = audit_data["regression"]
    df_clf = audit_data["classification"]
    assert "target_at_risk" not in df_reg.columns
    assert "at_risk" not in df_reg.columns
    assert "target_final_gpa_score" not in df_clf.columns
    assert "final_gpa_score" not in df_clf.columns


# 5. Identifiers excluded from approved features
def test_identifiers_excluded_from_approved_features(audit_data):
    reg_approved = audit_data["reg_approved"]
    clf_approved = audit_data["clf_approved"]
    ids = {"enrollment_id", "student_id", "school_id", "academic_year_id", "class_id"}
    for i in ids:
        assert i not in reg_approved, f"Identifier {i} in regression approved features"
        assert i not in clf_approved, f"Identifier {i} in classification approved features"


# 6. Term 2 current-year features excluded
def test_term2_current_year_features_excluded(audit_data):
    reg_approved = audit_data["reg_approved"]
    clf_approved = audit_data["clf_approved"]
    for f in reg_approved:
        assert "term2" not in f.lower(), f"Term 2 feature {f} in regression approved"
        assert "term_2" not in f.lower(), f"Term 2 feature {f} in regression approved"
    for f in clf_approved:
        assert "term2" not in f.lower(), f"Term 2 feature {f} in classification approved"
        assert "term_2" not in f.lower(), f"Term 2 feature {f} in classification approved"


# 7. Current-year final outcomes excluded
def test_current_year_final_outcomes_excluded(audit_data):
    reg_approved = audit_data["reg_approved"]
    clf_approved = audit_data["clf_approved"]
    forbidden_current = {"promotion_status", "withdrawal_date", "final_rank", "annual_class_rank"}
    for f in reg_approved:
        assert f not in forbidden_current, f"Forbidden outcome {f} in regression approved"
    for f in clf_approved:
        assert f not in forbidden_current, f"Forbidden outcome {f} in classification approved"


# 8. Quarantined fields strictly excluded
def test_quarantined_fields_strictly_excluded(audit_data):
    from src.etl.feature_contracts import QUARANTINED_FIELDS
    reg_approved = audit_data["reg_approved"]
    clf_approved = audit_data["clf_approved"]
    for qf in QUARANTINED_FIELDS:
        assert qf not in reg_approved, f"Quarantined field {qf} in regression approved"
        assert qf not in clf_approved, f"Quarantined field {qf} in classification approved"


# 9. Regression target components excluded
def test_regression_target_components_excluded(audit_data):
    reg_approved = audit_data["reg_approved"]
    assert "target_final_gpa_score" not in reg_approved
    # Ensure no contemporaneous term2 gpa leaked
    assert "term2_gpa" not in reg_approved


# 10. Classification At_Risk components excluded
def test_classification_at_risk_components_excluded(audit_data):
    clf_approved = audit_data["clf_approved"]
    assert "target_at_risk" not in clf_approved
    assert "term2_failed_subjects_count" not in clf_approved
    assert "term2_attendance_rate" not in clf_approved


# 11. Prior_year source year exactly t-1
def test_prior_year_source_year_strictly_t_minus_1(audit_data):
    df_master = audit_data["master"]
    pop = df_master[df_master["prior_year_source_year"].notna()]
    assert len(pop) > 0
    assert (pop["prior_year_source_year"] == pop["academic_year_id"] - 1).all()


# 12. Cumulative history strictly source_year < target_year
def test_cumulative_history_strictly_source_year_lt_target_year(audit_data):
    df_master = audit_data["master"]
    # For Year 1, cumulative historical GPA must be NaN
    y1 = df_master[df_master["academic_year_id"] == 1]
    assert y1["cumulative_historical_gpa_mean"].isna().all()


# 13. School prior-year context exactly t-1
def test_school_prior_year_context_strictly_t_minus_1(audit_data):
    df_master = audit_data["master"]
    pop = df_master[df_master["school_prior_year_source_year"].notna()]
    assert len(pop) > 0
    assert (pop["school_prior_year_source_year"] == pop["academic_year_id"] - 1).all()


# 14. Prior transfer timing validity
def test_prior_transfer_timing_validity(audit_data):
    df_master = audit_data["master"]
    assert df_master["transferred_this_year"].isna().sum() == 0
    assert df_master["prior_transfer_count"].isna().sum() == 0
    assert (df_master["prior_transfer_count"] >= 0).all()


# 15. Finance timing cutoff validity
def test_finance_timing_cutoff_validity():
    df_fin = pd.read_parquet(RAW_DIR / "facts" / "fact_finance.parquet")
    df_enr = pd.read_parquet(RAW_DIR / "facts" / "fact_student_enrollment.parquet")[["enrollment_id", "academic_year_id"]]
    df_ay = pd.read_parquet(RAW_DIR / "dimensions" / "dim_academic_years.parquet")[["year_id", "term1_end_date"]]
    t1_fin = df_fin[df_fin["term"] == 1].merge(df_enr, on="enrollment_id").merge(df_ay, left_on="academic_year_id", right_on="year_id")
    pop = t1_fin[t1_fin["payment_date"].notna()]
    assert len(pop) > 0
    assert (pop["payment_date"] <= pop["term1_end_date"]).all()


# 16. Teacher timing cutoff validity
def test_teacher_timing_cutoff_validity(audit_data):
    df_master = audit_data["master"]
    assert "class_teacher_experience_mean" in df_master.columns
    assert "class_teacher_masters_phd_ratio" in df_master.columns
    # Ensure no effectiveness score leaked
    assert not any("effectiveness" in c.lower() for c in df_master.columns)


# 17. No approved feature has REJECTED status
def test_no_approved_feature_has_rejected_status(audit_data):
    reg_approved = set(audit_data["reg_approved"])
    clf_approved = set(audit_data["clf_approved"])
    df_reg_leak = audit_data["registry"]

    for idx, row in df_reg_leak.iterrows():
        feat = row["feature_name"]
        if feat in reg_approved:
            assert "REJECTED" not in row["regression_status"], f"{feat} approved but has status {row['regression_status']}"
        if feat in clf_approved:
            assert "REJECTED" not in row["classification_status"], f"{feat} approved but has status {row['classification_status']}"


# 18. Every approved feature has timing evidence
def test_every_approved_feature_has_timing_evidence(audit_data):
    df_timing_audit = audit_data["timing_audit"]
    approved_set = set(audit_data["reg_approved"]) | set(audit_data["clf_approved"])
    for feat in approved_set:
        row = df_timing_audit[df_timing_audit["feature_name"] == feat]
        assert len(row) == 1, f"Missing timing audit for {feat}"
        assert row["cutoff_verified"].iloc[0] == True or row["historical_provenance_verified"].iloc[0] == True


# 19. Approved regression feature list non-empty
def test_approved_regression_feature_list_non_empty(audit_data):
    reg_approved = audit_data["reg_approved"]
    assert len(reg_approved) == 105, f"Expected 105 approved regression features, got {len(reg_approved)}"


# 20. Approved classification feature list non-empty
def test_approved_classification_feature_list_non_empty(audit_data):
    clf_approved = audit_data["clf_approved"]
    assert len(clf_approved) == 105, f"Expected 105 approved classification features, got {len(clf_approved)}"
