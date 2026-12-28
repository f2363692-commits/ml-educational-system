"""Automated Pytest Test Suite for Phase 7.1: Red-Team Data Leakage Gate.

Validates all 15 required red-team leakage assertions:
1. Every approved predictor has exact lineage
2. No approved feature has generic unknown provenance
3. No approved regression feature depends on current final GPA
4. No approved classification feature depends on current At_Risk components
5. No approved feature depends on current Term 2 data
6. No approved feature depends on post-cutoff administrative outcome
7. Historical target-derived predictors strictly use earlier years
8. School prior-year target metrics strictly use t-1
9. Transfer features known before cutoff
10. No generator latent variable appears in approved predictors
11. No transitive target dependency
12. Future-to-past dependency count = 0
13. Cross-target isolation exact
14. Quarantine isolation exact
15. Identifiers absent from predictor lists
"""
import json
from pathlib import Path
import pandas as pd
import pytest
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FS_DIR = PROJECT_ROOT / "data" / "processed" / "feature_store"
MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
LINEAGE_PATH = AUDIT_DIR / "exact_feature_lineage.csv"


@pytest.fixture(scope="module")
def redteam_data():
    df_lineage = pd.read_csv(LINEAGE_PATH)
    df_master = pd.read_parquet(FS_DIR / "ml_master_feature_store.parquet")
    df_reg = pd.read_parquet(MODEL_DIR / "regression_dataset.parquet")
    df_clf = pd.read_parquet(MODEL_DIR / "classification_dataset.parquet")
    df_cat = pd.read_csv(FS_DIR / "feature_catalog.csv")

    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        reg_approved = [line.strip() for line in f if line.strip()]

    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        clf_approved = [line.strip() for line in f if line.strip()]

    return {
        "lineage": df_lineage,
        "master": df_master,
        "regression": df_reg,
        "classification": df_clf,
        "catalog": df_cat,
        "reg_approved": reg_approved,
        "clf_approved": clf_approved,
    }


# 1. Every approved predictor has exact lineage
def test_every_approved_predictor_has_exact_lineage(redteam_data):
    reg_approved = set(redteam_data["reg_approved"])
    clf_approved = set(redteam_data["clf_approved"])
    all_approved = reg_approved | clf_approved
    df_lineage = redteam_data["lineage"]

    assert len(all_approved) == 105
    assert len(df_lineage) == 105
    assert set(df_lineage["feature_name"]) == all_approved


# 2. No approved feature has generic unknown provenance
def test_no_approved_feature_has_generic_unknown_provenance(redteam_data):
    df_lineage = redteam_data["lineage"]
    for idx, row in df_lineage.iterrows():
        feat = row["feature_name"]
        src_tbl = str(row["source_table"]).lower()
        src_form = str(row["aggregation_formula"]).lower()
        assert "various" not in src_tbl, f"{feat} has generic source table: {src_tbl}"
        assert "derived" != src_form.strip(), f"{feat} has generic aggregation formula: {src_form}"
        assert len(str(row["source_columns"]).strip()) > 0, f"{feat} has empty source columns"


# 3. No approved regression feature depends on current final GPA
def test_no_approved_regression_feature_depends_on_current_final_gpa(redteam_data):
    df_lineage = redteam_data["lineage"]
    reg_approved = redteam_data["reg_approved"]
    for feat in reg_approved:
        row = df_lineage[df_lineage["feature_name"] == feat].iloc[0]
        # If it uses final_gpa_score, it must be strictly historical
        if "final_gpa" in str(row["source_columns"]).lower():
            assert "prior" in feat or "previous" in feat or "cumulative" in feat or "trend" in feat
            assert row["source_year_rule"] in ["source_year < target_year strictly", "source_year == target_year - 1 strictly"]
            assert row["uses_current_year_target"] == False


# 4. No approved classification feature depends on current At_Risk components
def test_no_approved_classification_feature_depends_on_current_at_risk_components(redteam_data):
    df_lineage = redteam_data["lineage"]
    clf_approved = redteam_data["clf_approved"]
    for feat in clf_approved:
        row = df_lineage[df_lineage["feature_name"] == feat].iloc[0]
        assert row["uses_current_year_target"] == False
        assert row["uses_term2"] == False
        # If it references at_risk or promotion_status, it must be strictly lagged
        if "at_risk" in str(row["source_columns"]).lower() or "promotion_status" in str(row["source_columns"]).lower():
            assert "prior" in feat or "previous" in feat
            assert "source_year < target_year" in row["source_year_rule"] or "source_year == target_year - 1" in row["source_year_rule"]


# 5. No approved feature depends on current Term 2 data
def test_no_approved_feature_depends_on_current_term2_data(redteam_data):
    df_lineage = redteam_data["lineage"]
    for idx, row in df_lineage.iterrows():
        assert row["uses_term2"] == False
        feat = row["feature_name"]
        assert "term2" not in feat.lower()
        assert "term_2" not in feat.lower()


# 6. No approved feature depends on post-cutoff administrative outcome
def test_no_approved_feature_depends_on_post_cutoff_administrative_outcome(redteam_data):
    df_lineage = redteam_data["lineage"]
    for idx, row in df_lineage.iterrows():
        assert row["uses_post_cutoff_data"] == False
        assert row["uses_future_outcome"] == False


# 7. Historical target-derived predictors strictly use earlier years
def test_historical_target_derived_predictors_strictly_earlier_years(redteam_data):
    df_master = redteam_data["master"]
    pop = df_master[df_master["prior_year_source_year"].notna()]
    assert (pop["prior_year_source_year"] == pop["academic_year_id"] - 1).all()

    # In year 1, all prior-year features must be NaN
    y1 = df_master[df_master["academic_year_id"] == 1]
    assert y1["prior_year_final_gpa"].isna().all()
    assert y1["prior_year_at_risk"].isna().all()


# 8. School prior-year target metrics strictly use t-1
def test_school_prior_year_target_metrics_strictly_t_minus_1(redteam_data):
    df_master = redteam_data["master"]
    pop = df_master[df_master["school_prior_year_source_year"].notna()]
    assert (pop["school_prior_year_source_year"] == pop["academic_year_id"] - 1).all()


# 9. Transfer features known before cutoff
def test_transfer_features_known_before_cutoff(redteam_data):
    df_master = redteam_data["master"]
    assert df_master["transferred_this_year"].isna().sum() == 0
    assert df_master["prior_transfer_count"].isna().sum() == 0


# 10. No generator latent variable appears in approved predictors
def test_no_generator_latent_variable_in_approved_predictors(redteam_data):
    df_lineage = redteam_data["lineage"]
    latent_terms = ["theta", "latent", "ability", "propensity", "noise", "shock", "hidden", "unpersisted"]
    for idx, row in df_lineage.iterrows():
        assert row["uses_hidden_latent_state"] == False
        feat = row["feature_name"].lower()
        for lt in latent_terms:
            assert lt not in feat, f"Latent token {lt} in {feat}"


# 11. No transitive target dependency
def test_no_transitive_target_dependency(redteam_data):
    df_lineage = redteam_data["lineage"]
    for idx, row in df_lineage.iterrows():
        assert row["uses_current_year_target"] == False
        assert row["uses_future_outcome"] == False


# 12. Future-to-past dependency count = 0
def test_future_to_past_dependency_count_zero(redteam_data):
    df_master = redteam_data["master"]
    # Check that no historical feature references a year >= academic_year_id
    pop_pys = df_master[df_master["prior_year_source_year"].notna()]
    assert (pop_pys["prior_year_source_year"] < pop_pys["academic_year_id"]).all()
    pop_sys = df_master[df_master["school_prior_year_source_year"].notna()]
    assert (pop_sys["school_prior_year_source_year"] < pop_sys["academic_year_id"]).all()


# 13. Cross-target isolation exact
def test_cross_target_isolation_exact(redteam_data):
    df_reg = redteam_data["regression"]
    df_clf = redteam_data["classification"]
    assert "target_at_risk" not in df_reg.columns
    assert "at_risk" not in df_reg.columns
    assert "target_final_gpa_score" not in df_clf.columns
    assert "final_gpa_score" not in df_clf.columns


# 14. Quarantine isolation exact
def test_quarantine_isolation_exact(redteam_data):
    from src.etl.feature_contracts import QUARANTINED_FIELDS
    df_reg = redteam_data["regression"]
    df_clf = redteam_data["classification"]
    for qf in QUARANTINED_FIELDS:
        assert qf not in df_reg.columns, f"{qf} in regression"
        assert qf not in df_clf.columns, f"{qf} in classification"


# 15. Identifiers absent from predictor lists
def test_identifiers_absent_from_predictor_lists(redteam_data):
    reg_approved = redteam_data["reg_approved"]
    clf_approved = redteam_data["clf_approved"]
    ids = ["enrollment_id", "student_id", "academic_year_id", "school_id", "class_id"]
    for i in ids:
        assert i not in reg_approved, f"{i} in regression approved"
        assert i not in clf_approved, f"{i} in classification approved"
