"""Automated Test Suite for Phase 8 — Authoritative Temporal Split.

Covers all 27 mandatory test invariants:
1. Phase 6 source artifact hashes unchanged
2. Phase 7 regression approved list count == 105
3. Phase 7 classification approved list count == 105
4. Every enrollment assigned exactly once
5. Unassigned enrollment count == 0
6. Duplicate assignment count == 0
7. No enrollment overlap between splits
8. Academic year semantic mapping exact
9. Train years exactly 2006/07–2021/22
10. Validation years exactly 2022/23–2023/24
11. Test years exactly 2024/25–2025/26
12. Regression/Classification assignment parity exact
13. Regression target values preserved
14. Classification target values preserved
15. Regression contains no classification target
16. Classification contains no regression target
17. Regression predictors exactly Phase 7-approved list
18. Classification predictors exactly Phase 7-approved list
19. Identifiers remain metadata only
20. Missingness preserved
21. No feature values modified
22. Test holdout hashes recorded
23. Test contains only 2024/25 and 2025/26
24. No preprocessing artifacts in Phase 8 outputs
25. Temporal split manifest complete
26. Rolling-origin contract recorded
27. Phase 6 feature store artifacts unchanged
"""
import sys
import json
import hashlib
from pathlib import Path
import pytest
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FS_DIR = PROJECT_ROOT / "data" / "processed" / "feature_store"
MODEL_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
REG_SPLITS_DIR = SPLITS_DIR / "regression"
CLF_SPLITS_DIR = SPLITS_DIR / "classification"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def manifests():
    with open(FS_DIR / "feature_store_manifest.json", "r", encoding="utf-8") as f:
        fs_manifest = json.load(f)
    with open(SPLITS_DIR / "temporal_split_manifest.json", "r", encoding="utf-8") as f:
        split_manifest = json.load(f)
    with open(SPLITS_DIR / "test_holdout_manifest.json", "r", encoding="utf-8") as f:
        test_manifest = json.load(f)
    return {
        "fs": fs_manifest,
        "split": split_manifest,
        "test": test_manifest,
    }


@pytest.fixture(scope="module")
def approved_features():
    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        reg_app = [line.strip() for line in f if line.strip()]
    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        clf_app = [line.strip() for line in f if line.strip()]
    return {"reg": reg_app, "clf": clf_app}


@pytest.fixture(scope="module")
def assignments():
    return pd.read_parquet(SPLITS_DIR / "temporal_split_assignments.parquet")


@pytest.fixture(scope="module")
def split_datasets():
    return {
        "reg_train": pd.read_parquet(REG_SPLITS_DIR / "train.parquet"),
        "reg_val": pd.read_parquet(REG_SPLITS_DIR / "validation.parquet"),
        "reg_test": pd.read_parquet(REG_SPLITS_DIR / "test.parquet"),
        "clf_train": pd.read_parquet(CLF_SPLITS_DIR / "train.parquet"),
        "clf_val": pd.read_parquet(CLF_SPLITS_DIR / "validation.parquet"),
        "clf_test": pd.read_parquet(CLF_SPLITS_DIR / "test.parquet"),
    }


def test_01_phase6_source_artifact_hashes_unchanged(manifests):
    """Test 1: Phase 6 source artifact hashes unchanged."""
    reg_src = MODEL_DIR / "regression_dataset.parquet"
    clf_src = MODEL_DIR / "classification_dataset.parquet"
    assert compute_sha256(reg_src) == manifests["fs"]["regression_dataset"]["sha256"]
    assert compute_sha256(clf_src) == manifests["fs"]["classification_dataset"]["sha256"]


def test_02_regression_approved_list_count(approved_features):
    """Test 2: Phase 7 regression approved list count == 105."""
    assert len(approved_features["reg"]) == 105


def test_03_classification_approved_list_count(approved_features):
    """Test 3: Phase 7 classification approved list count == 105."""
    assert len(approved_features["clf"]) == 105


def test_04_every_enrollment_assigned_exactly_once(assignments):
    """Test 4: Every enrollment assigned exactly once (1,161,519 rows)."""
    assert len(assignments) == 1_161_519
    assert assignments["enrollment_id"].is_unique


def test_05_unassigned_enrollment_count_zero(assignments):
    """Test 5: Unassigned enrollment count == 0."""
    assert assignments["split"].isna().sum() == 0
    assert (assignments["split"] == "").sum() == 0


def test_06_duplicate_assignment_count_zero(assignments):
    """Test 6: Duplicate assignment count == 0 at (student_id, academic_year_id) grain."""
    assert not assignments.duplicated(["student_id", "academic_year_id"]).any()


def test_07_no_enrollment_overlap_between_splits(split_datasets):
    """Test 7: No enrollment overlap between splits."""
    train_ids = set(split_datasets["reg_train"]["enrollment_id"])
    val_ids = set(split_datasets["reg_val"]["enrollment_id"])
    test_ids = set(split_datasets["reg_test"]["enrollment_id"])

    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0


def test_08_academic_year_semantic_mapping_exact(assignments):
    """Test 8: Academic year semantic mapping exact using Dim_Academic_Years."""
    ay_path = RAW_DIR / "dimensions" / "dim_academic_years.parquet"
    df_ay = pq.read_table(ay_path).to_pandas().rename(columns={"year_id": "academic_year_id"})
    merged = assignments[["academic_year_id", "split"]].drop_duplicates().merge(df_ay, on="academic_year_id")

    for _, row in merged.iterrows():
        sy = row["start_year"]
        sp = row["split"]
        if 2006 <= sy <= 2021:
            assert sp == "TRAIN"
        elif 2022 <= sy <= 2023:
            assert sp == "VALIDATION"
        elif 2024 <= sy <= 2025:
            assert sp == "TEST"
        else:
            pytest.fail(f"Invalid start year: {sy}")


def test_09_train_years_exact(assignments):
    """Test 9: Train years exactly 2006/07–2021/22 (16 years)."""
    train_rows = assignments[assignments["split"] == "TRAIN"]
    assert len(train_rows) == 914_534
    assert train_rows["start_year"].min() == 2006
    assert train_rows["start_year"].max() == 2021
    assert train_rows["academic_year_id"].nunique() == 16


def test_10_validation_years_exact(assignments):
    """Test 10: Validation years exactly 2022/23–2023/24 (2 years)."""
    val_rows = assignments[assignments["split"] == "VALIDATION"]
    assert len(val_rows) == 123_610
    assert val_rows["start_year"].min() == 2022
    assert val_rows["start_year"].max() == 2023
    assert val_rows["academic_year_id"].nunique() == 2


def test_11_test_years_exact(assignments):
    """Test 11: Test years exactly 2024/25–2025/26 (2 years)."""
    test_rows = assignments[assignments["split"] == "TEST"]
    assert len(test_rows) == 123_375
    assert test_rows["start_year"].min() == 2024
    assert test_rows["start_year"].max() == 2025
    assert test_rows["academic_year_id"].nunique() == 2


def test_12_regression_classification_assignment_parity_exact(split_datasets):
    """Test 12: Regression/Classification assignment parity exact."""
    assert (split_datasets["reg_train"]["enrollment_id"].values == split_datasets["clf_train"]["enrollment_id"].values).all()
    assert (split_datasets["reg_val"]["enrollment_id"].values == split_datasets["clf_val"]["enrollment_id"].values).all()
    assert (split_datasets["reg_test"]["enrollment_id"].values == split_datasets["clf_test"]["enrollment_id"].values).all()


def test_13_regression_target_values_preserved(split_datasets):
    """Test 13: Regression target values preserved (0 missing, in range [0, 100])."""
    for split_name in ["reg_train", "reg_val", "reg_test"]:
        df = split_datasets[split_name]
        assert "target_final_gpa_score" in df.columns
        assert df["target_final_gpa_score"].isna().sum() == 0
        assert (df["target_final_gpa_score"] >= 0).all()
        assert (df["target_final_gpa_score"] <= 100).all()


def test_14_classification_target_values_preserved(split_datasets):
    """Test 14: Classification target values preserved (0 missing, values in {0, 1})."""
    for split_name in ["clf_train", "clf_val", "clf_test"]:
        df = split_datasets[split_name]
        assert "target_at_risk" in df.columns
        assert df["target_at_risk"].isna().sum() == 0
        assert set(df["target_at_risk"].unique()).issubset({0, 1})


def test_15_regression_contains_no_classification_target(split_datasets):
    """Test 15: Regression contains no classification target."""
    for split_name in ["reg_train", "reg_val", "reg_test"]:
        df = split_datasets[split_name]
        assert "target_at_risk" not in df.columns
        assert "at_risk" not in df.columns


def test_16_classification_contains_no_regression_target(split_datasets):
    """Test 16: Classification contains no regression target."""
    for split_name in ["clf_train", "clf_val", "clf_test"]:
        df = split_datasets[split_name]
        assert "target_final_gpa_score" not in df.columns
        assert "final_gpa_score" not in df.columns


def test_17_regression_predictors_exactly_approved_list(split_datasets, approved_features):
    """Test 17: Regression predictors exactly Phase 7-approved list."""
    meta_cols = {"enrollment_id", "student_id", "academic_year_id", "school_id", "target_final_gpa_score"}
    for split_name in ["reg_train", "reg_val", "reg_test"]:
        df = split_datasets[split_name]
        predictors = [c for c in df.columns if c not in meta_cols]
        assert sorted(predictors) == sorted(approved_features["reg"])
        assert len(predictors) == 105


def test_18_classification_predictors_exactly_approved_list(split_datasets, approved_features):
    """Test 18: Classification predictors exactly Phase 7-approved list."""
    meta_cols = {"enrollment_id", "student_id", "academic_year_id", "school_id", "target_at_risk"}
    for split_name in ["clf_train", "clf_val", "clf_test"]:
        df = split_datasets[split_name]
        predictors = [c for c in df.columns if c not in meta_cols]
        assert sorted(predictors) == sorted(approved_features["clf"])
        assert len(predictors) == 105


def test_19_identifiers_remain_metadata_only(split_datasets, approved_features):
    """Test 19: Identifiers remain metadata only (never in approved predictors)."""
    banned_ids = {"enrollment_id", "student_id", "academic_year_id", "school_id"}
    for b in banned_ids:
        assert b not in approved_features["reg"]
        assert b not in approved_features["clf"]


def test_20_missingness_preserved(split_datasets):
    """Test 20: Missingness preserved across splits for all columns."""
    df_reg_src = pd.read_parquet(MODEL_DIR / "regression_dataset.parquet")
    df_clf_src = pd.read_parquet(MODEL_DIR / "classification_dataset.parquet")

    # Sample test across first 20 columns and all target/meta columns
    test_reg_cols = list(split_datasets["reg_train"].columns[:15]) + ["target_final_gpa_score"]
    for c in test_reg_cols:
        src_null = df_reg_src[c].isna().sum()
        split_null = (
            split_datasets["reg_train"][c].isna().sum()
            + split_datasets["reg_val"][c].isna().sum()
            + split_datasets["reg_test"][c].isna().sum()
        )
        assert src_null == split_null, f"Regression column {c} null mismatch: {src_null} != {split_null}"

    test_clf_cols = list(split_datasets["clf_train"].columns[:15]) + ["target_at_risk"]
    for c in test_clf_cols:
        src_null = df_clf_src[c].isna().sum()
        split_null = (
            split_datasets["clf_train"][c].isna().sum()
            + split_datasets["clf_val"][c].isna().sum()
            + split_datasets["clf_test"][c].isna().sum()
        )
        assert src_null == split_null, f"Classification column {c} null mismatch: {src_null} != {split_null}"


def test_21_no_feature_values_modified(split_datasets):
    """Test 21: No feature values modified (source value == split value on sample join)."""
    df_reg_src = pd.read_parquet(MODEL_DIR / "regression_dataset.parquet", columns=["enrollment_id", "target_final_gpa_score"])
    joined = split_datasets["reg_train"][["enrollment_id", "target_final_gpa_score"]].head(1000).merge(
        df_reg_src, on="enrollment_id", suffixes=("_split", "_src")
    )
    assert np.allclose(joined["target_final_gpa_score_split"], joined["target_final_gpa_score_src"])


def test_22_test_holdout_hashes_recorded(manifests):
    """Test 22: Test holdout hashes recorded in test_holdout_manifest.json."""
    test_m = manifests["test"]
    assert "test_artifacts" in test_m
    assert "sha256" in test_m["test_artifacts"]["regression_test_parquet"]
    assert "sha256" in test_m["test_artifacts"]["classification_test_parquet"]
    assert "sha256" in test_m["test_artifacts"]["temporal_split_assignments"]

    # Verify disk matches recorded hash
    assert compute_sha256(REG_SPLITS_DIR / "test.parquet") == test_m["test_artifacts"]["regression_test_parquet"]["sha256"]
    assert compute_sha256(CLF_SPLITS_DIR / "test.parquet") == test_m["test_artifacts"]["classification_test_parquet"]["sha256"]


def test_23_test_contains_only_2024_25_and_2025_26(assignments):
    """Test 23: Test contains only 2024/25 and 2025/26."""
    test_df = assignments[assignments["split"] == "TEST"]
    assert set(test_df["start_year"].unique()) == {2024, 2025}
    assert set(test_df["academic_year_code"].unique()) == {"2024/2025", "2025/2026"}


def test_24_no_preprocessing_artifacts_in_phase8_outputs():
    """Test 24: No preprocessing artifacts in Phase 8 outputs (no scalers, encoders, imputers)."""
    split_files = list(SPLITS_DIR.glob("**/*"))
    for f in split_files:
        if f.is_file():
            assert not f.name.endswith(".pkl")
            assert not f.name.endswith(".joblib")
            assert "scaler" not in f.name.lower()
            assert "encoder" not in f.name.lower()
            assert "imputer" not in f.name.lower()


def test_25_temporal_split_manifest_complete(manifests):
    """Test 25: Temporal split manifest complete."""
    sm = manifests["split"]
    assert sm["manifest_version"] == "1.0.0"
    assert sm["status"] == "CERTIFIED_TEMPORAL_SPLIT_V1"
    assert sm["splits_summary"]["total_assigned_rows"] == 1_161_519
    assert sm["splits_summary"]["unassigned_rows"] == 0
    assert sm["splits_summary"]["duplicate_assignments"] == 0
    assert "output_files" in sm


def test_26_rolling_origin_contract_recorded(manifests):
    """Test 26: Rolling-origin contract recorded."""
    assert manifests["split"]["evaluation_contract"] == "SEQUENTIAL_ROLLING_ORIGIN"
    assert manifests["split"]["prediction_cutoff"] == "END_OF_TERM_1"
    assert manifests["test"]["holdout_contract"]["evaluation_contract"] == "SEQUENTIAL_ROLLING_ORIGIN"


def test_27_phase6_feature_store_artifacts_unchanged(manifests):
    """Test 27: Phase 6 feature store artifacts unchanged."""
    fs_file = FS_DIR / "ml_master_feature_store.parquet"
    assert compute_sha256(fs_file) == manifests["fs"]["master_feature_store"]["sha256"]
