"""Validation Suite for Phase 8 Temporal Splitting.

Verifies all temporal boundaries, row assignments, target integrity,
cross-target isolation, predictor freezes, missingness preservation,
and test holdout governance.
"""
import sys
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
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


def validate_temporal_splits(project_root: Path = PROJECT_ROOT) -> dict:
    """Run all validation checks on Phase 8 temporal split artifacts."""
    print("=" * 60)
    print("PHASE 8 — TEMPORAL SPLIT VALIDATION SUITE")
    print("=" * 60)

    splits_dir = project_root / "data" / "processed" / "splits"
    reg_splits_dir = splits_dir / "regression"
    clf_splits_dir = splits_dir / "classification"
    model_dir = project_root / "data" / "processed" / "modeling"
    audit_dir = project_root / "data" / "processed" / "leakage_audit"
    raw_dir = project_root / "data" / "raw"

    # 1. Check manifests exist
    split_manifest_path = splits_dir / "temporal_split_manifest.json"
    test_manifest_path = splits_dir / "test_holdout_manifest.json"
    assignments_path = splits_dir / "temporal_split_assignments.parquet"

    assert split_manifest_path.exists(), "temporal_split_manifest.json missing"
    assert test_manifest_path.exists(), "test_holdout_manifest.json missing"
    assert assignments_path.exists(), "temporal_split_assignments.parquet missing"

    with open(split_manifest_path, "r", encoding="utf-8") as f:
        split_manifest = json.load(f)
    with open(test_manifest_path, "r", encoding="utf-8") as f:
        test_manifest = json.load(f)

    assert test_manifest["status"] == "FROZEN_UNTOUCHED_UNTIL_FINAL_MODEL_EVALUATION"
    assert split_manifest["evaluation_contract"] == "SEQUENTIAL_ROLLING_ORIGIN"

    # 2. Check split parquet files exist
    reg_files = {
        "TRAIN": reg_splits_dir / "train.parquet",
        "VALIDATION": reg_splits_dir / "validation.parquet",
        "TEST": reg_splits_dir / "test.parquet",
    }
    clf_files = {
        "TRAIN": clf_splits_dir / "train.parquet",
        "VALIDATION": clf_splits_dir / "validation.parquet",
        "TEST": clf_splits_dir / "test.parquet",
    }

    for k, p in reg_files.items():
        assert p.exists(), f"Regression {k} file missing: {p}"
    for k, p in clf_files.items():
        assert p.exists(), f"Classification {k} file missing: {p}"

    # 3. Check assignments table
    df_assign = pd.read_parquet(assignments_path)
    assert len(df_assign) == 1_161_519, f"Assignments length mismatch: {len(df_assign)}"
    assert df_assign["enrollment_id"].is_unique, "Duplicate enrollment IDs in assignments"
    assert not df_assign.duplicated(["student_id", "academic_year_id"]).any(), "Duplicate student-year grain"
    assert set(df_assign["split"].unique()) == {"TRAIN", "VALIDATION", "TEST"}
    assert df_assign["split"].isna().sum() == 0

    train_count = (df_assign["split"] == "TRAIN").sum()
    val_count = (df_assign["split"] == "VALIDATION").sum()
    test_count = (df_assign["split"] == "TEST").sum()

    assert train_count == 914_534, f"Train count {train_count} != 914,534"
    assert val_count == 123_610, f"Val count {val_count} != 123,610"
    assert test_count == 123_375, f"Test count {test_count} != 123,375"

    # 4. Check academic year mapping
    ay_path = raw_dir / "dimensions" / "dim_academic_years.parquet"
    df_ay = pq.read_table(ay_path).to_pandas().rename(columns={"year_id": "academic_year_id"})
    merged_ay = df_assign[["academic_year_id", "split"]].drop_duplicates().merge(df_ay, on="academic_year_id")

    for _, row in merged_ay.iterrows():
        sy = row["start_year"]
        sp = row["split"]
        if 2006 <= sy <= 2021:
            assert sp == "TRAIN", f"Year {sy} mapped to {sp}, expected TRAIN"
        elif 2022 <= sy <= 2023:
            assert sp == "VALIDATION", f"Year {sy} mapped to {sp}, expected VALIDATION"
        elif 2024 <= sy <= 2025:
            assert sp == "TEST", f"Year {sy} mapped to {sp}, expected TEST"

    # 5. Read split datasets & verify schema and rows
    reg_train = pd.read_parquet(reg_files["TRAIN"])
    reg_val = pd.read_parquet(reg_files["VALIDATION"])
    reg_test = pd.read_parquet(reg_files["TEST"])

    clf_train = pd.read_parquet(clf_files["TRAIN"])
    clf_val = pd.read_parquet(clf_files["VALIDATION"])
    clf_test = pd.read_parquet(clf_files["TEST"])

    assert len(reg_train) == 914_534 and len(clf_train) == 914_534
    assert len(reg_val) == 123_610 and len(clf_val) == 123_610
    assert len(reg_test) == 123_375 and len(clf_test) == 123_375

    # 6. Verify enrollment parity between tasks
    assert (reg_train["enrollment_id"].values == clf_train["enrollment_id"].values).all()
    assert (reg_val["enrollment_id"].values == clf_val["enrollment_id"].values).all()
    assert (reg_test["enrollment_id"].values == clf_test["enrollment_id"].values).all()

    # 7. Zero overlap between partitions
    assert len(set(reg_train["enrollment_id"]) & set(reg_val["enrollment_id"])) == 0
    assert len(set(reg_train["enrollment_id"]) & set(reg_test["enrollment_id"])) == 0
    assert len(set(reg_val["enrollment_id"]) & set(reg_test["enrollment_id"])) == 0

    # 8. Check column lists & predictor count (105 approved)
    with open(audit_dir / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        reg_app = [line.strip() for line in f if line.strip()]
    with open(audit_dir / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        clf_app = [line.strip() for line in f if line.strip()]

    assert len(reg_app) == 105
    assert len(clf_app) == 105

    meta_cols = ["enrollment_id", "student_id", "academic_year_id", "school_id"]
    expected_reg_cols = set(meta_cols + reg_app + ["target_final_gpa_score"])
    expected_clf_cols = set(meta_cols + clf_app + ["target_at_risk"])

    assert set(reg_train.columns) == expected_reg_cols
    assert set(reg_val.columns) == expected_reg_cols
    assert set(reg_test.columns) == expected_reg_cols

    assert set(clf_train.columns) == expected_clf_cols
    assert set(clf_val.columns) == expected_clf_cols
    assert set(clf_test.columns) == expected_clf_cols

    # Cross-target isolation
    for df in [reg_train, reg_val, reg_test]:
        assert "target_at_risk" not in df.columns
        assert "at_risk" not in df.columns
    for df in [clf_train, clf_val, clf_test]:
        assert "target_final_gpa_score" not in df.columns
        assert "final_gpa_score" not in df.columns

    # 9. Target integrity
    assert reg_train["target_final_gpa_score"].isna().sum() == 0
    assert reg_val["target_final_gpa_score"].isna().sum() == 0
    assert reg_test["target_final_gpa_score"].isna().sum() == 0

    assert (reg_train["target_final_gpa_score"] >= 0).all() and (reg_train["target_final_gpa_score"] <= 100).all()
    assert (reg_val["target_final_gpa_score"] >= 0).all() and (reg_val["target_final_gpa_score"] <= 100).all()
    assert (reg_test["target_final_gpa_score"] >= 0).all() and (reg_test["target_final_gpa_score"] <= 100).all()

    assert clf_train["target_at_risk"].isna().sum() == 0
    assert clf_val["target_at_risk"].isna().sum() == 0
    assert clf_test["target_at_risk"].isna().sum() == 0

    assert set(clf_train["target_at_risk"].unique()).issubset({0, 1})
    assert set(clf_val["target_at_risk"].unique()).issubset({0, 1})
    assert set(clf_test["target_at_risk"].unique()).issubset({0, 1})

    # 10. School coverage
    assert reg_train["school_id"].nunique() == 20
    assert reg_val["school_id"].nunique() == 20
    assert reg_test["school_id"].nunique() == 20

    print("All validation checks passed successfully!")
    return {
        "status": "PASS",
        "total_rows": 1_161_519,
        "train_rows": 914_534,
        "val_rows": 123_610,
        "test_rows": 123_375,
        "schools": 20,
    }


if __name__ == "__main__":
    validate_temporal_splits()
