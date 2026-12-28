"""Temporal Train / Validation / Test Splitting Pipeline (Phase 8).

Implements deterministic temporal partitioning of the regression and classification
modeling datasets under the sequential / rolling-origin evaluation contract.
"""
import sys
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow as pa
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
    """Compute streaming SHA-256 digest."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_temporal_splitting(project_root: Path = PROJECT_ROOT) -> dict:
    """Execute authoritative temporal splitting and generate split artifacts.

    Returns
    -------
    dict
        Split summary metrics, row counts, student overlap, and manifest.
    """
    raw_dir = project_root / "data" / "raw"
    fs_dir = project_root / "data" / "processed" / "feature_store"
    model_dir = project_root / "data" / "processed" / "modeling"
    audit_dir = project_root / "data" / "processed" / "leakage_audit"
    splits_dir = project_root / "data" / "processed" / "splits"
    reg_splits_dir = splits_dir / "regression"
    clf_splits_dir = splits_dir / "classification"

    reg_splits_dir.mkdir(parents=True, exist_ok=True)
    clf_splits_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify Phase 6 Source Artifact Hashes
    manifest_path = fs_dir / "feature_store_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        fs_manifest = json.load(f)

    reg_src_path = model_dir / "regression_dataset.parquet"
    clf_src_path = model_dir / "classification_dataset.parquet"
    cat_path = fs_dir / "feature_catalog.csv"
    timing_path = fs_dir / "feature_timing_registry.csv"

    assert compute_sha256(reg_src_path) == fs_manifest["regression_dataset"]["sha256"], "Regression source dataset hash mismatch"
    assert compute_sha256(clf_src_path) == fs_manifest["classification_dataset"]["sha256"], "Classification source dataset hash mismatch"
    assert compute_sha256(cat_path) == fs_manifest["feature_catalog"]["sha256"], "Feature catalog hash mismatch"
    assert compute_sha256(timing_path) == fs_manifest["feature_timing_registry"]["sha256"], "Timing registry hash mismatch"

    # 2. Verify Approved Predictor Lists (105 features each)
    reg_approved_path = audit_dir / "regression_approved_features.txt"
    clf_approved_path = audit_dir / "classification_approved_features.txt"

    with open(reg_approved_path, "r", encoding="utf-8") as f:
        reg_approved = [line.strip() for line in f if line.strip()]
    with open(clf_approved_path, "r", encoding="utf-8") as f:
        clf_approved = [line.strip() for line in f if line.strip()]

    assert len(reg_approved) == 105, f"Expected 105 approved regression predictors, got {len(reg_approved)}"
    assert len(clf_approved) == 105, f"Expected 105 approved classification predictors, got {len(clf_approved)}"

    reg_approved_sha = compute_sha256(reg_approved_path)
    clf_approved_sha = compute_sha256(clf_approved_path)

    # 3. Read Dim_Academic_Years for Semantic Resolution
    ay_path = raw_dir / "dimensions" / "dim_academic_years.parquet"
    df_ay = pq.read_table(
        ay_path,
        columns=["year_id", "academic_year_code", "start_year", "end_year"],
    ).to_pandas().rename(columns={"year_id": "academic_year_id"})

    assert len(df_ay) == 20, f"Expected 20 academic years, got {len(df_ay)}"

    # Map academic year to split
    def get_split(row):
        start_year = row["start_year"]
        if 2006 <= start_year <= 2021:
            return "TRAIN"
        elif 2022 <= start_year <= 2023:
            return "VALIDATION"
        elif 2024 <= start_year <= 2025:
            return "TEST"
        else:
            raise ValueError(f"Unexpected start_year: {start_year}")

    df_ay["split"] = df_ay.apply(get_split, axis=1)

    train_years = df_ay[df_ay["split"] == "TRAIN"]["academic_year_code"].tolist()
    val_years = df_ay[df_ay["split"] == "VALIDATION"]["academic_year_code"].tolist()
    test_years = df_ay[df_ay["split"] == "TEST"]["academic_year_code"].tolist()

    assert len(train_years) == 16, f"Expected 16 train years, got {len(train_years)}"
    assert len(val_years) == 2, f"Expected 2 validation years, got {len(val_years)}"
    assert len(test_years) == 2, f"Expected 2 test years, got {len(test_years)}"

    print("=== [PHASE 8] 1. Creating Authoritative Split Assignment Table ===")
    df_reg = pd.read_parquet(reg_src_path)
    df_clf = pd.read_parquet(clf_src_path)

    assert len(df_reg) == 1_161_519, f"Expected 1,161,519 rows, got {len(df_reg)}"
    assert len(df_clf) == 1_161_519, f"Expected 1,161,519 rows, got {len(df_clf)}"

    # Build assignment table
    df_assignments = df_reg[["enrollment_id", "student_id", "academic_year_id", "school_id"]].merge(
        df_ay[["academic_year_id", "academic_year_code", "start_year", "split"]],
        on="academic_year_id",
        how="left",
    )

    # Invariant checks on assignment table
    assert len(df_assignments) == 1_161_519
    assert df_assignments["split"].isna().sum() == 0, "Unassigned rows detected"
    assert df_assignments["enrollment_id"].is_unique, "Duplicate enrollment assignments"
    assert not df_assignments.duplicated(["student_id", "academic_year_id"]).any(), "Duplicate student-year grain"

    assignments_path = splits_dir / "temporal_split_assignments.parquet"
    df_assignments.to_parquet(assignments_path, index=False, engine="pyarrow", compression="snappy")

    # 4. Generate Regression Splits
    print("=== [PHASE 8] 2. Partitioning Regression Dataset ===")
    split_keys = ["enrollment_id", "student_id", "academic_year_id", "school_id"]
    reg_columns = split_keys + [c for c in reg_approved if c not in split_keys] + ["target_final_gpa_score"]
    
    # Assert cross-target isolation
    assert "target_at_risk" not in reg_columns
    assert "at_risk" not in reg_columns

    df_reg_ordered = df_reg[reg_columns]
    reg_train = df_reg_ordered[df_assignments["split"] == "TRAIN"].copy()
    reg_val = df_reg_ordered[df_assignments["split"] == "VALIDATION"].copy()
    reg_test = df_reg_ordered[df_assignments["split"] == "TEST"].copy()

    reg_train_path = reg_splits_dir / "train.parquet"
    reg_val_path = reg_splits_dir / "validation.parquet"
    reg_test_path = reg_splits_dir / "test.parquet"

    reg_train.to_parquet(reg_train_path, index=False, engine="pyarrow", compression="snappy")
    reg_val.to_parquet(reg_val_path, index=False, engine="pyarrow", compression="snappy")
    reg_test.to_parquet(reg_test_path, index=False, engine="pyarrow", compression="snappy")

    # 5. Generate Classification Splits
    print("=== [PHASE 8] 3. Partitioning Classification Dataset ===")
    clf_columns = split_keys + [c for c in clf_approved if c not in split_keys] + ["target_at_risk"]

    # Assert cross-target isolation
    assert "target_final_gpa_score" not in clf_columns
    assert "final_gpa_score" not in clf_columns

    df_clf_ordered = df_clf[clf_columns]
    clf_train = df_clf_ordered[df_assignments["split"] == "TRAIN"].copy()
    clf_val = df_clf_ordered[df_assignments["split"] == "VALIDATION"].copy()
    clf_test = df_clf_ordered[df_assignments["split"] == "TEST"].copy()

    clf_train_path = clf_splits_dir / "train.parquet"
    clf_val_path = clf_splits_dir / "validation.parquet"
    clf_test_path = clf_splits_dir / "test.parquet"

    clf_train.to_parquet(clf_train_path, index=False, engine="pyarrow", compression="snappy")
    clf_val.to_parquet(clf_val_path, index=False, engine="pyarrow", compression="snappy")
    clf_test.to_parquet(clf_test_path, index=False, engine="pyarrow", compression="snappy")

    # 6. Verify Exact Parity between Regression & Classification
    print("=== [PHASE 8] 4. Verifying Regression / Classification Parity ===")
    assert (reg_train["enrollment_id"].values == clf_train["enrollment_id"].values).all()
    assert (reg_val["enrollment_id"].values == clf_val["enrollment_id"].values).all()
    assert (reg_test["enrollment_id"].values == clf_test["enrollment_id"].values).all()

    # 7. Verify Missingness and Value Preservation
    print("=== [PHASE 8] 5. Verifying Value & Missingness Preservation ===")
    # Missingness check
    for col in reg_columns:
        src_nulls = df_reg[col].isna().sum()
        split_nulls = reg_train[col].isna().sum() + reg_val[col].isna().sum() + reg_test[col].isna().sum()
        assert src_nulls == split_nulls, f"Missingness mismatch in regression {col}: {src_nulls} != {split_nulls}"

    for col in clf_columns:
        src_nulls = df_clf[col].isna().sum()
        split_nulls = clf_train[col].isna().sum() + clf_val[col].isna().sum() + clf_test[col].isna().sum()
        assert src_nulls == split_nulls, f"Missingness mismatch in classification {col}: {src_nulls} != {split_nulls}"

    # Row count verification
    train_rows = len(reg_train)
    val_rows = len(reg_val)
    test_rows = len(reg_test)
    total_assigned = train_rows + val_rows + test_rows

    assert total_assigned == 1_161_519
    assert train_rows == 914_534
    assert val_rows == 123_610
    assert test_rows == 123_375

    # Enrollment overlap checks
    train_enr = set(reg_train["enrollment_id"])
    val_enr = set(reg_val["enrollment_id"])
    test_enr = set(reg_test["enrollment_id"])

    overlap_train_val = len(train_enr & val_enr)
    overlap_train_test = len(train_enr & test_enr)
    overlap_val_test = len(val_enr & test_enr)

    assert overlap_train_val == 0
    assert overlap_train_test == 0
    assert overlap_val_test == 0

    # Student overlap checks
    train_students = set(reg_train["student_id"])
    val_students = set(reg_val["student_id"])
    test_students = set(reg_test["student_id"])

    student_overlap_train_val = len(train_students & val_students)
    student_overlap_train_test = len(train_students & test_students)
    student_overlap_val_test = len(val_students & test_students)

    # School coverage
    train_schools = int(reg_train["school_id"].nunique())
    val_schools = int(reg_val["school_id"].nunique())
    test_schools = int(reg_test["school_id"].nunique())

    # Target statistics
    train_reg_stats = {
        "n": int(len(reg_train)),
        "mean": float(reg_train["target_final_gpa_score"].mean()),
        "std": float(reg_train["target_final_gpa_score"].std()),
        "min": float(reg_train["target_final_gpa_score"].min()),
        "median": float(reg_train["target_final_gpa_score"].median()),
        "max": float(reg_train["target_final_gpa_score"].max()),
    }
    val_reg_stats = {
        "n": int(len(reg_val)),
        "mean": float(reg_val["target_final_gpa_score"].mean()),
        "std": float(reg_val["target_final_gpa_score"].std()),
        "min": float(reg_val["target_final_gpa_score"].min()),
        "median": float(reg_val["target_final_gpa_score"].median()),
        "max": float(reg_val["target_final_gpa_score"].max()),
    }

    train_clf_pos = int(clf_train["target_at_risk"].sum())
    train_clf_neg = int(len(clf_train) - train_clf_pos)
    train_clf_prev = float(clf_train["target_at_risk"].mean())

    val_clf_pos = int(clf_val["target_at_risk"].sum())
    val_clf_neg = int(len(clf_val) - val_clf_pos)
    val_clf_prev = float(clf_val["target_at_risk"].mean())

    # 8. Create Test Holdout Manifest
    print("=== [PHASE 8] 6. Publishing Test Holdout Manifest ===")
    test_holdout_manifest = {
        "manifest_version": "1.0.0",
        "phase": "Phase 8 Temporal Splitting",
        "status": "FROZEN_UNTOUCHED_UNTIL_FINAL_MODEL_EVALUATION",
        "creation_timestamp": pd.Timestamp.now().isoformat(),
        "holdout_contract": {
            "evaluation_contract": "SEQUENTIAL_ROLLING_ORIGIN",
            "prediction_cutoff": "END_OF_TERM_1",
            "test_academic_years": test_years,
            "test_start_years": [2024, 2025],
            "test_row_count": test_rows,
        },
        "test_artifacts": {
            "regression_test_parquet": {
                "path": "data/processed/splits/regression/test.parquet",
                "sha256": compute_sha256(reg_test_path),
                "row_count": len(reg_test),
                "column_count": len(reg_test.columns),
                "target": "target_final_gpa_score",
            },
            "classification_test_parquet": {
                "path": "data/processed/splits/classification/test.parquet",
                "sha256": compute_sha256(clf_test_path),
                "row_count": len(clf_test),
                "column_count": len(clf_test.columns),
                "target": "target_at_risk",
            },
            "temporal_split_assignments": {
                "path": "data/processed/splits/temporal_split_assignments.parquet",
                "sha256": compute_sha256(assignments_path),
            },
        },
        "governance_hashes": {
            "feature_store_manifest": "data/processed/feature_store/feature_store_manifest.json",
            "regression_approved_features_sha256": reg_approved_sha,
            "classification_approved_features_sha256": clf_approved_sha,
        },
        "rules": [
            "Phase 9: May inspect schema/dtypes only; must NOT fit preprocessing on Test",
            "Phase 10/11: Model training, tuning, and threshold selection must use Train + Validation only",
            "Final Locked Evaluation: Test holdout evaluated exactly once at project completion",
        ],
    }

    test_manifest_path = splits_dir / "test_holdout_manifest.json"
    with open(test_manifest_path, "w", encoding="utf-8") as f:
        json.dump(test_holdout_manifest, f, indent=2)

    # 9. Create Master Temporal Split Manifest
    print("=== [PHASE 8] 7. Publishing Master Temporal Split Manifest ===")
    split_manifest = {
        "manifest_version": "1.0.0",
        "phase": "Phase 8 — Authoritative Temporal Train / Validation / Test Split",
        "status": "CERTIFIED_TEMPORAL_SPLIT_V1",
        "creation_timestamp": pd.Timestamp.now().isoformat(),
        "evaluation_contract": "SEQUENTIAL_ROLLING_ORIGIN",
        "prediction_cutoff": "END_OF_TERM_1",
        "sources": {
            "regression_dataset_sha256": compute_sha256(reg_src_path),
            "classification_dataset_sha256": compute_sha256(clf_src_path),
            "dim_academic_years_sha256": compute_sha256(ay_path),
        },
        "splits_summary": {
            "total_source_rows": 1_161_519,
            "total_assigned_rows": total_assigned,
            "unassigned_rows": 0,
            "duplicate_assignments": 0,
            "train": {
                "years": train_years,
                "start_years_range": [2006, 2021],
                "year_count": len(train_years),
                "row_count": train_rows,
                "percentage": round(train_rows / total_assigned * 100, 2),
                "unique_students": len(train_students),
                "schools_count": train_schools,
            },
            "validation": {
                "years": val_years,
                "start_years": [2022, 2023],
                "year_count": len(val_years),
                "row_count": val_rows,
                "percentage": round(val_rows / total_assigned * 100, 2),
                "unique_students": len(val_students),
                "schools_count": val_schools,
            },
            "test": {
                "years": test_years,
                "start_years": [2024, 2025],
                "year_count": len(test_years),
                "row_count": test_rows,
                "percentage": round(test_rows / total_assigned * 100, 2),
                "unique_students": len(test_students),
                "schools_count": test_schools,
            },
        },
        "student_overlap": {
            "train_unique": len(train_students),
            "validation_unique": len(val_students),
            "test_unique": len(test_students),
            "train_intersect_validation": student_overlap_train_val,
            "train_intersect_test": student_overlap_train_test,
            "validation_intersect_test": student_overlap_val_test,
        },
        "target_summaries": {
            "regression": {
                "target_name": "target_final_gpa_score",
                "train": train_reg_stats,
                "validation": val_reg_stats,
            },
            "classification": {
                "target_name": "target_at_risk",
                "train": {
                    "rows": train_rows,
                    "positives": train_clf_pos,
                    "negatives": train_clf_neg,
                    "prevalence": train_clf_prev,
                },
                "validation": {
                    "rows": val_rows,
                    "positives": val_clf_pos,
                    "negatives": val_clf_neg,
                    "prevalence": val_clf_prev,
                },
            },
        },
        "approved_predictors": {
            "regression_count": len(reg_approved),
            "classification_count": len(clf_approved),
            "regression_approved_sha256": reg_approved_sha,
            "classification_approved_sha256": clf_approved_sha,
        },
        "output_files": {
            "temporal_split_assignments": {
                "path": "data/processed/splits/temporal_split_assignments.parquet",
                "sha256": compute_sha256(assignments_path),
                "size_bytes": assignments_path.stat().st_size,
            },
            "regression_train": {
                "path": "data/processed/splits/regression/train.parquet",
                "sha256": compute_sha256(reg_train_path),
                "size_bytes": reg_train_path.stat().st_size,
            },
            "regression_validation": {
                "path": "data/processed/splits/regression/validation.parquet",
                "sha256": compute_sha256(reg_val_path),
                "size_bytes": reg_val_path.stat().st_size,
            },
            "regression_test": {
                "path": "data/processed/splits/regression/test.parquet",
                "sha256": compute_sha256(reg_test_path),
                "size_bytes": reg_test_path.stat().st_size,
            },
            "classification_train": {
                "path": "data/processed/splits/classification/train.parquet",
                "sha256": compute_sha256(clf_train_path),
                "size_bytes": clf_train_path.stat().st_size,
            },
            "classification_validation": {
                "path": "data/processed/splits/classification/validation.parquet",
                "sha256": compute_sha256(clf_val_path),
                "size_bytes": clf_val_path.stat().st_size,
            },
            "classification_test": {
                "path": "data/processed/splits/classification/test.parquet",
                "sha256": compute_sha256(clf_test_path),
                "size_bytes": clf_test_path.stat().st_size,
            },
            "test_holdout_manifest": {
                "path": "data/processed/splits/test_holdout_manifest.json",
                "sha256": compute_sha256(test_manifest_path),
            },
        },
        "environment": {
            "interpreter": sys.executable,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "pyarrow_version": pa.__version__,
        },
    }

    split_manifest_path = splits_dir / "temporal_split_manifest.json"
    with open(split_manifest_path, "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    return split_manifest


if __name__ == "__main__":
    res = run_temporal_splitting(PROJECT_ROOT)
    print("Phase 8 Temporal Splitting Complete.")
    print(f"Total Rows: {res['splits_summary']['total_assigned_rows']:,}")
    print(f"Train Rows: {res['splits_summary']['train']['row_count']:,} ({res['splits_summary']['train']['percentage']}%)")
    print(f"Validation Rows: {res['splits_summary']['validation']['row_count']:,} ({res['splits_summary']['validation']['percentage']}%)")
    print(f"Test Rows: {res['splits_summary']['test']['row_count']:,} ({res['splits_summary']['test']['percentage']}%)")
