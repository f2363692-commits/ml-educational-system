"""Master Feature Store Construction and Orchestration Pipeline.

Orchestrates all modular aggregations, static joins, historical lags, context features,
and target bindings into the authoritative Master Feature Store and exported modeling views.

Enforces all 10 Phase 6 mandatory guardrails:
1. Canonical prior-year school metrics recomputed from base tables (At_Risk V2).
2. Strict cross-target isolation between regression and classification datasets.
3. Split/join keys retained as non-predictive metadata (candidate_for_* = False).
4. Exact prior-year semantics (source_year == target_year - 1).
5. Semantic subject mapping via Dim_Subjects.
6. Attendance flag semantics (25% chronic flag distinguished from 30% absence rule).
7. Finance cutoff timing validated and exact fractional age calculation.
8. Sensitive/proxy features explicitly flagged for fairness review.
9. Teacher assignment timing validated (annual start-of-year allocations).
10. Clean, modular, reproducible artifact generation.
"""
import os
import sys
import time
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import ETL modules
from src.etl.feature_contracts import (
    PREDICTION_CUTOFF_STAGE,
    ROLE_IDENTIFIER,
    ROLE_JOIN_KEY,
    ROLE_STATIC_FEATURE,
    ROLE_TERM1_FEATURE,
    ROLE_HISTORICAL_FEATURE,
    ROLE_CONTEXT_FEATURE,
    ROLE_TARGET,
    ROLE_QUARANTINED,
    ROLE_NON_MODEL_METADATA,
    QUARANTINED_FIELDS,
    FORBIDDEN_PREDICTOR_SUBSTRINGS,
    SENSITIVE_OR_PROXY_FEATURES,
    FeatureCatalogEntry,
    FeatureTimingEntry,
)
from src.etl.aggregate_term1_academics import build_term1_academics
from src.etl.aggregate_term1_attendance import build_term1_attendance
from src.etl.aggregate_term1_homework import build_term1_homework
from src.etl.aggregate_term1_behavior import build_term1_behavior
from src.etl.aggregate_parent_engagement import build_parent_engagement
from src.etl.aggregate_finance import build_finance_features
from src.etl.build_historical_features import build_historical_features
from src.etl.build_school_context import build_school_context
from src.etl.build_teacher_context import build_teacher_context
from src.etl.build_transfer_history import build_transfer_history


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_feature_store_etl(project_root: Path) -> dict:
    """Execute full ETL and build master feature store and modeling datasets.

    Parameters
    ----------
    project_root : Path
        Root directory of the educational system project.

    Returns
    -------
    dict
        Summary metrics and manifest metadata of the generated feature store.
    """
    start_time = time.time()
    raw_dir = project_root / "data" / "raw"
    db_path = project_root / "database" / "educational_system.db"
    fs_dir = project_root / "data" / "processed" / "feature_store"
    model_dir = project_root / "data" / "processed" / "modeling"
    fs_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("=== [PHASE 6 ETL] 1. Loading Base Enrollment and Demographics ===")
    # 1. Base Enrollment Table (Grain: 1,161,519 rows)
    enr_path = raw_dir / "facts" / "fact_student_enrollment.parquet"
    df_enr = pq.read_table(
        enr_path,
        columns=[
            "enrollment_id",
            "student_id",
            "school_id",
            "academic_year_id",
            "grade_level_id",
            "class_id",
        ],
    ).to_pandas()

    # 2. Dim_Students (Demographics & enrollment context)
    stu_path = raw_dir / "dimensions" / "dim_students.parquet"
    df_stu = pq.read_table(
        stu_path,
        columns=[
            "student_id",
            "gender",
            "birth_date",
            "home_governorate_id",
            "home_area_id",
            "initial_enrollment_year_id",
            "initial_school_id",
        ],
    ).to_pandas()

    # 3. Dim_Academic_Years (Start dates and era)
    ay_path = raw_dir / "dimensions" / "dim_academic_years.parquet"
    df_ay = pq.read_table(
        ay_path,
        columns=["year_id", "start_date", "term1_end_date"],
    ).to_pandas().rename(columns={"year_id": "academic_year_id"})

    # Merge base demographic attributes
    df_master = df_enr.merge(df_stu, on="student_id", how="left")
    df_master = df_master.merge(df_ay, on="academic_year_id", how="left")

    # Exact fractional age calculation (Guardrail 7)
    df_master["student_age_at_year_start"] = (
        (pd.to_datetime(df_master["start_date"]) - pd.to_datetime(df_master["birth_date"])).dt.days
        / 365.25
    )
    df_master["years_in_system"] = (
        df_master["academic_year_id"] - df_master["initial_enrollment_year_id"]
    )
    df_master["is_attending_initial_school"] = (
        df_master["school_id"] == df_master["initial_school_id"]
    ).astype(int)

    # Drop temporary intermediate date columns from master features
    df_master = df_master.drop(columns=["birth_date", "start_date", "term1_end_date"])

    print("=== [PHASE 6 ETL] 2. Aggregating Term 1 Academic Performance ===")
    df_academics = build_term1_academics(raw_dir)
    df_master = df_master.merge(df_academics, on="enrollment_id", how="left")

    print("=== [PHASE 6 ETL] 3. Aggregating Term 1 Attendance & Flags ===")
    df_attendance = build_term1_attendance(raw_dir)
    df_master = df_master.merge(df_attendance, on="enrollment_id", how="left")

    print("=== [PHASE 6 ETL] 4. Aggregating Term 1 Homework & Submissions ===")
    df_homework = build_term1_homework(raw_dir)
    df_master = df_master.merge(df_homework, on="enrollment_id", how="left")

    print("=== [PHASE 6 ETL] 5. Aggregating Term 1 Behavioral Metrics ===")
    df_behavior = build_term1_behavior(raw_dir)
    df_master = df_master.merge(df_behavior, on="enrollment_id", how="left")

    print("=== [PHASE 6 ETL] 6. Aggregating Term 1 Parent Engagement ===")
    df_parent = build_parent_engagement(raw_dir)
    df_master = df_master.merge(df_parent, on="enrollment_id", how="left")

    print("=== [PHASE 6 ETL] 7. Aggregating Term 1 Financial Hardship & Billing ===")
    df_finance = build_finance_features(raw_dir)
    df_master = df_master.merge(df_finance, on="enrollment_id", how="left")

    print("=== [PHASE 6 ETL] 8. Computing Exact Prior-Year and Cumulative Student Lags ===")
    df_history = build_historical_features(db_path)
    df_master = df_master.merge(
        df_history.drop(columns=["student_id", "academic_year_id"]),
        on="enrollment_id",
        how="left",
    )

    print("=== [PHASE 6 ETL] 9. Joining School Context & Authoritative Prior-Year Metrics ===")
    df_school = build_school_context(raw_dir)
    df_master = df_master.merge(
        df_school,
        on=["school_id", "academic_year_id"],
        how="left",
    )
    # Geographic alignment indicators
    df_master["is_attending_home_area"] = (
        df_master["home_area_id"] == df_master["area_id"]
    ).astype(int)
    df_master["is_attending_home_governorate"] = (
        df_master["home_governorate_id"] == df_master["governorate_id"]
    ).astype(int)

    print("=== [PHASE 6 ETL] 10. Joining Class-Level Teacher Context ===")
    df_teacher = build_teacher_context(raw_dir)
    df_master = df_master.merge(
        df_teacher,
        on=["academic_year_id", "class_id"],
        how="left",
    )

    print("=== [PHASE 6 ETL] 11. Joining Student Transfer History ===")
    df_transfer = build_transfer_history(raw_dir)
    df_master = df_master.merge(df_transfer, on="enrollment_id", how="left")

    print("=== [PHASE 6 ETL] 12. Attaching Ground-Truth Supervised Targets ===")
    # Read ground-truth targets from canonical Fact_Academic_Records
    acad_full_path = raw_dir / "facts" / "fact_academic_records.parquet"
    df_targets = pq.read_table(
        acad_full_path,
        columns=["enrollment_id", "final_gpa_score", "at_risk"],
    ).to_pandas().rename(columns={
        "final_gpa_score": "target_final_gpa_score",
        "at_risk": "target_at_risk",
    })
    df_master = df_master.merge(df_targets, on="enrollment_id", how="left")

    # Invariant Verification
    assert len(df_master) == 1_161_519, f"Row count {len(df_master)} != 1,161,519"
    assert df_master["enrollment_id"].is_unique, "enrollment_id is not unique"
    assert not df_master.duplicated(["student_id", "academic_year_id"]).any(), "Duplicate student-year grain detected"
    assert df_master["target_final_gpa_score"].isna().sum() == 0, "Missing final_gpa_score target values"
    assert df_master["target_at_risk"].isna().sum() == 0, "Missing at_risk target values"
    assert df_master["target_at_risk"].sum() == 140_051, f"Canonical At_Risk {df_master['target_at_risk'].sum()} != 140,051"

    print("=== [PHASE 6 ETL] 13. Building Feature Catalog & Timing Registry ===")
    # Define Column Roles and Predictor Candidates
    split_metadata_keys = {
        "enrollment_id",
        "student_id",
        "academic_year_id",
        "school_id",
        "class_id",
        "initial_school_id",
        "home_governorate_id",
        "home_area_id",
        "governorate_id",
        "area_id",
        "initial_enrollment_year_id",
        "prior_year_source_year",
        "school_prior_year_source_year",
    }
    targets = {"target_final_gpa_score", "target_at_risk"}

    catalog_entries = []
    timing_entries = []

    for col in df_master.columns:
        dtype_str = str(df_master[col].dtype)
        is_id = col in split_metadata_keys
        is_target = col in targets
        is_quarantine = col in QUARANTINED_FIELDS

        # Determine Role
        if col in ["enrollment_id", "student_id"]:
            role = ROLE_IDENTIFIER
        elif col in ["academic_year_id", "school_id", "class_id"]:
            role = ROLE_JOIN_KEY
        elif col in [
            "prior_year_source_year",
            "school_prior_year_source_year",
            "initial_school_id",
            "initial_enrollment_year_id",
            "home_governorate_id",
            "home_area_id",
            "governorate_id",
            "area_id",
        ]:
            role = ROLE_NON_MODEL_METADATA
        elif is_target:
            role = ROLE_TARGET
        elif is_quarantine:
            role = ROLE_QUARANTINED
        elif col.startswith("prior_year_") or col.startswith("cumulative_") or col.startswith("previous_") or col.startswith("years_since_") or col == "historical_gpa_trend":
            role = ROLE_HISTORICAL_FEATURE
        elif col.startswith("school_") or col.startswith("class_") or col.startswith("is_attending_"):
            role = ROLE_CONTEXT_FEATURE
        elif col.startswith("term1_"):
            role = ROLE_TERM1_FEATURE
        else:
            role = ROLE_STATIC_FEATURE

        # Candidate eligibility: Allowed known-at-cutoff features, excluding identifiers and targets
        is_candidate = (
            not is_id
            and not is_target
            and not is_quarantine
            and role not in [ROLE_IDENTIFIER, ROLE_JOIN_KEY, ROLE_NON_MODEL_METADATA, ROLE_QUARANTINED, ROLE_TARGET]
        )

        sensitive_flag = col in SENSITIVE_OR_PROXY_FEATURES or "gender" in col or "tuition" in col or "hardship" in col
        fairness_flag = sensitive_flag

        catalog_entries.append(FeatureCatalogEntry(
            feature_name=col,
            source_table="Various" if not col.startswith("term1_") else "Fact_*_term1",
            source_column_or_formula="Derived" if "_" in col else col,
            data_type=dtype_str,
            role=role,
            availability_time=PREDICTION_CUTOFF_STAGE if not is_target else "END_OF_YEAR",
            aggregation_rule="EnrollmentGrain" if not col.startswith("school_") else "SchoolYearLag",
            lag="1_year" if "prior_year_" in col else ("cumulative" if "cumulative_" in col else "none"),
            candidate_for_regression=is_candidate,
            candidate_for_classification=is_candidate,
            identifier_flag=is_id,
            quarantine_flag=is_quarantine,
            sensitive_or_proxy_flag=sensitive_flag,
            fairness_review_required=fairness_flag,
            notes="Predictor candidate for Term 1 cutoff" if is_candidate else f"Role: {role}",
        ).to_dict())

        timing_entries.append(FeatureTimingEntry(
            feature_name=col,
            earliest_availability="At_Enrollment" if role in [ROLE_IDENTIFIER, ROLE_JOIN_KEY, ROLE_STATIC_FEATURE] else ("Prior_Year" if role == ROLE_HISTORICAL_FEATURE else PREDICTION_CUTOFF_STAGE),
            latest_source_period="Term_1" if not is_target else "End_Of_Year",
            current_year_or_lagged="Lagged" if role == ROLE_HISTORICAL_FEATURE or "prior_year" in col else "Current_Year",
            allowed_by_end_term1=(role != ROLE_TARGET and not is_quarantine and not any(sub in col for sub in ["term2", "final_gpa_score", "at_risk"] if not is_target)),
            target_or_predictor="TARGET" if is_target else ("METADATA" if is_id else "PREDICTOR"),
            reason="Ground truth target" if is_target else ("Split/join key metadata" if is_id else "Observable prior to Term 1 cutoff"),
        ).to_dict())

    df_catalog = pd.DataFrame(catalog_entries)
    df_timing = pd.DataFrame(timing_entries)

    catalog_csv_path = fs_dir / "feature_catalog.csv"
    timing_csv_path = fs_dir / "feature_timing_registry.csv"
    df_catalog.to_csv(catalog_csv_path, index=False)
    df_timing.to_csv(timing_csv_path, index=False)

    print("=== [PHASE 6 ETL] 14. Exporting Master Feature Store & Modeling Views ===")
    master_parquet_path = fs_dir / "ml_master_feature_store.parquet"
    df_master.to_parquet(master_parquet_path, index=False, engine="pyarrow", compression="snappy")

    # Export Dedicated Modeling Views (Guardrail 2: Cross-Target Isolation)
    candidate_cols = df_catalog[df_catalog["candidate_for_regression"]]["feature_name"].tolist()
    split_cols = ["enrollment_id", "student_id", "academic_year_id", "school_id", "grade_level_id"]

    # 1. Regression View: candidate predictors + split keys + target_final_gpa_score (NO At_Risk!)
    reg_cols = split_cols + [c for c in candidate_cols if c not in split_cols] + ["target_final_gpa_score"]
    df_reg = df_master[reg_cols].copy()
    assert "target_at_risk" not in df_reg.columns, "Critical Leakage: target_at_risk found in regression dataset"
    reg_parquet_path = model_dir / "regression_dataset.parquet"
    df_reg.to_parquet(reg_parquet_path, index=False, engine="pyarrow", compression="snappy")

    # 2. Classification View: candidate predictors + split keys + target_at_risk (NO Final_GPA_Score!)
    clf_cols = split_cols + [c for c in candidate_cols if c not in split_cols] + ["target_at_risk"]
    df_clf = df_master[clf_cols].copy()
    assert "target_final_gpa_score" not in df_clf.columns, "Critical Leakage: target_final_gpa_score found in classification dataset"
    clf_parquet_path = model_dir / "classification_dataset.parquet"
    df_clf.to_parquet(clf_parquet_path, index=False, engine="pyarrow", compression="snappy")

    elapsed_seconds = round(time.time() - start_time, 2)
    print(f"=== [PHASE 6 ETL] Completed in {elapsed_seconds}s ===")

    # 15. Create Feature Store Manifest
    manifest = {
        "manifest_version": "1.0.0",
        "phase": "Phase 6 ETL + Master Feature Store Construction",
        "status": "CERTIFIED_FEATURE_STORE_V1",
        "creation_timestamp": pd.Timestamp.now().isoformat(),
        "input_baseline_manifest": "data/raw/metadata/phase5_1_corrected_manifest.json",
        "master_feature_store": {
            "path": "data/processed/feature_store/ml_master_feature_store.parquet",
            "row_count": len(df_master),
            "column_count": len(df_master.columns),
            "sha256": compute_sha256(master_parquet_path),
            "size_bytes": master_parquet_path.stat().st_size,
            "unique_enrollment_id": int(df_master["enrollment_id"].nunique()),
            "unique_student_year": int(len(df_master)),
        },
        "regression_dataset": {
            "path": "data/processed/modeling/regression_dataset.parquet",
            "row_count": len(df_reg),
            "column_count": len(df_reg.columns),
            "target": "target_final_gpa_score",
            "sha256": compute_sha256(reg_parquet_path),
            "size_bytes": reg_parquet_path.stat().st_size,
        },
        "classification_dataset": {
            "path": "data/processed/modeling/classification_dataset.parquet",
            "row_count": len(df_clf),
            "column_count": len(df_clf.columns),
            "target": "target_at_risk",
            "sha256": compute_sha256(clf_parquet_path),
            "size_bytes": clf_parquet_path.stat().st_size,
        },
        "feature_catalog": {
            "path": "data/processed/feature_store/feature_catalog.csv",
            "sha256": compute_sha256(catalog_csv_path),
            "total_features": len(df_catalog),
            "candidate_predictors_count": len(candidate_cols),
        },
        "feature_timing_registry": {
            "path": "data/processed/feature_store/feature_timing_registry.csv",
            "sha256": compute_sha256(timing_csv_path),
        },
        "runtime_metrics": {
            "elapsed_seconds": elapsed_seconds,
            "interpreter": sys.executable,
        },
        "target_metrics": {
            "canonical_at_risk_count": int(df_master["target_at_risk"].sum()),
            "canonical_at_risk_prevalence": float(df_master["target_at_risk"].mean()),
            "final_gpa_score_mean": float(df_master["target_final_gpa_score"].mean()),
            "final_gpa_score_std": float(df_master["target_final_gpa_score"].std()),
        },
    }

    manifest_path = fs_dir / "feature_store_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parent.parent.parent
    run_feature_store_etl(root_dir)
