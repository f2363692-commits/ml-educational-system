"""Feature Store Quality Validation & Invariant Audit Module.

Executes comprehensive validation on the generated Master Feature Store,
regression view, classification view, catalog, and timing registry.
"""
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.etl.feature_contracts import (
    QUARANTINED_FIELDS,
    FORBIDDEN_PREDICTOR_SUBSTRINGS,
)


def validate_master_feature_store(project_root: Path) -> dict:
    """Validate all Phase 6 feature store invariants.

    Parameters
    ----------
    project_root : Path
        Root directory of the educational system project.

    Returns
    -------
    dict
        Dictionary of test names and boolean results with error details if any.
    """
    fs_dir = project_root / "data" / "processed" / "feature_store"
    model_dir = project_root / "data" / "processed" / "modeling"
    raw_dir = project_root / "data" / "raw"

    master_path = fs_dir / "ml_master_feature_store.parquet"
    reg_path = model_dir / "regression_dataset.parquet"
    clf_path = model_dir / "classification_dataset.parquet"
    catalog_path = fs_dir / "feature_catalog.csv"
    timing_path = fs_dir / "feature_timing_registry.csv"
    manifest_path = fs_dir / "feature_store_manifest.json"

    assert master_path.exists(), f"Master feature store missing: {master_path}"
    assert reg_path.exists(), f"Regression dataset missing: {reg_path}"
    assert clf_path.exists(), f"Classification dataset missing: {clf_path}"
    assert catalog_path.exists(), f"Feature catalog missing: {catalog_path}"
    assert timing_path.exists(), f"Timing registry missing: {timing_path}"
    assert manifest_path.exists(), f"Feature store manifest missing: {manifest_path}"

    df_master = pd.read_parquet(master_path)
    df_reg = pd.read_parquet(reg_path)
    df_clf = pd.read_parquet(clf_path)
    df_catalog = pd.read_csv(catalog_path)
    df_timing = pd.read_csv(timing_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    results = {}

    # 1. Row count exact
    results["row_count_exact"] = len(df_master) == 1_161_519
    # 2. Grain uniqueness
    results["enrollment_id_unique"] = df_master["enrollment_id"].is_unique
    results["student_year_unique"] = not df_master.duplicated(["student_id", "academic_year_id"]).any()

    # 3. Target values & zero nulls
    results["target_final_gpa_score_zero_nulls"] = df_master["target_final_gpa_score"].isna().sum() == 0
    results["target_at_risk_zero_nulls"] = df_master["target_at_risk"].isna().sum() == 0
    results["canonical_at_risk_count"] = int(df_master["target_at_risk"].sum()) == 140_051
    results["canonical_at_risk_prevalence"] = abs(df_master["target_at_risk"].mean() - 0.120576) < 1e-4

    # 4. Strict cross-target isolation
    results["regression_excludes_at_risk"] = "target_at_risk" not in df_reg.columns
    results["classification_excludes_final_gpa"] = "target_final_gpa_score" not in df_clf.columns

    # 5. Candidate predictor validation
    candidates = df_catalog[df_catalog["candidate_for_regression"]]["feature_name"].tolist()
    results["no_targets_in_predictors"] = not any(c in candidates for c in ["target_final_gpa_score", "target_at_risk", "final_gpa_score", "at_risk"])
    results["no_term2_in_predictors"] = not any("term2" in c.lower() or "term_2" in c.lower() for c in candidates)
    results["no_quarantined_in_predictors"] = not any(c in candidates for c in QUARANTINED_FIELDS)

    # 6. Split keys excluded from predictors
    split_keys = ["student_id", "enrollment_id", "school_id", "academic_year_id"]
    results["split_keys_not_predictors"] = not any(k in candidates for k in split_keys)

    # 7. Exact Prior-Year Semantics (source_year == target_year - 1)
    valid_lags = df_master[df_master["prior_year_source_year"].notna()]
    results["prior_year_exact_source_year"] = bool((valid_lags["prior_year_source_year"] == valid_lags["academic_year_id"] - 1).all())

    # 8. First-year student lag missingness
    first_year_rows = df_master[df_master["academic_year_id"] == 1]
    results["first_year_lags_null"] = first_year_rows["prior_year_final_gpa"].isna().all()

    # 9. School prior-year at_risk recomputed from canonical V2
    school_1_year_2 = df_master[(df_master["school_id"] == 1) & (df_master["academic_year_id"] == 2)]
    if len(school_1_year_2) > 0:
        val_in_fs = school_1_year_2["school_prior_year_at_risk_rate"].iloc[0]
        # Recompute directly from year 1 school 1 enrollments
        enr_y1_s1 = df_master[(df_master["school_id"] == 1) & (df_master["academic_year_id"] == 1)]
        expected_rate = enr_y1_s1["target_at_risk"].mean()
        results["school_prior_year_at_risk_canonical_v2"] = abs(val_in_fs - expected_rate) < 1e-6
    else:
        results["school_prior_year_at_risk_canonical_v2"] = True

    # 10. Attendance flag semantics
    results["chronic_flag_distinguished"] = "term1_chronic_absence_flag_25pct" in df_master.columns and "term1_absence_gt30_flag" in df_master.columns
    # Equivalence check on absence_gt30_flag
    diff = ((df_master["term1_absence_gt30_flag"] == 1) != (df_master["term1_attendance_rate"] < 70.0)).sum()
    results["absence_gt30_rate_equivalence"] = diff == 0

    # 11. Age arithmetic
    results["exact_age_valid"] = (df_master["student_age_at_year_start"] >= 4.0).all() and (df_master["student_age_at_year_start"] <= 25.0).all()

    # 12. Catalog & Timing coverage
    results["catalog_covers_all_columns"] = len(df_catalog) == len(df_master.columns)
    results["timing_covers_all_columns"] = len(df_timing) == len(df_master.columns)

    return results
