"""Phase 9 Preprocessing Validation Script.

Runs all validation checks to confirm Train-only fitting discipline,
Test holdout firewall, and pipeline integrity.
"""
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
PREPROC_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessing"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def validate_phase9_preprocessing():
    """Run all Phase 9 validation checks."""
    print("=" * 60)
    print("PHASE 9 — PREPROCESSING VALIDATION")
    print("=" * 60)

    # 1. Verify Test holdout hashes unchanged
    with open(SPLITS_DIR / "test_holdout_manifest.json") as f:
        test_manifest = json.load(f)

    reg_test_sha = test_manifest["test_artifacts"]["regression_test_parquet"]["sha256"]
    clf_test_sha = test_manifest["test_artifacts"]["classification_test_parquet"]["sha256"]

    assert compute_sha256(SPLITS_DIR / "regression" / "test.parquet") == reg_test_sha, "Regression test file modified!"
    assert compute_sha256(SPLITS_DIR / "classification" / "test.parquet") == clf_test_sha, "Classification test file modified!"
    print("[OK] Test holdout files unchanged")

    # 2. Verify Phase 8 Train/Validation hashes unchanged
    with open(SPLITS_DIR / "temporal_split_manifest.json") as f:
        sm = json.load(f)

    for key, relpath in [
        ("regression_train", "regression/train.parquet"),
        ("regression_validation", "regression/validation.parquet"),
        ("classification_train", "classification/train.parquet"),
        ("classification_validation", "classification/validation.parquet"),
    ]:
        expected = sm["output_files"][key]["sha256"]
        actual = compute_sha256(SPLITS_DIR / relpath)
        assert actual == expected, f"Phase 8 artifact modified: {relpath}"
    print("[OK] Phase 8 Train/Validation hashes unchanged")

    # 3. Verify 105 approved features per task
    with open(AUDIT_DIR / "regression_approved_features.txt") as f:
        reg_app = [l.strip() for l in f if l.strip()]
    with open(AUDIT_DIR / "classification_approved_features.txt") as f:
        clf_app = [l.strip() for l in f if l.strip()]
    assert len(reg_app) == 105
    assert len(clf_app) == 105
    print("[OK] 105 approved features per task confirmed")

    # 4. Verify modeling contracts exist and are complete
    for fname in ["regression_modeling_contract.json", "classification_modeling_contract.json"]:
        contract_path = PREPROC_DIR / fname
        assert contract_path.exists(), f"{fname} missing"
        with open(contract_path) as f:
            contract = json.load(f)
        assert contract["fit_scope"] == "TRAIN_ONLY"
        assert contract["test_fit_calls"] == 0 if "test_fit_calls" in contract else True
        assert "preprocessing_branches" in contract
        assert "LINEAR_DISTANCE_PREPROCESSOR" in contract["preprocessing_branches"]
        assert "TREE_PREPROCESSOR" in contract["preprocessing_branches"]
    print("[OK] Modeling contracts exist and complete")

    # 5. Verify feature type registry exists
    reg_path = PREPROC_DIR / "feature_type_registry.csv"
    assert reg_path.exists()
    df_types = pd.read_csv(reg_path)
    assert len(df_types) == 105
    print(f"[OK] Feature type registry: {len(df_types)} features classified")

    # 6. Verify low-variance audit exists and identifies zero-variance features
    lv_path = PREPROC_DIR / "low_variance_audit.csv"
    assert lv_path.exists()
    df_lv = pd.read_csv(lv_path)
    excluded = df_lv[df_lv["decision"] == "EXCLUDE"]
    assert len(excluded) == 4, f"Expected 4 zero-variance excluded, got {len(excluded)}"
    print(f"[OK] Low-variance audit: {len(excluded)} zero-variance constants identified and excluded")

    # 7. Verify collinearity audit exists
    coll_path = PREPROC_DIR / "linear_collinearity_audit.csv"
    assert coll_path.exists()
    df_coll = pd.read_csv(coll_path)
    assert len(df_coll) > 0
    print(f"[OK] Linear collinearity audit: {len(df_coll)} high-correlation pairs documented")

    # 8. Verify Phase 9 engineered feature registry
    fe_reg_path = PREPROC_DIR / "phase9_engineered_feature_registry.csv"
    assert fe_reg_path.exists()
    df_fe = pd.read_csv(fe_reg_path)
    assert len(df_fe) >= 6, f"Expected ≥6 engineered features, got {len(df_fe)}"
    # All must be cutoff_safe
    assert df_fe["cutoff_safe"].all(), "Non-cutoff-safe engineered feature detected!"
    # No target used
    for _, row in df_fe.iterrows():
        inputs = str(row["input_features"]).lower()
        assert "target" not in inputs, f"Target in FE inputs: {row['feature_name']}"
        assert "at_risk" not in inputs or "prior_year_at_risk" in inputs, f"Current at_risk in FE: {row['feature_name']}"
    print(f"[OK] Engineered feature registry: {len(df_fe)} features, 0 leakage violations")

    # 9. Verify classification imbalance contract exists
    imb_path = PREPROC_DIR / "classification_imbalance_contract.md"
    assert imb_path.exists()
    content = imb_path.read_text(encoding="utf-8")
    assert "SMOTENC" in content
    assert "FORBIDDEN" in content or "CRITICAL" in content
    print("[OK] Classification imbalance contract exists with critical prohibitions")

    # 10. Verify EDA figures (6 regression, 6 classification)
    reg_figs = list((PROJECT_ROOT / "reports" / "figures" / "regression").glob("*.png"))
    clf_figs = list((PROJECT_ROOT / "reports" / "figures" / "classification").glob("*.png"))
    assert len(reg_figs) >= 6, f"Expected ≥6 regression figures, found {len(reg_figs)}"
    assert len(clf_figs) >= 6, f"Expected ≥6 classification figures, found {len(clf_figs)}"
    print(f"[OK] EDA figures: {len(reg_figs)} regression, {len(clf_figs)} classification")

    # 11. No preprocessed Test files should exist
    test_preproc_files = list((PREPROC_DIR).glob("*test*"))
    assert len(test_preproc_files) == 0, f"Test preprocessing artifacts found: {test_preproc_files}"
    print("[OK] No Test preprocessing artifacts created")

    print("\n" + "=" * 60)
    print("PHASE 9 VALIDATION: ALL CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    validate_phase9_preprocessing()
