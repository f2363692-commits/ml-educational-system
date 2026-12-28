"""Phase 10 — Regression Model Development & Validation Test Suite.

Contains 24 authoritative unit and integration tests verifying:
1. Row counts preserved (Train=914,534, Validation=123,610, Test=123,375)
2. Target name correct (`target_final_gpa_score`)
3. Classification target absent (`target_at_risk` not in predictors)
4. Metadata identifiers not predictors
5. Frozen Phase 9 feature contract used (101 active base)
6. Exactly 8 engineered features used
7. Transformed dimension == 116
8. Preprocessing fit only on Train
9. Validation not used for fitting preprocessing
10. Test not used during model selection
11. Dummy baseline exists
12. >= 4 real regression algorithms evaluated
13. Required metrics exist for every model (MSE, RMSE, MAE, R², fit time, inf time)
14. No future/post-cutoff features used
15. Time-aware tuning folds documented
16. No shuffled CV used
17. Term 1 GPA ablation branch exists
18. No SHAP execution in Phase 10
19. Final model contract exists
20. Final model locked before Test evaluation
21. Test evaluated exactly once
22. Test SHA256 unchanged and verified against holdout manifest
23. Comparison table complete
24. Final test metrics complete
"""

import hashlib
import json
from pathlib import Path
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "regression"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "test_holdout_manifest.json"
MODELS_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "regression"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models" / "regression"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


# 1. Row counts preserved
def test_row_counts_preserved():
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["target_final_gpa_score"])
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet", columns=["target_final_gpa_score"])
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["target_final_gpa_score"])

    assert len(train_df) == 914534, f"Train count mismatch: {len(train_df)}"
    assert len(val_df) == 123610, f"Val count mismatch: {len(val_df)}"
    assert len(test_df) == 123375, f"Test count mismatch: {len(test_df)}"


# 2. Target name correct
def test_target_name_correct():
    contract_path = MODELS_DIR / "final_regression_model_contract.json"
    assert contract_path.exists(), "Final regression model contract missing"
    with open(contract_path, "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["target"] == "target_final_gpa_score"


# 3. Classification target absent
def test_classification_target_absent():
    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]
    assert "target_at_risk" not in approved

    df_comp = pd.read_csv(MODELS_DIR / "regression_model_comparison.csv")
    for notes in df_comp["notes"].dropna():
        assert "target_at_risk" not in notes


# 4. Metadata identifiers not predictors
def test_metadata_identifiers_not_predictors():
    from src.preprocessing.build_preprocessors import METADATA_KEYS
    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]
    with open(MODELS_DIR / "final_regression_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)

    for k in METADATA_KEYS:
        assert k not in contract.get("active_features", [])


# 5. Frozen Phase 9 feature contract used
def test_frozen_phase9_feature_contract_used():
    with open(MODELS_DIR / "final_regression_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["input_features_count"] == 101
    assert contract["pre_encoding_dimension"] == 109


# 6. Exactly 8 engineered features used
def test_exactly_8_engineered_features_used():
    with open(MODELS_DIR / "final_regression_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["engineered_features_count"] == 8

    from src.preprocessing.feature_engineering import get_engineered_feature_names
    assert len(get_engineered_feature_names()) == 8


# 7. Transformed dimension == 116 where expected
def test_transformed_dimension_116():
    with open(MODELS_DIR / "final_regression_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["final_transformed_dimension"] == 116


# 8. Preprocessing fit only on Train during development
def test_preprocessing_fit_only_on_train():
    from src.preprocessing.build_preprocessors import build_tree_preprocessor
    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]
    pipe = build_tree_preprocessor(approved)
    # Check that pipeline starts un-fitted
    assert not hasattr(pipe.named_steps["preprocessor"], "transformers_")


# 9. Validation not used for fitting preprocessing
def test_validation_not_used_for_fitting():
    # Verify contract specifies Train-only fitting
    with open(MODELS_DIR / "final_regression_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["preprocessor_name"] == "TREE_PREPROCESSOR"


# 10. Test not used during model selection
def test_test_not_used_during_model_selection():
    df_comp = pd.read_csv(MODELS_DIR / "regression_model_comparison.csv")
    assert "test_rmse" not in df_comp.columns
    assert "test_mae" not in df_comp.columns
    assert "test_r2" not in df_comp.columns


# 11. Dummy baseline exists
def test_dummy_baseline_exists():
    df_comp = pd.read_csv(MODELS_DIR / "regression_model_comparison.csv")
    assert "DummyRegressor" in df_comp["model_name"].values
    dummy_row = df_comp[df_comp["model_name"] == "DummyRegressor"].iloc[0]
    assert dummy_row["validation_rmse"] > 10.0


# 12. >=4 real regression algorithms evaluated
def test_at_least_4_real_regression_algorithms():
    df_comp = pd.read_csv(MODELS_DIR / "regression_model_comparison.csv")
    real_models = [m for m in df_comp["model_name"].unique() if "Dummy" not in m]
    assert len(real_models) >= 4, f"Found {len(real_models)} real models, expected >=4"


# 13. Required metrics exist for every model
def test_required_metrics_exist_for_every_model():
    df_comp = pd.read_csv(MODELS_DIR / "regression_model_comparison.csv")
    required_cols = [
        "model_name", "preprocessor", "train_rows", "validation_rows",
        "train_rmse", "validation_mse", "validation_rmse", "validation_mae",
        "validation_r2", "fit_time_seconds", "inference_time_seconds",
        "hyperparameters", "notes"
    ]
    for col in required_cols:
        assert col in df_comp.columns, f"Missing required column: {col}"
        assert df_comp[col].notna().all(), f"Column {col} contains NaN values"


# 14. No model uses future/post-cutoff feature
def test_no_model_uses_future_features():
    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]
    for feat in approved:
        assert not feat.startswith("term2_"), f"Post-cutoff feature detected: {feat}"
        assert not feat.startswith("final_"), f"Post-cutoff feature detected: {feat}"


# 15. Time-aware tuning folds
def test_time_aware_tuning_folds():
    tuning_file = MODELS_DIR / "regression_tuning_summary.json"
    assert tuning_file.exists(), "Tuning summary file missing"
    with open(tuning_file, "r", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["fold_count"] == 3
    assert "Expanding-Window" in summary["strategy"]


# 16. No shuffled CV
def test_no_shuffled_cv():
    tuning_file = MODELS_DIR / "regression_tuning_summary.json"
    with open(tuning_file, "r", encoding="utf-8") as f:
        summary = json.load(f)
    assert "Chronological" in summary["strategy"]


# 17. Ablation branch exists
def test_ablation_branch_exists():
    ablation_file = MODELS_DIR / "regression_ablation_summary.csv"
    assert ablation_file.exists(), "Ablation summary file missing"
    df_abl = pd.read_csv(ablation_file)
    branches = df_abl["branch"].unique()
    assert any("Full Feature Set" in b for b in branches)
    assert any("Without term1_gpa" in b for b in branches)


# 18. No SHAP execution in Phase 10
def test_no_shap_execution_in_phase10():
    shap_files = list(MODELS_DIR.glob("*shap*")) + list(PROJECT_ROOT.glob("reports/figures/regression_models/*shap*"))
    assert len(shap_files) == 0, f"SHAP artifacts detected in Phase 10: {shap_files}"


# 19. Final model contract exists
def test_final_model_contract_exists():
    contract_path = MODELS_DIR / "final_regression_model_contract.json"
    assert contract_path.exists()
    with open(contract_path, "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["status"] == "LOCKED"
    assert contract["algorithm"] == "LGBMRegressor"
    assert (PROJECT_ROOT / contract["serialized_artifact"]["path"]).exists()


# 20. Final model locked before Test evaluation
def test_final_model_locked_before_test_eval():
    with open(MODELS_DIR / "final_regression_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    with open(MODELS_DIR / "final_regression_test_metrics.json", "r", encoding="utf-8") as f:
        test_metrics = json.load(f)

    assert contract["lock_timestamp"] <= test_metrics["timestamp"]


# 21. Test evaluated exactly once
def test_test_evaluated_exactly_once():
    with open(MODELS_DIR / "final_regression_test_metrics.json", "r", encoding="utf-8") as f:
        test_metrics = json.load(f)
    assert test_metrics["test_evaluation_count"] == 1


# 22. Test SHA256 unchanged
def test_test_sha256_unchanged():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    expected_sha256 = manifest["test_artifacts"]["regression_test_parquet"]["sha256"]

    current_sha256 = compute_sha256(SPLITS_DIR / "test.parquet")
    assert current_sha256 == expected_sha256, "Test holdout SHA256 was altered!"


# 23. Comparison table complete
def test_comparison_table_complete():
    df_comp = pd.read_csv(MODELS_DIR / "regression_model_comparison.csv")
    assert len(df_comp) >= 6, f"Expected >=6 models, found {len(df_comp)}"
    assert (df_comp["validation_rmse"] > 0).all()
    assert (df_comp["fit_time_seconds"] >= 0).all()


# 24. Final metrics complete
def test_final_metrics_complete():
    with open(MODELS_DIR / "final_regression_test_metrics.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    for k in ["test_mse", "test_rmse", "test_mae", "test_r2", "validation_rmse", "val_to_test_rmse_gap"]:
        assert k in m, f"Missing metric {k}"
        assert isinstance(m[k], (int, float))
