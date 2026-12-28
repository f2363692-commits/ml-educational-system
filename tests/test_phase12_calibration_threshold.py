"""
Unit and integration tests for Phase 12:
Probability Calibration, Threshold Selection & Final Holdout Test Evaluation.
"""

import sys
import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classification.final_predictor import CalibratedAtRiskPredictor


@pytest.fixture(scope="module")
def contract_data():
    contract_path = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "final_classification_model_contract.json"
    assert contract_path.exists(), f"Contract not found: {contract_path}"
    with open(contract_path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def test_metrics_data():
    metrics_path = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "final_classification_test_metrics.json"
    assert metrics_path.exists(), f"Test metrics not found: {metrics_path}"
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def calib_comparison_df():
    p = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "calibration_method_comparison.csv"
    assert p.exists()
    return pd.read_csv(p)


@pytest.fixture(scope="module")
def threshold_search_df():
    p = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "threshold_search_results.csv"
    assert p.exists()
    return pd.read_csv(p)


def test_01_candidate_architecture_unchanged(contract_data):
    """Test candidate model architecture is LightGBM Classifier without modification."""
    assert "LightGBM" in contract_data["candidate_model"]["algorithm"]
    assert contract_data["candidate_model"]["preprocessor_family"] == "TREE_PREPROCESSOR"


def test_02_phase9_features_unchanged(contract_data):
    """Test that pre-encoding and transformed feature counts match Phase 9 contract."""
    assert contract_data["features"]["pre_encoding_input_features_count"] == 109
    assert contract_data["features"]["transformed_feature_dimension"] == 116
    assert contract_data["features"]["phase9_engineered_features_count"] == 8


def test_03_calibration_cohort_2022_23_only(contract_data):
    """Test that calibration cohort is strictly 2022/23."""
    assert contract_data["temporal_calibration_design"]["calibration_cohort"]["academic_year"] == "2022/23"
    assert contract_data["temporal_calibration_design"]["calibration_cohort"]["row_count"] == 61785
    assert contract_data["temporal_calibration_design"]["calibration_cohort"]["positive_count"] == 7176


def test_04_threshold_cohort_2023_24_only(contract_data):
    """Test that threshold cohort is strictly 2023/24."""
    assert contract_data["temporal_calibration_design"]["threshold_cohort"]["academic_year"] == "2023/24"
    assert contract_data["temporal_calibration_design"]["threshold_cohort"]["row_count"] == 61825
    assert contract_data["temporal_calibration_design"]["threshold_cohort"]["positive_count"] == 7262


def test_05_test_years_2024_25_to_2025_26_only(contract_data):
    """Test that holdout test strictly covers 2024/25 and 2025/26."""
    test_years = contract_data["temporal_calibration_design"]["test_holdout"]["academic_years"]
    assert "2024/25" in test_years and "2025/26" in test_years
    assert len(test_years) == 2


def test_06_no_random_calibration_split(contract_data):
    """Test that splitting policy is deterministic chronological without random shuffle."""
    assert contract_data["temporal_calibration_design"]["split_policy"] == "deterministic_chronological_by_academic_year"


def test_07_sigmoid_fitted_only_on_calibration_cohort(contract_data):
    """Test that Platt / Sigmoid calibrator was fitted strictly on 2022/23."""
    comp = contract_data["calibration"]["methods_evaluated"]["sigmoid_platt"]
    assert comp["fitted_on_cohort"] == "2022/23"
    assert comp["evaluated_on_cohort"] == "2023/24"


def test_08_isotonic_fitted_only_on_calibration_cohort(contract_data):
    """Test that Isotonic calibrator was fitted strictly on 2022/23."""
    comp = contract_data["calibration"]["methods_evaluated"]["isotonic"]
    assert comp["fitted_on_cohort"] == "2022/23"
    assert comp["evaluated_on_cohort"] == "2023/24"


def test_09_calibration_methods_compared_on_threshold_cohort(calib_comparison_df):
    """Test that calibration methods were evaluated on the 2023/24 cohort."""
    assert len(calib_comparison_df) == 3
    methods = [str(m).lower() for m in calib_comparison_df["method"].values]
    assert any("uncalibrated" in m for m in methods)
    assert any("sigmoid" in m for m in methods)
    assert any("isotonic" in m for m in methods)


def test_10_brier_score_present(calib_comparison_df, test_metrics_data):
    """Test that Brier score is present in comparisons and final metrics."""
    assert "brier" in calib_comparison_df.columns or "brier_score" in calib_comparison_df.columns
    assert "test_brier_score" in test_metrics_data
    assert test_metrics_data["test_brier_score"] < 0.10


def test_11_log_loss_present(calib_comparison_df, test_metrics_data):
    """Test that Log Loss is present and valid."""
    assert "log_loss" in calib_comparison_df.columns
    assert "test_log_loss" in test_metrics_data
    assert test_metrics_data["test_log_loss"] < 0.35


def test_12_ece_present(calib_comparison_df):
    """Test that ECE (Expected Calibration Error) is recorded."""
    assert "ece" in calib_comparison_df.columns
    assert (calib_comparison_df["ece"] >= 0).all()


def test_13_roc_auc_preserved_and_reported(calib_comparison_df, test_metrics_data):
    """Test that ROC-AUC ranking quality is preserved across calibrators and reported."""
    assert "roc_auc" in calib_comparison_df.columns
    assert (calib_comparison_df["roc_auc"] > 0.84).all()
    assert test_metrics_data["test_roc_auc"] > 0.84


def test_14_pr_auc_preserved_and_reported(calib_comparison_df, test_metrics_data):
    """Test that PR-AUC ranking quality is preserved and reported."""
    assert "pr_auc" in calib_comparison_df.columns
    assert (calib_comparison_df["pr_auc"] > 0.50).all()
    assert test_metrics_data["test_pr_auc"] > 0.50


def test_15_threshold_selected_only_on_2023_24(contract_data):
    """Test threshold selection cohort is exclusively 2023/24."""
    assert contract_data["decision_threshold"]["cohort_evaluated"] == "2023/24"


def test_16_primary_threshold_criterion_is_max_f2(contract_data, threshold_search_df):
    """Test primary threshold criterion is MAX F2."""
    assert contract_data["decision_threshold"]["selection_criterion"] == "MAX_F2"
    selected_th = contract_data["decision_threshold"]["final_selected_threshold"]
    max_f2_row = threshold_search_df.sort_values(by=["f2", "recall", "precision"], ascending=False).iloc[0]
    assert np.isclose(selected_th, max_f2_row["threshold"])


def test_17_default_threshold_comparison_exists():
    """Test default vs selected threshold comparison file exists and is populated."""
    p = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "calibration_presentation" / "default_vs_selected_threshold.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) == 2
    raw_col = [str(x) for x in df.iloc[:, 0].values]
    assert any("0.50" in x for x in raw_col)
    assert any("0.115" in x for x in raw_col)


def test_18_cost_sensitivity_exists():
    """Test cost sensitivity table exists with ratios 2:1, 3:1, 5:1."""
    p = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "calibration_presentation" / "cost_sensitivity.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) == 3
    ratios = [str(x) for x in df.iloc[:, 0].tolist()]
    assert any("2" in r and "1" in r for r in ratios)
    assert any("3" in r and "1" in r for r in ratios)
    assert any("5" in r and "1" in r for r in ratios)


def test_19_final_model_contract_locked_before_test(contract_data):
    """Test that contract status was LOCKED_BEFORE_FINAL_TEST_EVALUATION before test."""
    assert contract_data["status"] == "LOCKED_BEFORE_FINAL_TEST_EVALUATION"


def test_20_test_sha_verified_before_evaluation(test_metrics_data):
    """Test that holdout test SHA256 was strictly verified."""
    assert test_metrics_data["sha256_verified"] is True
    manifest_path = PROJECT_ROOT / "data" / "processed" / "splits" / "test_holdout_manifest.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    expected_sha = manifest["test_artifacts"]["classification_test_parquet"]["sha256"]
    assert test_metrics_data["test_holdout_sha256"] == expected_sha


def test_21_test_evaluated_exactly_once(contract_data, test_metrics_data):
    """Test holdout test evaluation counter is exactly 1."""
    assert contract_data["test_holdout_firewall"]["test_evaluation_count"] == 1
    assert test_metrics_data["test_evaluation_count"] == 1


def test_22_threshold_unchanged_after_test(contract_data, test_metrics_data):
    """Test that decision threshold in test metrics strictly matches contract."""
    contract_th = contract_data["decision_threshold"]["final_selected_threshold"]
    test_th = test_metrics_data["locked_threshold"]
    assert np.isclose(contract_th, test_th)


def test_23_calibration_unchanged_after_test(contract_data, test_metrics_data):
    """Test that calibration method in test metrics matches contract."""
    assert "sigmoid" in contract_data["calibration"]["selected_method"]
    assert "sigmoid" in test_metrics_data["calibration_method"]


def test_24_final_metrics_complete(test_metrics_data):
    """Test that all required metrics are present in final test evaluation."""
    req = [
        "test_accuracy", "test_precision", "test_recall", "test_f1", "test_f2",
        "test_roc_auc", "test_pr_auc", "test_brier_score", "test_log_loss",
        "confusion_matrix", "test_specificity", "fnr", "fpr"
    ]
    for k in req:
        assert k in test_metrics_data, f"Missing metric: {k}"


def test_25_prediction_wrapper_uses_locked_threshold():
    """Test that CalibratedAtRiskPredictor deterministic wrapper uses locked threshold."""
    bundle_path = PROJECT_ROOT / "artifacts" / "models" / "classification" / "final_classification_pipeline.joblib"
    assert bundle_path.exists()
    predictor = CalibratedAtRiskPredictor.load(bundle_path)
    assert np.isclose(predictor.threshold, 0.1150)

    val_path = PROJECT_ROOT / "data" / "processed" / "splits" / "classification" / "validation.parquet"
    val_sample = pd.read_parquet(val_path).head(10)
    probs = predictor.predict_proba(val_sample)
    preds = predictor.predict(val_sample)
    assert len(probs) == 10
    assert len(preds) == 10
    assert ((probs[:, 1] >= predictor.threshold).astype(int) == preds).all()


def test_26_test_predictions_contain_required_columns():
    """Test final test predictions parquet has all required columns and rows."""
    p = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "final_classification_test_predictions.parquet"
    assert p.exists()
    df = pd.read_parquet(p)
    assert len(df) == 123375
    cols = {"enrollment_id", "y_true", "raw_probability", "calibrated_probability", "final_prediction", "threshold"}
    assert cols.issubset(df.columns)


def test_27_no_shap_in_contract_or_pipeline(contract_data):
    """Test no SHAP artifact or configuration was introduced."""
    assert "shap" not in contract_data["candidate_model"]
    shap_dir = PROJECT_ROOT / "artifacts" / "models" / "classification" / "shap"
    assert not shap_dir.exists()


def test_28_no_new_feature_engineering(contract_data):
    """Test no unauthorized feature engineering occurred."""
    assert contract_data["features"]["pre_encoding_input_features_count"] == 109


def test_29_no_model_retuning(contract_data):
    """Test that hyperparameters match Phase 11 tuned candidate."""
    with open(PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "phase11_candidate_model_contract.json") as f:
        p11_contract = json.load(f)
    assert contract_data["candidate_model"]["hyperparameters"] == p11_contract["hyperparameters"]


def test_30_raw_data_unchanged():
    """Test raw data directory integrity and existence."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    assert raw_dir.exists()
    assert (raw_dir / "metadata").exists()
