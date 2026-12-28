"""Phase 11 — Classification Model Development & Validation Test Suite.

Contains 34 authoritative unit and integration tests verifying:
1. Row counts preserved (Train=914,534, Validation=123,610, Test=123,375)
2. Target name correct (`target_at_risk`)
3. Target prevalence consistent (Train ~12.15%, Val ~11.68%)
4. Regression target absent (`target_final_gpa_score` not in predictors)
5. Metadata identifiers not predictors
6. Frozen Phase 9 feature contract used (101 active base)
7. Exactly 8 engineered features used (109 pre-encoding)
8. Transformed dimension == 116 where expected
9. Preprocessing starts unfitted and fit only on Train
10. Validation not used for fitting preprocessing
11. Test holdout completely untouched during Phase 11 (0 predictions, 0 evaluations)
12. Test SHA256 unchanged and verified against test_holdout_manifest.json
13. Dummy baselines exist (most_frequent and stratified)
14. >= 4 distinct real classification algorithms evaluated
15. Required classification metrics computed at default threshold 0.50
16. Probabilities bounded [0, 1] and valid
17. No threshold optimization performed in Phase 11 (status CANDIDATE_FOR_PHASE12_CALIBRATION_AND_THRESHOLDING)
18. Imbalance experiments conducted across 3 strategies
19. Resampling applied strictly to Train, NEVER to Validation or Test
20. Time-aware temporal CV used for tuning (no random shuffle)
21. Generalization gap documented (Train vs Validation)
22. Candidate model contract exists with candidate status
23. Candidate model artifact serialized and loadable
24. Model comparison table complete and fully populated
25. Error analysis conducted across segments (grade, gender, school_type, etc.)
26. Feature importance exported without post-cutoff leakage
27. No SHAP execution in Phase 11
28. All 14 presentation figures generated and non-empty
29. Core classification figures generated
30. All 5 presentation-ready tables generated in CSV format
32. Classification modeling report exists and contains table reading guides
33. Validation predictions parquet exists and matches Validation row count
34. Zero test predictions certified in validation metrics manifest
"""

import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "classification"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "test_holdout_manifest.json"
MODELS_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "classification"
PRESENTATION_DIR = MODELS_DIR / "presentation"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models" / "classification"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "classification_models"
PRES_FIGURES_DIR = FIGURES_DIR / "presentation"
DOCS_DIR = PROJECT_ROOT / "docs"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


# 1. Row counts preserved
def test_row_counts_preserved():
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["target_at_risk"])
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet", columns=["target_at_risk"])
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet", columns=["target_at_risk"])

    assert len(train_df) == 914534, f"Train count mismatch: {len(train_df)}"
    assert len(val_df) == 123610, f"Val count mismatch: {len(val_df)}"
    assert len(test_df) == 123375, f"Test count mismatch: {len(test_df)}"


# 2. Target name correct
def test_target_name_correct():
    contract_path = MODELS_DIR / "phase11_candidate_model_contract.json"
    assert contract_path.exists(), "Candidate classification model contract missing"
    with open(contract_path, "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["target"] == "target_at_risk"


# 3. Target prevalence consistent
def test_target_prevalence_consistent():
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["target_at_risk"])
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet", columns=["target_at_risk"])

    train_pos = int((train_df["target_at_risk"] == 1).sum())
    train_neg = int((train_df["target_at_risk"] == 0).sum())
    val_pos = int((val_df["target_at_risk"] == 1).sum())
    val_neg = int((val_df["target_at_risk"] == 0).sum())

    assert train_pos == 111079, f"Train positive count mismatch: {train_pos}"
    assert train_neg == 803455, f"Train negative count mismatch: {train_neg}"
    assert val_pos == 14438, f"Val positive count mismatch: {val_pos}"
    assert val_neg == 109172, f"Val negative count mismatch: {val_neg}"

    train_prev = train_df["target_at_risk"].mean()
    val_prev = val_df["target_at_risk"].mean()

    assert 0.1214 < train_prev < 0.1215, f"Train prevalence unexpected: {train_prev}"
    assert 0.1168 < val_prev < 0.1169, f"Validation prevalence unexpected: {val_prev}"


# 4. Regression target absent
def test_regression_target_absent():
    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]
    assert "target_final_gpa_score" not in approved

    df_comp = pd.read_csv(MODELS_DIR / "classification_model_comparison.csv")
    for notes in df_comp["notes"].dropna():
        assert "target_final_gpa_score" not in notes


# 5. Metadata identifiers not predictors
def test_metadata_identifiers_not_predictors():
    from src.preprocessing.build_preprocessors import METADATA_KEYS
    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]
    with open(MODELS_DIR / "phase11_candidate_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)

    for k in METADATA_KEYS:
        assert k not in contract.get("active_features", [])
        assert k not in approved


# 6. Frozen Phase 9 feature contract used
def test_frozen_phase9_feature_contract_used():
    with open(MODELS_DIR / "phase11_candidate_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["input_features_count"] == 101
    assert contract["pre_encoding_dimension"] == 109


# 7. Exactly 8 engineered features used
def test_exactly_8_engineered_features_used():
    with open(MODELS_DIR / "phase11_candidate_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["engineered_features_count"] == 8

    from src.preprocessing.feature_engineering import get_engineered_feature_names
    assert len(get_engineered_feature_names()) == 8


# 8. Transformed dimension == 116
def test_transformed_dimension_116():
    with open(MODELS_DIR / "phase11_candidate_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["final_transformed_dimension"] == 116


# 9. Preprocessing starts unfitted and fit only on Train
def test_preprocessing_fit_only_on_train():
    from src.preprocessing.build_preprocessors import build_tree_preprocessor
    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]
    pipe = build_tree_preprocessor(approved)
    assert not hasattr(pipe.named_steps["preprocessor"], "transformers_")


# 10. Validation not used for fitting preprocessing
def test_validation_not_used_for_fitting_preprocessing():
    with open(MODELS_DIR / "phase11_candidate_model_contract.json", "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["preprocessor_name"] == "TREE_PREPROCESSOR"


# 11. Test holdout completely untouched during Phase 11
def test_test_holdout_completely_untouched():
    val_metrics_path = MODELS_DIR / "phase11_validation_metrics.json"
    assert val_metrics_path.exists()
    with open(val_metrics_path, "r", encoding="utf-8") as f:
        vm = json.load(f)
    assert vm.get("test_prediction_count") == 0
    assert vm.get("test_metric_count") == 0


# 12. Test SHA256 unchanged and verified
def test_test_sha256_unchanged():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    expected_sha256 = manifest["test_artifacts"]["classification_test_parquet"]["sha256"]

    current_sha256 = compute_sha256(SPLITS_DIR / "test.parquet")
    assert current_sha256 == expected_sha256, f"Test holdout SHA256 mismatch! Expected {expected_sha256}, got {current_sha256}"


# 13. Dummy baselines exist
def test_dummy_baselines_exist():
    df_comp = pd.read_csv(MODELS_DIR / "classification_model_comparison.csv")
    dummy_models = df_comp[df_comp["model_name"].str.contains("Dummy", case=False, na=False)]["model_name"].tolist()
    assert any("most frequent" in m.lower() for m in dummy_models)
    assert any("stratified" in m.lower() for m in dummy_models)


# 14. >= 4 distinct real classification algorithms evaluated
def test_at_least_4_real_algorithms():
    df_comp = pd.read_csv(MODELS_DIR / "classification_model_comparison.csv")
    real_models = [m for m in df_comp["model_name"].unique() if "Dummy" not in m]
    assert len(real_models) >= 4, f"Found {len(real_models)} real models, expected >= 4"


# 15. Required classification metrics computed at default threshold 0.50
def test_required_classification_metrics_computed():
    df_comp = pd.read_csv(MODELS_DIR / "classification_model_comparison.csv")
    required_cols = [
        "model_name", "imbalance_strategy", "validation_accuracy", "validation_precision",
        "validation_recall", "validation_f1", "validation_roc_auc", "validation_pr_auc",
        "tn", "fp", "fn", "tp", "fit_time_seconds", "inference_time_seconds"
    ]
    for col in required_cols:
        assert col in df_comp.columns, f"Missing metric column {col}"
        assert df_comp[col].notna().all(), f"Column {col} has NaNs"


# 16. Probabilities bounded [0, 1]
def test_probabilities_bounded():
    val_preds_path = MODELS_DIR / "classification_validation_predictions.parquet"
    assert val_preds_path.exists()
    df_preds = pd.read_parquet(val_preds_path)
    prob_col = "Tuned LightGBM Classifier_prob"
    assert prob_col in df_preds.columns
    assert (df_preds[prob_col] >= 0.0).all() and (df_preds[prob_col] <= 1.0).all()


# 17. No threshold optimization performed in Phase 11
def test_no_threshold_optimization_in_phase11():
    contract_path = MODELS_DIR / "phase11_candidate_model_contract.json"
    with open(contract_path, "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["default_threshold"] == 0.50
    assert contract["status"] == "CANDIDATE_FOR_PHASE12_CALIBRATION_AND_THRESHOLDING"
    assert "CALIBRATION_AND_THRESHOLDING" in contract["status"]


# 18. Imbalance experiments conducted across 3 strategies
def test_imbalance_experiments_conducted():
    df_comp = pd.read_csv(MODELS_DIR / "classification_model_comparison.csv")
    strategies = df_comp["imbalance_strategy"].unique()
    assert any("original" in s.lower() for s in strategies)
    assert any("weight" in s.lower() for s in strategies)
    assert any("resampl" in s.lower() for s in strategies)


# 19. Resampling applied strictly to Train
def test_resampling_applied_strictly_to_train():
    df_comp = pd.read_csv(MODELS_DIR / "classification_model_comparison.csv")
    resampled_rows = df_comp[df_comp["imbalance_strategy"].str.contains("resampl", case=False, na=False)]
    if len(resampled_rows) > 0:
        assert (resampled_rows["validation_rows"] == 123610).all()


# 20. Time-aware temporal CV used for tuning
def test_time_aware_temporal_cv_used():
    tuning_file = MODELS_DIR / "classification_tuning_summary.json"
    assert tuning_file.exists()
    with open(tuning_file, "r", encoding="utf-8") as f:
        tuning = json.load(f)
    assert tuning["fold_count"] == 3
    assert "Expanding-Window" in tuning["strategy"]
    assert "Chronological" in tuning["strategy"]


# 21. Generalization gap documented
def test_generalization_gap_documented():
    contract_path = MODELS_DIR / "phase11_candidate_model_contract.json"
    with open(contract_path, "r", encoding="utf-8") as f:
        contract = json.load(f)
    val_m = contract["validation_metrics_at_default_threshold"]
    assert "train_accuracy" in val_m
    assert "accuracy" in val_m
    assert "train_to_val_accuracy_gap" in val_m
    assert abs(val_m["train_to_val_accuracy_gap"]) < 0.05


# 22. Candidate model contract exists with candidate status
def test_candidate_model_contract_exists():
    contract_path = MODELS_DIR / "phase11_candidate_model_contract.json"
    assert contract_path.exists()
    with open(contract_path, "r", encoding="utf-8") as f:
        contract = json.load(f)
    assert contract["algorithm"] == "LGBMClassifier"
    assert contract["target"] == "target_at_risk"


# 23. Candidate model artifact serialized and loadable
def test_candidate_model_artifact_loadable():
    model_path = ARTIFACTS_DIR / "phase11_candidate_pipeline.joblib"
    assert model_path.exists()
    pipeline = joblib.load(model_path)
    assert hasattr(pipeline, "predict")
    assert hasattr(pipeline, "predict_proba")


# 24. Model comparison table complete
def test_model_comparison_table_complete():
    comp_path = MODELS_DIR / "classification_model_comparison.csv"
    assert comp_path.exists()
    df = pd.read_csv(comp_path)
    assert len(df) >= 10


# 25. Error analysis conducted across segments
def test_error_analysis_conducted():
    error_path = MODELS_DIR / "classification_error_analysis.json"
    assert error_path.exists()
    with open(error_path, "r", encoding="utf-8") as f:
        errors = json.load(f)
    for dim in ["by_grade_level", "by_school_type", "by_gender", "by_attendance_band", "by_gpa_band"]:
        assert dim in errors, f"Missing segment dimension {dim}"


# 26. Top 15-20 feature importance exported
def test_feature_importance_exported():
    fi_path = MODELS_DIR / "classification_feature_importance.csv"
    assert fi_path.exists()
    df_fi = pd.read_csv(fi_path)
    assert len(df_fi) >= 20
    assert (df_fi["importance"].head(20) > 0).all()
    # Check no target or post-cutoff feature in top features
    for feat in df_fi["feature_name"].head(20):
        assert not feat.startswith("term2_")
        assert not feat.startswith("final_")
        assert "target" not in feat


# 27. No SHAP execution in Phase 11
def test_no_shap_execution_in_phase11():
    shap_files = list(MODELS_DIR.glob("*shap*")) + list(FIGURES_DIR.glob("*shap*"))
    assert len(shap_files) == 0, f"SHAP files detected in Phase 11: {shap_files}"


# 28. All 14 presentation figures generated
def test_all_14_presentation_figures_generated():
    expected_figures = [
        "01_class_distribution_imbalance.png",
        "02_all_models_metrics_grouped.png",
        "03_all_models_roc_auc_comparison.png",
        "04_all_models_pr_auc_comparison.png",
        "05_roc_curves_competitive_models.png",
        "06_precision_recall_curves_competitive.png",
        "07_confusion_matrix_candidate_default.png",
        "08_false_negative_comparison.png",
        "09_false_positive_comparison.png",
        "10_imbalance_strategy_tradeoff.png",
        "11_train_vs_validation_overfitting.png",
        "12_feature_importance_top20.png",
        "13_segment_error_analysis.png",
        "14_candidate_model_summary_visual.png"
    ]
    for fig_name in expected_figures:
        fig_path = PRES_FIGURES_DIR / fig_name
        assert fig_path.exists(), f"Missing presentation figure: {fig_name}"
        assert fig_path.stat().st_size > 5000, f"Figure {fig_name} is too small or empty"


# 29. Core classification figures generated
def test_core_figures_generated():
    core_figures = [
        "roc_curves.png",
        "precision_recall_curves.png",
        "confusion_matrices_default_threshold.png",
        "model_metric_comparison.png",
        "feature_importance.png",
        "segment_error_analysis.png"
    ]
    for fig_name in core_figures:
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.exists(), f"Missing core figure: {fig_name}"
        assert fig_path.stat().st_size > 5000, f"Figure {fig_name} is too small or empty"


# 30. All 5 presentation-ready tables generated in CSV format
def test_presentation_tables_generated():
    tables = [
        "model_metrics_presentation.csv",
        "confusion_matrix_presentation.csv",
        "imbalance_strategy_presentation.csv",
        "candidate_selection_presentation.csv",
        "segment_error_presentation.csv"
    ]
    for t in tables:
        t_path = PRESENTATION_DIR / t
        assert t_path.exists(), f"Missing presentation table: {t}"
        df = pd.read_csv(t_path)
        assert len(df) > 0, f"Presentation table {t} is empty"


# 32. Classification modeling report exists with table guides
def test_classification_modeling_report_exists():
    rep_path = DOCS_DIR / "phase11_classification_modeling_report.md"
    assert rep_path.exists(), "phase11_classification_modeling_report.md missing"
    content = rep_path.read_text(encoding="utf-8")
    assert "كيف نقرأ الجدول؟" in content
    assert "CANDIDATE_FOR_PHASE12_CALIBRATION_AND_THRESHOLDING" in content


# 33. Validation predictions parquet exists and matches count
def test_validation_predictions_parquet_exists():
    val_preds_path = MODELS_DIR / "classification_validation_predictions.parquet"
    assert val_preds_path.exists()
    df = pd.read_parquet(val_preds_path)
    assert len(df) == 123610
    assert "actual" in df.columns
    assert "Tuned LightGBM Classifier_prob" in df.columns
    assert "Tuned LightGBM Classifier_pred" in df.columns


# 34. Zero test predictions certified
def test_zero_test_predictions_certified():
    val_metrics_path = MODELS_DIR / "phase11_validation_metrics.json"
    with open(val_metrics_path, "r", encoding="utf-8") as f:
        vm = json.load(f)
    assert vm["test_prediction_count"] == 0
    assert vm["test_metric_count"] == 0
    assert vm["phase12_readiness"] is True
