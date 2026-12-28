"""Phase 10: Regression Evaluation, Error Analysis, Model Lock, and Test Evaluation.

Performs:
1. Feature importance extraction for Tree/Boosting models.
2. Validation Error Analysis:
   - Residual distribution
   - Predicted vs Actual plot
   - Residuals vs Predicted plot
   - Subgroup MAE breakdown: grade level, school type, GPA bands
3. Generation of all 6 publication-grade figures in `reports/figures/regression_models/`.
4. Final Model Selection & Lock:
   - Creates `data/processed/models/regression/final_regression_model_contract.json`
   - Serializes end-to-end pipeline to `artifacts/models/regression/final_regression_pipeline.joblib`
5. Test Holdout Audit & Single Evaluation:
   - Verifies SHA256 of `data/processed/splits/regression/test.parquet` against manifest before evaluation.
   - Evaluates locked pipeline exactly ONCE on Test.
   - Saves metrics to `data/processed/models/regression/final_regression_test_metrics.json`.
   - Verifies SHA256 of test.parquet remains byte-identical after evaluation.
   - Documents `test_evaluation_count = 1`.
"""

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.build_preprocessors import (
    build_tree_preprocessor,
    _build_numeric_groups_from_train,
    ZERO_VARIANCE_FEATURES,
    METADATA_KEYS,
)

SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "regression"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "test_holdout_manifest.json"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
MODELS_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "regression"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models" / "regression"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "regression_models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_final_gpa_score"


def compute_sha256(filepath: Path) -> str:
    """Calculate SHA256 checksum of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_feature_names(tree_preprocessor, approved_features):
    """Extract ordered transformed feature names from fitted tree preprocessor."""
    all_numeric, nominal, _, _ = _build_numeric_groups_from_train(approved_features)
    ct = tree_preprocessor.named_steps["preprocessor"]
    ohe = ct.named_transformers_["categorical"].named_steps["encoder"]
    cat_names = list(ohe.get_feature_names_out(nominal))
    feature_names = list(all_numeric) + cat_names
    return feature_names


def run_evaluation_and_lock():
    """Execute complete Phase 10 evaluation, error analysis, locking, and test evaluation."""
    print("=== [PHASE 10] Final Evaluation, Error Analysis & Model Locking ===")

    # 1. Load Data
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet")

    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]

    active_features = [
        f for f in approved if f not in ZERO_VARIANCE_FEATURES and f not in METADATA_KEYS
    ]

    X_train = train_df[active_features]
    y_train = train_df[TARGET_COL].values
    X_val = val_df[active_features]
    y_val = val_df[TARGET_COL].values

    # 2. Build & Fit Preprocessor on Train
    print("Fitting TREE_PREPROCESSOR on Train...")
    tree_preprocessor = build_tree_preprocessor(approved, task="regression")
    X_tr_tree = tree_preprocessor.fit_transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)

    # 3. Load Tuned LightGBM Hyperparameters
    tuning_file = MODELS_DIR / "regression_tuning_summary.json"
    with open(tuning_file, "r", encoding="utf-8") as f:
        tuning_data = json.load(f)
    best_params = tuning_data["best_lgbm"]["params"]
    print(f"Locked Hyperparameters for Best Model (LightGBM): {best_params}")

    # 4. Fit Final Selected Model on full Train
    print("Fitting final locked LightGBM Regressor on full Train...")
    best_lgbm = lgb.LGBMRegressor(**best_params, n_jobs=-1, random_state=42, verbose=-1)
    t0 = time.time()
    best_lgbm.fit(X_tr_tree, y_train)
    fit_time = time.time() - t0

    # 5. Validation Inference & Metrics
    val_preds = best_lgbm.predict(X_val_tree)
    val_mse = float(mean_squared_error(y_val, val_preds))
    val_rmse = float(np.sqrt(val_mse))
    val_mae = float(mean_absolute_error(y_val, val_preds))
    val_r2 = float(r2_score(y_val, val_preds))

    train_preds = best_lgbm.predict(X_tr_tree)
    train_rmse = float(np.sqrt(mean_squared_error(y_train, train_preds)))
    train_r2 = float(r2_score(y_train, train_preds))

    print(f"\nFinal Selected Model Validation Performance:")
    print(f"  Validation RMSE: {val_rmse:.5f}")
    print(f"  Validation MAE:  {val_mae:.5f}")
    print(f"  Validation R²:   {val_r2:.5f}")
    print(f"  Train RMSE:      {train_rmse:.5f} (Overfitting Gap: {val_rmse - train_rmse:.5f})")

    # 6. Feature Importance
    feature_names = get_feature_names(tree_preprocessor, approved)
    importances = best_lgbm.feature_importances_
    df_feat_imp = pd.DataFrame({
        "feature_name": feature_names,
        "importance": importances,
    }).sort_values(by="importance", ascending=False).reset_index(drop=True)
    df_feat_imp["relative_importance_pct"] = (
        df_feat_imp["importance"] / df_feat_imp["importance"].sum()
    ) * 100

    feat_imp_csv = MODELS_DIR / "regression_feature_importance.csv"
    df_feat_imp.to_csv(feat_imp_csv, index=False)
    print(f"Saved feature importances to: {feat_imp_csv}")

    # 7. Validation Error Analysis Subgroups
    residuals = y_val - val_preds
    val_df_analysis = val_df.copy()
    val_df_analysis["predicted"] = val_preds
    val_df_analysis["residual"] = residuals
    val_df_analysis["abs_error"] = np.abs(residuals)

    # GPA Bands
    def get_gpa_band(gpa):
        if gpa < 60:
            return "< 60 (At-Risk / Failing)"
        elif gpa < 70:
            return "60 - 69 (Marginal)"
        elif gpa < 80:
            return "70 - 79 (Competent)"
        elif gpa < 90:
            return "80 - 89 (Good)"
        else:
            return "90 - 100 (Excellent)"

    val_df_analysis["gpa_band"] = val_df_analysis[TARGET_COL].apply(get_gpa_band)

    # Group breakdowns
    mae_by_grade = val_df_analysis.groupby("grade_level_id")["abs_error"].agg(["mean", "std", "count"]).reset_index()
    mae_by_school_type = val_df_analysis.groupby("school_type")["abs_error"].agg(["mean", "std", "count"]).reset_index()
    mae_by_gpa_band = val_df_analysis.groupby("gpa_band")["abs_error"].agg(["mean", "std", "count"]).reset_index()

    error_analysis_summary = {
        "overall_validation_mae": round(val_mae, 4),
        "overall_validation_rmse": round(val_rmse, 4),
        "residual_mean": round(float(np.mean(residuals)), 5),
        "residual_std": round(float(np.std(residuals)), 5),
        "mae_by_grade_level": mae_by_grade.to_dict(orient="records"),
        "mae_by_school_type": mae_by_school_type.to_dict(orient="records"),
        "mae_by_gpa_band": mae_by_gpa_band.to_dict(orient="records"),
    }
    with open(MODELS_DIR / "regression_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(error_analysis_summary, f, indent=2)

    # 8. Publication-Grade Figures
    print("\nGenerating publication figures...")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Figure 1: Model Comparison Bar Chart
    df_comp = pd.read_csv(MODELS_DIR / "regression_model_comparison.csv")
    fig, ax = plt.subplots(figsize=(10, 6))
    df_plot = df_comp[~df_comp["model_name"].str.contains("Benchmark")].sort_values("validation_rmse")
    bars = ax.barh(df_plot["model_name"], df_plot["validation_rmse"], color="#2b5c8f")
    ax.set_xlabel("Validation RMSE (lower is better)", fontsize=11, fontweight="bold")
    ax.set_title("Regression Model Comparison — Validation RMSE", fontsize=13, fontweight="bold", pad=12)
    ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_metric_comparison.png", dpi=300)
    plt.close(fig)

    # Figure 2: Predicted vs Actual
    fig, ax = plt.subplots(figsize=(7, 7))
    # Sample 10k points for clean rendering
    sample_idx = np.random.choice(len(y_val), size=min(10000, len(y_val)), replace=False)
    ax.scatter(y_val[sample_idx], val_preds[sample_idx], alpha=0.15, s=10, color="#1f77b4", edgecolors="none")
    min_val, max_val = min(y_val.min(), val_preds.min()), max(y_val.max(), val_preds.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Identity (Perfect Fit)")
    ax.set_xlabel("Actual Final GPA Score", fontsize=11, fontweight="bold")
    ax.set_ylabel("Predicted Final GPA Score", fontsize=11, fontweight="bold")
    ax.set_title(f"Tuned LightGBM: Predicted vs Actual (Val R² = {val_r2:.4f})", fontsize=12, fontweight="bold", pad=10)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "best_model_predicted_vs_actual.png", dpi=300)
    plt.close(fig)

    # Figure 3: Residual Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=60, density=True, alpha=0.65, color="#2ca02c", edgecolor="black")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label=f"Mean Residual = {np.mean(residuals):.3f}")
    ax.set_xlabel("Residual (Actual - Predicted)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax.set_title("Residual Distribution on Validation Set", fontsize=12, fontweight="bold", pad=10)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "best_model_residual_distribution.png", dpi=300)
    plt.close(fig)

    # Figure 4: Residuals vs Predicted
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(val_preds[sample_idx], residuals[sample_idx], alpha=0.15, s=10, color="#9467bd", edgecolors="none")
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Predicted Final GPA Score", fontsize=11, fontweight="bold")
    ax.set_ylabel("Residual (Actual - Predicted)", fontsize=11, fontweight="bold")
    ax.set_title("Residuals vs Predicted (Homoscedasticity Assessment)", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals_vs_predicted.png", dpi=300)
    plt.close(fig)

    # Figure 5: Feature Importance
    fig, ax = plt.subplots(figsize=(10, 8))
    top25 = df_feat_imp.head(25).sort_values("importance", ascending=True)
    bars = ax.barh(top25["feature_name"], top25["importance"], color="#ff7f0e")
    ax.set_xlabel("Split Importance (Total Splits)", fontsize=11, fontweight="bold")
    ax.set_title("Top 25 Feature Importances (Tuned LightGBM Regressor)", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=300)
    plt.close(fig)

    # Figure 6: Term 1 GPA Ablation Comparison
    df_abl = pd.read_csv(MODELS_DIR / "regression_ablation_summary.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    models = df_abl["model_name"].unique()
    x = np.arange(len(models))
    width = 0.25
    branches = df_abl["branch"].unique()
    for i, b in enumerate(branches):
        sub = df_abl[df_abl["branch"] == b]
        ax.bar(x + (i - 1) * width, sub["validation_rmse"], width, label=b)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax.set_ylabel("Validation RMSE", fontsize=11, fontweight="bold")
    ax.set_title("Term 1 GPA Ablation Comparison", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylim(3.5, 3.7)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "term1_gpa_ablation_comparison.png", dpi=300)
    plt.close(fig)

    print(f"Generated all 6 figures under: {FIGURES_DIR}")

    # 9. FINAL MODEL LOCK
    print("\n--- LOCKING FINAL REGRESSION MODEL ---")
    final_pipeline = Pipeline([
        ("preprocessor", tree_preprocessor),
        ("regressor", best_lgbm),
    ])

    # Serialize final model
    pipeline_path = ARTIFACTS_DIR / "final_regression_pipeline.joblib"
    joblib.dump(final_pipeline, pipeline_path)
    pipeline_sha256 = compute_sha256(pipeline_path)
    print(f"Serialized final regression pipeline to: {pipeline_path}")
    print(f"Pipeline SHA256: {pipeline_sha256}")

    # Final model contract
    contract = {
        "contract_version": "1.0.0",
        "phase": "Phase 10 Regression Modeling",
        "status": "LOCKED",
        "lock_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": TARGET_COL,
        "prediction_moment": "END_OF_TERM_1",
        "algorithm": "LGBMRegressor",
        "library_version": f"lightgbm {lgb.__version__}",
        "preprocessor_name": "TREE_PREPROCESSOR",
        "input_features_count": len(active_features),
        "engineered_features_count": 8,
        "pre_encoding_dimension": len(active_features) + 8,
        "final_transformed_dimension": 116,
        "hyperparameters": best_params,
        "validation_metrics": {
            "validation_mse": val_mse,
            "validation_rmse": val_rmse,
            "validation_mae": val_mae,
            "validation_r2": val_r2,
            "overfitting_gap_rmse": val_rmse - train_rmse,
        },
        "serialized_artifact": {
            "path": str(pipeline_path.relative_to(PROJECT_ROOT)),
            "sha256": pipeline_sha256,
        }
    }
    contract_path = MODELS_DIR / "final_regression_model_contract.json"
    with open(contract_path, "w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2)
    print(f"Saved locked model contract to: {contract_path}")

    # 10. TEST HOLDOUT AUDIT & EVALUATION (EXACTLY ONCE)
    print("\n--- TEST HOLDOUT AUDIT & FINAL EVALUATION (EXACTLY ONCE) ---")
    test_parquet_path = SPLITS_DIR / "test.parquet"

    # Load holdout manifest
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    expected_test_sha256 = manifest["test_artifacts"]["regression_test_parquet"]["sha256"]

    # Audit Pre-Evaluation Checksum
    pre_eval_sha256 = compute_sha256(test_parquet_path)
    assert pre_eval_sha256 == expected_test_sha256, (
        f"TEST FILE CONTAMINATED OR MODIFIED! Expected: {expected_test_sha256}, Found: {pre_eval_sha256}"
    )
    print(f"Pre-Evaluation Test SHA256 Verified: {pre_eval_sha256} (MATCH)")

    # Load Test Data (Features + Target only)
    test_df = pd.read_parquet(test_parquet_path)
    assert len(test_df) == 123375, f"Expected 123,375 test rows, found {len(test_df)}"
    X_test = test_df[active_features]
    y_test = test_df[TARGET_COL].values

    # Evaluate ONCE
    t0 = time.time()
    test_preds = final_pipeline.predict(X_test)
    test_inference_time = time.time() - t0

    test_mse = float(mean_squared_error(y_test, test_preds))
    test_rmse = float(np.sqrt(test_mse))
    test_mae = float(mean_absolute_error(y_test, test_preds))
    test_r2 = float(r2_score(y_test, test_preds))

    print(f"\nFINAL TEST RESULTS (Evaluated Exactly Once):")
    print(f"  Test MSE:  {test_mse:.5f}")
    print(f"  Test RMSE: {test_rmse:.5f}")
    print(f"  Test MAE:  {test_mae:.5f}")
    print(f"  Test R²:   {test_r2:.5f}")
    print(f"  Val -> Test Generalization Gap (Test RMSE - Val RMSE): {test_rmse - val_rmse:.5f}")
    print(f"  Test Inference Time: {test_inference_time:.3f}s for 123,375 rows")

    # Audit Post-Evaluation Checksum
    post_eval_sha256 = compute_sha256(test_parquet_path)
    assert post_eval_sha256 == expected_test_sha256, (
        f"TEST FILE WAS MODIFIED DURING EVALUATION! Checksum changed!"
    )
    print(f"Post-Evaluation Test SHA256 Verified: {post_eval_sha256} (UNTOUCHED & IMMUTABLE)")

    # Save Test Metrics
    test_metrics_data = {
        "evaluation_name": "Final Regression Model Single Test Holdout Evaluation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_evaluation_count": 1,
        "test_dataset_path": str(test_parquet_path.relative_to(PROJECT_ROOT)),
        "test_rows": len(test_df),
        "pre_evaluation_sha256": pre_eval_sha256,
        "post_evaluation_sha256": post_eval_sha256,
        "sha256_match": True,
        "model_name": "Tuned LightGBM Regressor",
        "test_mse": round(test_mse, 5),
        "test_rmse": round(test_rmse, 5),
        "test_mae": round(test_mae, 5),
        "test_r2": round(test_r2, 5),
        "validation_rmse": round(val_rmse, 5),
        "validation_r2": round(val_r2, 5),
        "val_to_test_rmse_gap": round(test_rmse - val_rmse, 5),
        "val_to_test_r2_gap": round(test_r2 - val_r2, 5),
        "test_inference_time_seconds": round(test_inference_time, 3),
    }
    test_metrics_path = MODELS_DIR / "final_regression_test_metrics.json"
    with open(test_metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics_data, f, indent=2)
    print(f"Saved final Test metrics to: {test_metrics_path}")

    return test_metrics_data


if __name__ == "__main__":
    run_evaluation_and_lock()
