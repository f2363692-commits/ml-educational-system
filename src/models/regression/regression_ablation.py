"""Controlled Term 1 GPA Ablation Experiment.

Scientific Rationale:
Final GPA = 0.5 * Term1 GPA + 0.5 * Term2 GPA.
`term1_gpa` is legitimately known at the End of Term 1 prediction moment, but
carries high direct correlation to the target.

This ablation isolates:
1. Branch A: FULL Feature Set (116 transformed dimensions)
2. Branch B: Without `term1_gpa` (115 transformed dimensions)
3. Branch C (Sensitivity): Without `term1_gpa` and its 2 derived features
   (`gpa_attendance_interaction` and `term1_vs_prior_gpa_delta` -> 113 dimensions)

Evaluates the top 2 models:
- Tuned LightGBM Regressor
- Tuned Ridge Regression

Outputs:
- `data/processed/models/regression/regression_ablation_results.json`
- `data/processed/models/regression/regression_ablation_summary.csv`
"""

import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.build_preprocessors import (
    build_linear_distance_preprocessor,
    build_tree_preprocessor,
    _build_numeric_groups_from_train,
    ZERO_VARIANCE_FEATURES,
    METADATA_KEYS,
)

SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "regression"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "regression"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_final_gpa_score"


def run_ablation():
    """Run controlled ablation experiment."""
    print("=== [PHASE 10] Term 1 GPA Controlled Ablation Experiment ===")
    
    # Load splits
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

    # Preprocessors
    print("Fitting preprocessors on Train...")
    linear_preprocessor = build_linear_distance_preprocessor(approved, task="regression")
    X_tr_lin = linear_preprocessor.fit_transform(X_train)
    X_val_lin = linear_preprocessor.transform(X_val)

    tree_preprocessor = build_tree_preprocessor(approved, task="regression")
    X_tr_tree = tree_preprocessor.fit_transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)

    # Identify column indices
    all_numeric, _, _, _ = _build_numeric_groups_from_train(approved)
    idx_term1_gpa = all_numeric.index("term1_gpa")
    idx_gpa_att = all_numeric.index("gpa_attendance_interaction")
    idx_delta_gpa = all_numeric.index("term1_vs_prior_gpa_delta")

    # Column index masks
    all_indices = np.arange(X_tr_tree.shape[1])
    
    # Branch B: Drop term1_gpa only
    mask_b = np.array([i for i in all_indices if i != idx_term1_gpa])
    
    # Branch C (Sensitivity): Drop term1_gpa + derived interactions
    mask_c = np.array([i for i in all_indices if i not in [idx_term1_gpa, idx_gpa_att, idx_delta_gpa]])

    print(f"Full feature dim: {len(all_indices)}")
    print(f"Branch B dim (without term1_gpa): {len(mask_b)}")
    print(f"Branch C dim (without term1_gpa + derived interactions): {len(mask_c)}")

    # Load tuned parameters
    tuning_file = OUTPUT_DIR / "regression_tuning_summary.json"
    if tuning_file.exists():
        with open(tuning_file, "r", encoding="utf-8") as f:
            tuning_data = json.load(f)
        lgb_params = tuning_data.get("best_lgbm", {}).get("params", {
            "n_estimators": 500, "learning_rate": 0.03, "num_leaves": 63, "colsample_bytree": 0.85, "reg_lambda": 2.0
        })
        ridge_params = tuning_data.get("best_ridge", {}).get("params", {"alpha": 50.0})
    else:
        lgb_params = {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 63, "colsample_bytree": 0.85, "reg_lambda": 2.0}
        ridge_params = {"alpha": 50.0}

    ablation_records = []

    def evaluate_ablation_branch(model_name, model_type, branch_label, X_tr, X_v):
        print(f"\nEvaluating {model_name} | {branch_label} (features: {X_tr.shape[1]})...")
        t0 = time.time()
        if model_type == "lgb":
            model = lgb.LGBMRegressor(**lgb_params, n_jobs=-1, random_state=42, verbose=-1)
        else:
            model = Ridge(**ridge_params, random_state=42)

        model.fit(X_tr, y_train)
        fit_time = time.time() - t0

        val_preds = model.predict(X_v)
        mse = float(mean_squared_error(y_val, val_preds))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_val, val_preds))
        r2 = float(r2_score(y_val, val_preds))

        print(f"  RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f} | Fit time: {fit_time:.2f}s")
        return {
            "model_name": model_name,
            "branch": branch_label,
            "feature_count": X_tr.shape[1],
            "validation_mse": round(mse, 5),
            "validation_rmse": round(rmse, 5),
            "validation_mae": round(mae, 5),
            "validation_r2": round(r2, 5),
            "fit_time_seconds": round(fit_time, 2),
        }

    # 1. LightGBM Ablations
    # Branch A: Full
    res_lgb_a = evaluate_ablation_branch(
        "Tuned LightGBM", "lgb", "Branch A: Full Feature Set", X_tr_tree, X_val_tree
    )
    # Branch B: Without term1_gpa
    res_lgb_b = evaluate_ablation_branch(
        "Tuned LightGBM", "lgb", "Branch B: Without term1_gpa", X_tr_tree[:, mask_b], X_val_tree[:, mask_b]
    )
    # Branch C: Sensitivity
    res_lgb_c = evaluate_ablation_branch(
        "Tuned LightGBM", "lgb", "Branch C: Without term1_gpa & derived", X_tr_tree[:, mask_c], X_val_tree[:, mask_c]
    )

    # 2. Ridge Ablations
    # Branch A: Full
    res_ridge_a = evaluate_ablation_branch(
        "Tuned Ridge", "ridge", "Branch A: Full Feature Set", X_tr_lin, X_val_lin
    )
    # Branch B: Without term1_gpa
    res_ridge_b = evaluate_ablation_branch(
        "Tuned Ridge", "ridge", "Branch B: Without term1_gpa", X_tr_lin[:, mask_b], X_val_lin[:, mask_b]
    )
    # Branch C: Sensitivity
    res_ridge_c = evaluate_ablation_branch(
        "Tuned Ridge", "ridge", "Branch C: Without term1_gpa & derived", X_tr_lin[:, mask_c], X_val_lin[:, mask_c]
    )

    all_res = [res_lgb_a, res_lgb_b, res_lgb_c, res_ridge_a, res_ridge_b, res_ridge_c]
    df_ablation = pd.DataFrame(all_res)

    # Compute deltas relative to Branch A
    base_lgb_rmse = res_lgb_a["validation_rmse"]
    base_lgb_mae = res_lgb_a["validation_mae"]
    base_lgb_r2 = res_lgb_a["validation_r2"]

    base_ridge_rmse = res_ridge_a["validation_rmse"]
    base_ridge_mae = res_ridge_a["validation_mae"]
    base_ridge_r2 = res_ridge_a["validation_r2"]

    deltas = []
    for r in all_res:
        if "LightGBM" in r["model_name"]:
            d_rmse = r["validation_rmse"] - base_lgb_rmse
            d_mae = r["validation_mae"] - base_lgb_mae
            d_r2 = r["validation_r2"] - base_lgb_r2
        else:
            d_rmse = r["validation_rmse"] - base_ridge_rmse
            d_mae = r["validation_mae"] - base_ridge_mae
            d_r2 = r["validation_r2"] - base_ridge_r2
        deltas.append({
            "rmse_diff": round(d_rmse, 5),
            "mae_diff": round(d_mae, 5),
            "r2_diff": round(d_r2, 5),
        })

    df_deltas = pd.DataFrame(deltas)
    df_final = pd.concat([df_ablation, df_deltas], axis=1)

    # Save summary CSV
    summary_csv = OUTPUT_DIR / "regression_ablation_summary.csv"
    df_final.to_csv(summary_csv, index=False)
    print(f"\nSaved ablation summary to: {summary_csv}")

    # Save detailed JSON
    ablation_json = {
        "experiment": "Term 1 GPA Controlled Ablation",
        "rationale": "Evaluate predictive contribution of Term 1 GPA vs contextual engagement/behavior/history features",
        "results": df_final.to_dict(orient="records"),
        "key_findings": {
            "lgbm_without_term1_gpa_rmse_increase": round(res_lgb_b["validation_rmse"] - base_lgb_rmse, 4),
            "lgbm_without_term1_gpa_r2_drop": round(base_lgb_r2 - res_lgb_b["validation_r2"], 4),
            "ridge_without_term1_gpa_rmse_increase": round(res_ridge_b["validation_rmse"] - base_ridge_rmse, 4),
            "ridge_without_term1_gpa_r2_drop": round(base_ridge_r2 - res_ridge_b["validation_r2"], 4),
        }
    }
    with open(OUTPUT_DIR / "regression_ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(ablation_json, f, indent=2)

    print("\n--- Ablation Results Summary ---")
    print(df_final[["model_name", "branch", "validation_rmse", "validation_mae", "validation_r2", "rmse_diff", "r2_diff"]].to_string())

    return df_final


if __name__ == "__main__":
    run_ablation()
