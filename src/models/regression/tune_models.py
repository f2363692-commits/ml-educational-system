"""Stage B: Controlled Hyperparameter Tuning with Temporal Expanding-Window CV.

Strict Rules:
- Primary evaluation remains temporal Validation.
- Tuning is conducted SOLELY inside Train using chronological expanding-window folds:
    * Fold 1: Train years 1–13 -> Validate year 14
    * Fold 2: Train years 1–14 -> Validate year 15
    * Fold 3: Train years 1–15 -> Validate year 16
- NO random shuffling; NO future-to-past leakage.
- Validation holdout (years 17-18) and Test holdout (years 19-20) are NOT used during tuning.
- Tunes top candidates: LightGBM Regressor and Ridge Regression.
- Appends tuned results to `data/processed/models/regression/regression_model_comparison.csv`.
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
    ZERO_VARIANCE_FEATURES,
    METADATA_KEYS,
)

SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "regression"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "regression"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_final_gpa_score"


def get_temporal_folds(train_df: pd.DataFrame):
    """Generate 3 chronological expanding-window folds inside Train."""
    years = train_df["academic_year_id"].values
    
    # Fold 1: Train <= 13, Val == 14
    idx_tr_1 = np.where(years <= 13)[0]
    idx_val_1 = np.where(years == 14)[0]
    
    # Fold 2: Train <= 14, Val == 15
    idx_tr_2 = np.where(years <= 14)[0]
    idx_val_2 = np.where(years == 15)[0]
    
    # Fold 3: Train <= 15, Val == 16
    idx_tr_3 = np.where(years <= 15)[0]
    idx_val_3 = np.where(years == 16)[0]
    
    folds = [
        {"name": "Fold 1 (Train <=13 -> Val 14)", "train_idx": idx_tr_1, "val_idx": idx_val_1},
        {"name": "Fold 2 (Train <=14 -> Val 15)", "train_idx": idx_tr_2, "val_idx": idx_val_2},
        {"name": "Fold 3 (Train <=15 -> Val 16)", "train_idx": idx_tr_3, "val_idx": idx_val_3},
    ]
    return folds


def run_temporal_cv(model_cls, param_grid, X_train_preprocessed, y_train, folds, is_lgb=False):
    """Run temporal expanding CV and return the best parameter set."""
    best_score = float("inf")
    best_params = None
    results = []

    for params in param_grid:
        fold_rmses = []
        for fold in folds:
            tr_idx = fold["train_idx"]
            v_idx = fold["val_idx"]

            X_tr_f = X_train_preprocessed[tr_idx]
            y_tr_f = y_train[tr_idx]
            X_val_f = X_train_preprocessed[v_idx]
            y_val_f = y_train[v_idx]

            if is_lgb:
                model = model_cls(**params, n_jobs=-1, random_state=42, verbose=-1)
            else:
                model = model_cls(**params, random_state=42)

            model.fit(X_tr_f, y_tr_f)
            preds = model.predict(X_val_f)
            rmse = np.sqrt(mean_squared_error(y_val_f, preds))
            fold_rmses.append(rmse)

        mean_rmse = float(np.mean(fold_rmses))
        results.append({"params": params, "mean_cv_rmse": mean_rmse, "fold_rmses": fold_rmses})
        print(f"  Params: {params} -> Mean CV RMSE: {mean_rmse:.5f} (Folds: {[round(x, 4) for x in fold_rmses]})")

        if mean_rmse < best_score:
            best_score = mean_rmse
            best_params = params

    return best_params, best_score, results


def tune_regression_models():
    """Execute Stage B tuning."""
    print("=== [PHASE 10] Stage B: Controlled Temporal Tuning ===")
    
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

    # Preprocess
    print("\nPre-transforming with Train-fitted preprocessors...")
    linear_preprocessor = build_linear_distance_preprocessor(approved, task="regression")
    X_tr_lin = linear_preprocessor.fit_transform(X_train)
    X_val_lin = linear_preprocessor.transform(X_val)

    tree_preprocessor = build_tree_preprocessor(approved, task="regression")
    X_tr_tree = tree_preprocessor.fit_transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)

    # Get expanding folds
    folds = get_temporal_folds(train_df)
    for f in folds:
        print(f"  {f['name']}: Train size={len(f['train_idx']):,}, Val size={len(f['val_idx']):,}")

    # 1. Tune Ridge Regression (alpha)
    print("\n--- Tuning Ridge Regression (Alpha exploration) ---")
    ridge_grid = [
        {"alpha": 0.1},
        {"alpha": 1.0},
        {"alpha": 10.0},
        {"alpha": 50.0},
        {"alpha": 100.0},
    ]
    best_ridge_params, best_ridge_cv, _ = run_temporal_cv(
        Ridge, ridge_grid, X_tr_lin, y_train, folds, is_lgb=False
    )
    print(f"  Best Ridge Params: {best_ridge_params} with CV RMSE: {best_ridge_cv:.5f}")

    # 2. Tune LightGBM Regressor
    print("\n--- Tuning LightGBM Regressor (Controlled Grid) ---")
    lgb_grid = [
        {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "colsample_bytree": 0.8},
        {"n_estimators": 400, "learning_rate": 0.04, "num_leaves": 45, "colsample_bytree": 0.8, "reg_lambda": 1.0},
        {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 63, "colsample_bytree": 0.85, "reg_lambda": 2.0},
        {"n_estimators": 350, "learning_rate": 0.05, "num_leaves": 31, "colsample_bytree": 0.9, "reg_alpha": 0.1, "reg_lambda": 1.0},
    ]
    best_lgb_params, best_lgb_cv, _ = run_temporal_cv(
        lgb.LGBMRegressor, lgb_grid, X_tr_tree, y_train, folds, is_lgb=True
    )
    print(f"  Best LightGBM Params: {best_lgb_params} with CV RMSE: {best_lgb_cv:.5f}")

    # Retrain tuned models on full Train, evaluate on Validation
    print("\n--- Evaluating Retrained Tuned Models on Validation ---")
    comparison_csv = OUTPUT_DIR / "regression_model_comparison.csv"
    if comparison_csv.exists():
        df_comp = pd.read_csv(comparison_csv)
    else:
        df_comp = pd.DataFrame()

    new_rows = []

    # Tuned Ridge
    print("Retraining Tuned Ridge on full Train...")
    t0 = time.time()
    tuned_ridge = Ridge(**best_ridge_params, random_state=42)
    tuned_ridge.fit(X_tr_lin, y_train)
    fit_time_ridge = time.time() - t0
    t0 = time.time()
    val_preds_ridge = tuned_ridge.predict(X_val_lin)
    inf_time_ridge = time.time() - t0
    train_preds_ridge = tuned_ridge.predict(X_tr_lin)

    v_mse_r = mean_squared_error(y_val, val_preds_ridge)
    v_rmse_r = np.sqrt(v_mse_r)
    v_mae_r = mean_absolute_error(y_val, val_preds_ridge)
    v_r2_r = r2_score(y_val, val_preds_ridge)
    tr_rmse_r = np.sqrt(mean_squared_error(y_train, train_preds_ridge))
    tr_r2_r = r2_score(y_train, train_preds_ridge)

    new_rows.append({
        "model_name": "Tuned Ridge Regression",
        "preprocessor": "LINEAR_DISTANCE_PREPROCESSOR",
        "train_rows": len(y_train),
        "validation_rows": len(y_val),
        "train_rmse": round(tr_rmse_r, 5),
        "train_r2": round(tr_r2_r, 5),
        "validation_mse": round(v_mse_r, 5),
        "validation_rmse": round(v_rmse_r, 5),
        "validation_mae": round(v_mae_r, 5),
        "validation_r2": round(v_r2_r, 5),
        "fit_time_seconds": round(fit_time_ridge, 2),
        "inference_time_seconds": round(inf_time_ridge, 3),
        "hyperparameters": json.dumps(best_ridge_params),
        "notes": f"Stage B: Tuned via 3-fold expanding CV (CV RMSE={best_ridge_cv:.4f})",
    })

    # Tuned LightGBM
    print("Retraining Tuned LightGBM on full Train...")
    t0 = time.time()
    tuned_lgb = lgb.LGBMRegressor(**best_lgb_params, n_jobs=-1, random_state=42, verbose=-1)
    tuned_lgb.fit(X_tr_tree, y_train)
    fit_time_lgb = time.time() - t0
    t0 = time.time()
    val_preds_lgb = tuned_lgb.predict(X_val_tree)
    inf_time_lgb = time.time() - t0
    train_preds_lgb = tuned_lgb.predict(X_tr_tree)

    v_mse_l = mean_squared_error(y_val, val_preds_lgb)
    v_rmse_l = np.sqrt(v_mse_l)
    v_mae_l = mean_absolute_error(y_val, val_preds_lgb)
    v_r2_l = r2_score(y_val, val_preds_lgb)
    tr_rmse_l = np.sqrt(mean_squared_error(y_train, train_preds_lgb))
    tr_r2_l = r2_score(y_train, train_preds_lgb)

    new_rows.append({
        "model_name": "Tuned LightGBM Regressor",
        "preprocessor": "TREE_PREPROCESSOR",
        "train_rows": len(y_train),
        "validation_rows": len(y_val),
        "train_rmse": round(tr_rmse_l, 5),
        "train_r2": round(tr_r2_l, 5),
        "validation_mse": round(v_mse_l, 5),
        "validation_rmse": round(v_rmse_l, 5),
        "validation_mae": round(v_mae_l, 5),
        "validation_r2": round(v_r2_l, 5),
        "fit_time_seconds": round(fit_time_lgb, 2),
        "inference_time_seconds": round(inf_time_lgb, 3),
        "hyperparameters": json.dumps(best_lgb_params),
        "notes": f"Stage B: Tuned via 3-fold expanding CV (CV RMSE={best_lgb_cv:.4f})",
    })

    # Update comparison table
    df_new = pd.DataFrame(new_rows)
    df_comp = pd.concat([df_comp, df_new], ignore_index=True)
    df_comp.to_csv(comparison_csv, index=False)
    print(f"\nUpdated comparison table at: {comparison_csv}")

    # Update validation predictions parquet
    parquet_path = OUTPUT_DIR / "regression_validation_predictions.parquet"
    if parquet_path.exists():
        df_val_preds = pd.read_parquet(parquet_path)
        df_val_preds["Tuned Ridge Regression"] = val_preds_ridge
        df_val_preds["Tuned LightGBM Regressor"] = val_preds_lgb
        df_val_preds.to_parquet(parquet_path, index=False)
        print(f"Updated validation predictions at: {parquet_path}")

    # Save tuning summary
    tuning_summary = {
        "strategy": "Chronological Expanding-Window Folds on Train",
        "fold_count": 3,
        "folds": [
            {"fold": 1, "train_years": "1-13", "val_year": "14"},
            {"fold": 2, "train_years": "1-14", "val_year": "15"},
            {"fold": 3, "train_years": "1-15", "val_year": "16"},
        ],
        "best_ridge": {"params": best_ridge_params, "cv_rmse": best_ridge_cv, "val_rmse": v_rmse_r},
        "best_lgbm": {"params": best_lgb_params, "cv_rmse": best_lgb_cv, "val_rmse": v_rmse_l},
    }
    with open(OUTPUT_DIR / "regression_tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(tuning_summary, f, indent=2)

    print("\nTuned LightGBM Validation RMSE:", v_rmse_l)
    print("Tuned LightGBM Validation MAE:", v_mae_l)
    print("Tuned LightGBM Validation R²:", v_r2_l)
    return tuning_summary


if __name__ == "__main__":
    tune_regression_models()
