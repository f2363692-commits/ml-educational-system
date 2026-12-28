"""Phase 13: Leave-One-School-Out (LOSO) Robustness Evaluation for Regression.

Evaluates the locked LightGBM Regressor architecture and hyperparameters
across all 20 independent schools using Leave-One-School-Out cross-validation.
For each school s:
  Train: all eligible development rows from the approved training period excluding school s
  Eval: rows belonging to school s
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.build_preprocessors import build_tree_preprocessor

DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "processed" / "splits" / "regression"
AUDIT_DIR = DATA_DIR / "processed" / "leakage_audit"
ROBUSTNESS_DIR = DATA_DIR / "processed" / "robustness"
ROBUSTNESS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_final_gpa_score"


def load_school_metadata() -> pd.DataFrame:
    """Load school dimension and map governorates."""
    dim_schools = pd.read_parquet(DATA_DIR / "raw" / "dimensions" / "dim_schools.parquet")
    dim_gov = pd.read_parquet(DATA_DIR / "raw" / "dimensions" / "dim_governorates.parquet")
    m = dim_schools.merge(
        dim_gov[["governorate_id", "governorate_name_en"]],
        on="governorate_id",
        how="left"
    )
    return m[["school_id", "school_code", "school_name_en", "governorate_name_en", "school_type"]]


def run_loso_regression() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute Leave-One-School-Out regression evaluation for all 20 schools."""
    print("=" * 70)
    print("PHASE 13: LEAVE-ONE-SCHOOL-OUT (LOSO) REGRESSION ROBUSTNESS AUDIT")
    print("=" * 70)

    # 1. Load Training data
    t0 = time.time()
    print(f"Loading regression train split from: {SPLITS_DIR / 'train.parquet'}")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    print(f"Train rows: {len(train_df):,} | Columns: {len(train_df.columns)}")

    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved_features = [line.strip() for line in f if line.strip()]

    school_meta = load_school_metadata()
    school_ids = sorted(train_df["school_id"].unique())
    assert len(school_ids) == 20, f"Expected exactly 20 schools, got {len(school_ids)}"

    # 2. Fit tree preprocessor on full train (stateless ordinal + lag indicators + global medians)
    print("Precomputing transformed features on training period...")
    tree_prep = build_tree_preprocessor(approved_features, task="regression")
    X_all = tree_prep.fit_transform(train_df)
    X_all = np.ascontiguousarray(X_all, dtype=np.float32)
    y_all = train_df[TARGET_COL].values.astype(np.float32)
    schools = train_df["school_id"].values
    print(f"Transformed matrix shape: {X_all.shape} in {time.time() - t0:.2f}s")

    # Hyperparameters strictly frozen from Phase 10 tuned LightGBM regressor
    lgbm_params = {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": -1,
        "force_col_wise": True,
        "verbose": -1,
    }

    records = []
    print(f"\nStarting LOSO iterations for {len(school_ids)} schools...")

    for i, s_id in enumerate(school_ids, start=1):
        fold_t0 = time.time()
        train_mask = (schools != s_id)
        eval_mask = (schools == s_id)

        # Strict isolation check
        assert s_id not in schools[train_mask], f"School {s_id} leaked into training fold!"
        assert (schools[eval_mask] == s_id).all(), f"Evaluation fold contains non-school-{s_id} data!"

        X_tr, y_tr = X_all[train_mask], y_all[train_mask]
        X_ev, y_ev = X_all[eval_mask], y_all[eval_mask]

        # Fit locked LightGBM model on training fold
        model = lgb.LGBMRegressor(**lgbm_params)
        model.fit(X_tr, y_tr)

        # Predict on held-out school
        preds = model.predict(X_ev)

        mae = float(mean_absolute_error(y_ev, preds))
        mse = float(mean_squared_error(y_ev, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_ev, preds))
        row_count = int(eval_mask.sum())

        s_info = school_meta[school_meta["school_id"] == s_id].iloc[0]
        s_name = s_info["school_name_en"]
        gov_name = s_info["governorate_name_en"]
        s_type = s_info["school_type"]

        fold_time = time.time() - fold_t0
        print(f"  [Fold {i:02d}/20] School {s_id:02d} ({s_name[:25]}...): "
              f"N={row_count:,} | RMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f} ({fold_time:.1f}s)")

        records.append({
            "school_id": int(s_id),
            "school_name": str(s_name),
            "governorate": str(gov_name),
            "school_type": str(s_type),
            "rows": row_count,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "fit_time_seconds": round(fold_time, 2)
        })

    results_df = pd.DataFrame(records)

    # Save by-school results
    out_csv = ROBUSTNESS_DIR / "regression_loso_by_school.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved LOSO regression results to: {out_csv}")

    # Summary statistics
    summary = {
        "school_count": len(results_df),
        "total_evaluated_rows": int(results_df["rows"].sum()),
        "mean_rmse": float(results_df["rmse"].mean()),
        "std_rmse": float(results_df["rmse"].std()),
        "median_rmse": float(results_df["rmse"].median()),
        "min_rmse": float(results_df["rmse"].min()),
        "max_rmse": float(results_df["rmse"].max()),
        "mean_mae": float(results_df["mae"].mean()),
        "std_mae": float(results_df["mae"].std()),
        "mean_r2": float(results_df["r2"].mean()),
        "std_r2": float(results_df["r2"].std()),
        "best_school": {
            "school_id": int(results_df.loc[results_df["rmse"].idxmin(), "school_id"]),
            "school_name": str(results_df.loc[results_df["rmse"].idxmin(), "school_name"]),
            "rmse": float(results_df["rmse"].min()),
            "r2": float(results_df.loc[results_df["rmse"].idxmin(), "r2"])
        },
        "weakest_school": {
            "school_id": int(results_df.loc[results_df["rmse"].idxmax(), "school_id"]),
            "school_name": str(results_df.loc[results_df["rmse"].idxmax(), "school_name"]),
            "rmse": float(results_df["rmse"].max()),
            "r2": float(results_df.loc[results_df["rmse"].idxmax(), "r2"])
        }
    }

    print("\n" + "=" * 50)
    print("LOSO REGRESSION SUMMARY STATISTICS")
    print("=" * 50)
    print(f"Schools evaluated: {summary['school_count']}")
    print(f"Mean RMSE: {summary['mean_rmse']:.4f} ± {summary['std_rmse']:.4f}")
    print(f"Median RMSE: {summary['median_rmse']:.4f} (Min: {summary['min_rmse']:.4f}, Max: {summary['max_rmse']:.4f})")
    print(f"Mean R²: {summary['mean_r2']:.4f} ± {summary['std_r2']:.4f}")
    print(f"Best School Fold: School {summary['best_school']['school_id']} ({summary['best_school']['school_name']}) - RMSE: {summary['best_school']['rmse']:.4f}")
    print(f"Weakest School Fold: School {summary['weakest_school']['school_id']} ({summary['weakest_school']['school_name']}) - RMSE: {summary['weakest_school']['rmse']:.4f}")

    return results_df, summary


if __name__ == "__main__":
    run_loso_regression()
