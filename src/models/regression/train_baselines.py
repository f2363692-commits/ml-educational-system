"""Stage A: Train Baseline and Default Regression Models.

Evaluates at least 6 core regression algorithms plus baseline and benchmark:
1. DummyRegressor (mean baseline)
2. LinearRegression
3. Ridge Regression
4. DecisionTreeRegressor
5. RandomForestRegressor
6. LightGBM Regressor
7. XGBoost Regressor
8. LinearSVR (Controlled 10k Benchmark Subset)

Strict Rules:
- All preprocessors and models fit ONLY on Train (914,534 rows).
- Validation (123,610 rows) is transform and inference only.
- Test holdout is completely untouched.
- Metrics recorded: MSE, RMSE, MAE, R², fit time, inference time.
"""

import gc
import json
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
import xgboost as xgb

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


def load_data():
    """Load Train and Validation sets and feature lists."""
    print("Loading regression data splits...")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet")

    with open(AUDIT_DIR / "regression_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]

    active_features = [
        f for f in approved if f not in ZERO_VARIANCE_FEATURES and f not in METADATA_KEYS
    ]

    print(f"  Train shape: {train_df.shape} (target: {TARGET_COL})")
    print(f"  Validation shape: {val_df.shape}")
    print(f"  Approved features: {len(approved)} | Active base: {len(active_features)}")

    # Strict assertion: target absent from feature lists
    assert TARGET_COL not in active_features, "Target cannot be in predictors"
    assert "target_at_risk" not in active_features, "Classification target cannot be in regression predictors"

    X_train = train_df[active_features]
    y_train = train_df[TARGET_COL].values
    X_val = val_df[active_features]
    y_val = val_df[TARGET_COL].values

    return train_df, val_df, approved, active_features, X_train, y_train, X_val, y_val


def compute_metrics(y_true, y_pred):
    """Compute standard regression metrics."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return mse, rmse, mae, r2


def train_and_evaluate_all():
    """Execute Stage A regression model development."""
    train_df, val_df, approved, active_features, X_train, y_train, X_val, y_val = load_data()

    # Step 1: Preprocessing factories
    print("\n--- Fitting Preprocessing Pipelines on Train ---")
    t0 = time.time()
    linear_preprocessor = build_linear_distance_preprocessor(approved, task="regression")
    X_train_linear = linear_preprocessor.fit_transform(X_train)
    X_val_linear = linear_preprocessor.transform(X_val)
    print(f"Linear Preprocessor fit & transform completed in {time.time() - t0:.2f}s")
    print(f"  X_train_linear shape: {X_train_linear.shape}, X_val_linear shape: {X_val_linear.shape}")

    t0 = time.time()
    tree_preprocessor = build_tree_preprocessor(approved, task="regression")
    X_train_tree = tree_preprocessor.fit_transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)
    print(f"Tree Preprocessor fit & transform completed in {time.time() - t0:.2f}s")
    print(f"  X_train_tree shape: {X_train_tree.shape}, X_val_tree shape: {X_val_tree.shape}")

    assert X_train_linear.shape[1] == 116, f"Expected 116 linear features, got {X_train_linear.shape[1]}"
    assert X_train_tree.shape[1] == 116, f"Expected 116 tree features, got {X_train_tree.shape[1]}"

    comparison_records = []
    val_predictions = {"actual": y_val}

    # Helper function to evaluate model
    def evaluate_model(name, model, preprocessor_name, X_tr, X_v, y_tr, y_v, params_dict, notes=""):
        print(f"\n[Training] {name} ({preprocessor_name})...")
        t_fit_start = time.time()
        model.fit(X_tr, y_tr)
        fit_time = time.time() - t_fit_start

        # Inference on Validation
        t_inf_start = time.time()
        val_pred = model.predict(X_v)
        val_inf_time = time.time() - t_inf_start

        # Metrics on Validation
        val_mse, val_rmse, val_mae, val_r2 = compute_metrics(y_v, val_pred)

        # Overfitting check: Train metrics
        train_pred = model.predict(X_tr)
        _, train_rmse, _, train_r2 = compute_metrics(y_tr, train_pred)

        print(f"  Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f} | Val R²: {val_r2:.4f}")
        print(f"  Train RMSE: {train_rmse:.4f} | Generalization gap (Val-Train RMSE): {val_rmse - train_rmse:.4f}")
        print(f"  Fit time: {fit_time:.2f}s | Val inference time: {val_inf_time:.2f}s")

        val_predictions[name] = val_pred

        record = {
            "model_name": name,
            "preprocessor": preprocessor_name,
            "train_rows": len(X_tr) if hasattr(X_tr, "__len__") else X_tr.shape[0],
            "validation_rows": len(X_v) if hasattr(X_v, "__len__") else X_v.shape[0],
            "train_rmse": round(train_rmse, 5),
            "train_r2": round(train_r2, 5),
            "validation_mse": round(val_mse, 5),
            "validation_rmse": round(val_rmse, 5),
            "validation_mae": round(val_mae, 5),
            "validation_r2": round(val_r2, 5),
            "fit_time_seconds": round(fit_time, 2),
            "inference_time_seconds": round(val_inf_time, 3),
            "hyperparameters": json.dumps(params_dict),
            "notes": notes,
        }
        comparison_records.append(record)
        gc.collect()
        return model

    # 1. Baseline: DummyRegressor
    dummy = DummyRegressor(strategy="mean")
    evaluate_model(
        name="DummyRegressor",
        model=dummy,
        preprocessor_name="None (Mean baseline)",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"strategy": "mean"},
        notes="Unconditional mean baseline; minimum benchmark",
    )

    # 2. Linear Regression
    lr = LinearRegression()
    evaluate_model(
        name="Linear Regression",
        model=lr,
        preprocessor_name="LINEAR_DISTANCE_PREPROCESSOR",
        X_tr=X_train_linear,
        X_v=X_val_linear,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"fit_intercept": True},
        notes="Standard OLS on scaled features",
    )

    # 3. Ridge Regression
    ridge = Ridge(alpha=1.0, random_state=42)
    evaluate_model(
        name="Ridge Regression",
        model=ridge,
        preprocessor_name="LINEAR_DISTANCE_PREPROCESSOR",
        X_tr=X_train_linear,
        X_v=X_val_linear,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"alpha": 1.0, "random_state": 42},
        notes="L2 regularized linear model",
    )

    # 4. Decision Tree Regressor
    dt = DecisionTreeRegressor(max_depth=12, min_samples_leaf=50, random_state=42)
    evaluate_model(
        name="Decision Tree",
        model=dt,
        preprocessor_name="TREE_PREPROCESSOR",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"max_depth": 12, "min_samples_leaf": 50, "random_state": 42},
        notes="Single tree with regularization on depth and leaf size",
    )

    # 5. Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=50,
        max_features=0.5,
        n_jobs=-1,
        random_state=42,
    )
    evaluate_model(
        name="Random Forest",
        model=rf,
        preprocessor_name="TREE_PREPROCESSOR",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={
            "n_estimators": 100,
            "max_depth": 12,
            "min_samples_leaf": 50,
            "max_features": 0.5,
            "n_jobs": -1,
            "random_state": 42,
        },
        notes="Ensemble of 100 regularized trees",
    )

    # 6. LightGBM Regressor
    lgbm = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    evaluate_model(
        name="LightGBM Regressor",
        model=lgbm,
        preprocessor_name="TREE_PREPROCESSOR",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "random_state": 42,
        },
        notes="Gradient boosted trees with histogram binning (Stage A default)",
    )

    # 7. XGBoost Regressor
    xgb_reg = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    evaluate_model(
        name="XGBoost Regressor",
        model=xgb_reg,
        preprocessor_name="TREE_PREPROCESSOR",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "tree_method": "hist",
            "random_state": 42,
        },
        notes="Histogram-based gradient boosting (Stage A default)",
    )

    # 8. Controlled Computational Benchmark: LinearSVR on 10k Train subset
    print("\n--- SVR Controlled Computational Benchmark (10k Sample) ---")
    np.random.seed(42)
    sample_indices = np.random.choice(len(X_train), size=10000, replace=False)
    if hasattr(X_train_linear, "tocsr"):
        X_train_svr = X_train_linear.tocsr()[sample_indices]
    else:
        X_train_svr = X_train_linear[sample_indices]
    y_train_svr = y_train[sample_indices]

    svr = LinearSVR(dual=False, loss="squared_epsilon_insensitive", max_iter=2000, random_state=42)
    evaluate_model(
        name="LinearSVR (10k Benchmark Subset)",
        model=svr,
        preprocessor_name="LINEAR_DISTANCE_PREPROCESSOR",
        X_tr=X_train_svr,
        X_v=X_val_linear,
        y_tr=y_train_svr,
        y_v=y_val,
        params_dict={"dual": False, "loss": "squared_epsilon_insensitive", "subset_size": 10000},
        notes="COMPUTATIONAL BENCHMARK SUBSET: Trained on 10,000 Train samples due to O(N^2) scaling",
    )

    # Save comparison table
    df_comparison = pd.DataFrame(comparison_records)
    csv_path = OUTPUT_DIR / "regression_model_comparison.csv"
    df_comparison.to_csv(csv_path, index=False)
    print(f"\nSaved regression model comparison table to: {csv_path}")

    # Save validation predictions
    df_val_preds = pd.DataFrame(val_predictions)
    parquet_path = OUTPUT_DIR / "regression_validation_predictions.parquet"
    df_val_preds.to_parquet(parquet_path, index=False)
    print(f"Saved validation predictions to: {parquet_path}")

    return df_comparison, linear_preprocessor, tree_preprocessor


if __name__ == "__main__":
    train_and_evaluate_all()
