"""Stage B: Controlled Hyperparameter Tuning with Temporal Expanding-Window CV.

Strict Rules:
- Primary selection uses PR-AUC and ROC-AUC for probability ranking quality.
- Tuning is conducted SOLELY inside Train using chronological expanding-window folds:
    * Fold 1: Train years 1–13 -> Validate year 14
    * Fold 2: Train years 1–14 -> Validate year 15
    * Fold 3: Train years 1–15 -> Validate year 16
- NO random shuffling; NO future-to-past leakage.
- Validation holdout (years 17-18) and Test holdout (years 19-20) are NOT used during tuning.
- Tunes top 2 candidates: LightGBM Classifier and XGBoost Classifier.
- Evaluates tuned models on full Validation at default 0.50 threshold.
- Appends tuned results to `data/processed/models/classification/classification_model_comparison.csv`.
"""

import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
import lightgbm as lgb
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.build_preprocessors import (
    build_tree_preprocessor,
    ZERO_VARIANCE_FEATURES,
    METADATA_KEYS,
)

SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "classification"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "classification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
DEFAULT_THRESHOLD = 0.50


def get_temporal_folds(train_df: pd.DataFrame):
    """Generate 3 chronological expanding-window folds inside Train."""
    years = train_df["academic_year_id"].values
    
    idx_tr_1 = np.where(years <= 13)[0]
    idx_val_1 = np.where(years == 14)[0]
    
    idx_tr_2 = np.where(years <= 14)[0]
    idx_val_2 = np.where(years == 15)[0]
    
    idx_tr_3 = np.where(years <= 15)[0]
    idx_val_3 = np.where(years == 16)[0]
    
    folds = [
        {"name": "Fold 1 (Train <=13 -> Val 14)", "train_idx": idx_tr_1, "val_idx": idx_val_1},
        {"name": "Fold 2 (Train <=14 -> Val 15)", "train_idx": idx_tr_2, "val_idx": idx_val_2},
        {"name": "Fold 3 (Train <=15 -> Val 16)", "train_idx": idx_tr_3, "val_idx": idx_val_3},
    ]
    return folds


def run_temporal_cv(model_cls, param_grid, X_train_preprocessed, y_train, folds, is_lgb=False):
    """Run temporal expanding CV and return the best parameter set by PR-AUC."""
    best_score = -1.0
    best_params = None
    cv_records = []

    for params in param_grid:
        fold_pr_aucs = []
        fold_roc_aucs = []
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
                model = model_cls(**params, eval_metric="logloss", n_jobs=-1, random_state=42)

            model.fit(X_tr_f, y_tr_f)
            probs = model.predict_proba(X_val_f)[:, 1]
            pr_auc = float(average_precision_score(y_val_f, probs))
            roc_auc = float(roc_auc_score(y_val_f, probs))
            fold_pr_aucs.append(pr_auc)
            fold_roc_aucs.append(roc_auc)

        mean_pr = float(np.mean(fold_pr_aucs))
        mean_roc = float(np.mean(fold_roc_aucs))
        print(f"  Params: {params} -> Mean CV PR-AUC: {mean_pr:.5f}, ROC-AUC: {mean_roc:.5f}")
        cv_records.append({"params": params, "mean_cv_pr_auc": mean_pr, "mean_cv_roc_auc": mean_roc})

        if mean_pr > best_score:
            best_score = mean_pr
            best_params = params

    return best_params, best_score, cv_records


def tune_classification_models():
    """Execute Stage B classification tuning."""
    print("=== [PHASE 11] Stage B: Controlled Temporal Tuning ===")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet")

    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]

    active_features = [
        f for f in approved if f not in ZERO_VARIANCE_FEATURES and f not in METADATA_KEYS
    ]

    X_train = train_df[active_features]
    y_train = train_df[TARGET_COL].values
    X_val = val_df[active_features]
    y_val = val_df[TARGET_COL].values

    print("\nPre-transforming with Train-fitted TREE_PREPROCESSOR...")
    tree_preprocessor = build_tree_preprocessor(approved, task="classification")
    X_tr_tree = tree_preprocessor.fit_transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)

    folds = get_temporal_folds(train_df)
    for f in folds:
        print(f"  {f['name']}: Train size={len(f['train_idx']):,}, Val size={len(f['val_idx']):,}")

    # 1. Tune LightGBM Classifier
    print("\n--- Tuning LightGBM Classifier (Controlled Grid: 4 Configurations) ---")
    lgb_grid = [
        {"n_estimators": 350, "learning_rate": 0.05, "num_leaves": 31, "colsample_bytree": 0.85},
        {"n_estimators": 450, "learning_rate": 0.04, "num_leaves": 45, "colsample_bytree": 0.80, "reg_lambda": 1.0},
        {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 63, "colsample_bytree": 0.85, "reg_lambda": 2.0},
        {"n_estimators": 400, "learning_rate": 0.04, "num_leaves": 31, "colsample_bytree": 0.90, "reg_alpha": 0.1},
    ]
    best_lgb_params, best_lgb_pr, _ = run_temporal_cv(
        lgb.LGBMClassifier, lgb_grid, X_tr_tree, y_train, folds, is_lgb=True
    )
    print(f"  Best LightGBM Params: {best_lgb_params} with Mean CV PR-AUC: {best_lgb_pr:.5f}")

    # 2. Tune XGBoost Classifier
    print("\n--- Tuning XGBoost Classifier (Controlled Grid: 3 Configurations) ---")
    xgb_grid = [
        {"n_estimators": 350, "learning_rate": 0.05, "max_depth": 6, "colsample_bytree": 0.85, "tree_method": "hist"},
        {"n_estimators": 450, "learning_rate": 0.03, "max_depth": 6, "colsample_bytree": 0.80, "tree_method": "hist"},
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5, "colsample_bytree": 0.90, "tree_method": "hist"},
    ]
    best_xgb_params, best_xgb_pr, _ = run_temporal_cv(
        xgb.XGBClassifier, xgb_grid, X_tr_tree, y_train, folds, is_lgb=False
    )
    print(f"  Best XGBoost Params: {best_xgb_params} with Mean CV PR-AUC: {best_xgb_pr:.5f}")

    # Retrain tuned models on full Train, evaluate on full Validation
    print("\n--- Retraining Tuned Models on Full Train & Evaluating on Validation ---")
    csv_path = OUTPUT_DIR / "classification_model_comparison.csv"
    df_comp = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()

    new_records = []
    val_pred_updates = {}

    def retrain_and_log(name, model, params_dict, notes=""):
        print(f"\nRetraining {name} on full Train ({X_tr_tree.shape[0]:,} rows)...")
        t0 = time.time()
        model.fit(X_tr_tree, y_train)
        fit_time = time.time() - t0

        t0 = time.time()
        probs_v = model.predict_proba(X_val_tree)[:, 1]
        preds_v = (probs_v >= DEFAULT_THRESHOLD).astype(int)
        inf_time = time.time() - t0

        probs_tr = model.predict_proba(X_tr_tree)[:, 1]
        preds_tr = (probs_tr >= DEFAULT_THRESHOLD).astype(int)

        acc = float(accuracy_score(y_val, preds_v))
        prec = float(precision_score(y_val, preds_v, zero_division=0))
        rec = float(recall_score(y_val, preds_v, zero_division=0))
        f1 = float(f1_score(y_val, preds_v, zero_division=0))
        roc = float(roc_auc_score(y_val, probs_v))
        pr_auc = float(average_precision_score(y_val, probs_v))
        cm = confusion_matrix(y_val, preds_v)
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        tr_acc = float(accuracy_score(y_train, preds_tr))
        tr_f1 = float(f1_score(y_train, preds_tr, zero_division=0))
        tr_roc = float(roc_auc_score(y_train, probs_tr))

        print(
            f"  Val Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | "
            f"ROC-AUC: {roc:.4f} | PR-AUC: {pr_auc:.4f}"
        )
        print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        print(f"  Train Acc: {tr_acc:.4f} | Train F1: {tr_f1:.4f} | Train ROC-AUC: {tr_roc:.4f}")
        print(f"  Fit time: {fit_time:.2f}s | Val inference time: {inf_time:.2f}s")

        val_pred_updates[f"{name}_prob"] = probs_v
        val_pred_updates[f"{name}_pred"] = preds_v

        record = {
            "model_name": name,
            "imbalance_strategy": "ORIGINAL DISTRIBUTION",
            "preprocessor": "TREE_PREPROCESSOR",
            "train_rows": len(y_train),
            "validation_rows": len(y_val),
            "threshold": DEFAULT_THRESHOLD,
            "train_accuracy": round(tr_acc, 5),
            "train_f1": round(tr_f1, 5),
            "train_roc_auc": round(tr_roc, 5),
            "validation_accuracy": round(acc, 5),
            "validation_precision": round(prec, 5),
            "validation_recall": round(rec, 5),
            "validation_f1": round(f1, 5),
            "validation_roc_auc": round(roc, 5),
            "validation_pr_auc": round(pr_auc, 5),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "fit_time_seconds": round(fit_time, 2),
            "inference_time_seconds": round(inf_time, 3),
            "hyperparameters": json.dumps(params_dict),
            "notes": notes,
        }
        new_records.append(record)
        return model

    # Tuned LightGBM
    lgb_tuned = lgb.LGBMClassifier(**best_lgb_params, n_jobs=-1, random_state=42, verbose=-1)
    retrain_and_log(
        "Tuned LightGBM Classifier",
        lgb_tuned,
        best_lgb_params,
        notes=f"Stage B: Tuned via 3-fold expanding CV (Mean CV PR-AUC={best_lgb_pr:.4f})",
    )

    # Tuned XGBoost
    xgb_tuned = xgb.XGBClassifier(**best_xgb_params, eval_metric="logloss", n_jobs=-1, random_state=42)
    retrain_and_log(
        "Tuned XGBoost Classifier",
        xgb_tuned,
        best_xgb_params,
        notes=f"Stage B: Tuned via 3-fold expanding CV (Mean CV PR-AUC={best_xgb_pr:.4f})",
    )

    # Update comparison table
    df_updated = pd.concat([df_comp, pd.DataFrame(new_records)], ignore_index=True)
    df_updated.to_csv(csv_path, index=False)
    print(f"\nUpdated comparison table at: {csv_path}")

    # Update validation predictions parquet
    parquet_path = OUTPUT_DIR / "classification_validation_predictions.parquet"
    if parquet_path.exists():
        df_vp = pd.read_parquet(parquet_path)
        for k, v in val_pred_updates.items():
            df_vp[k] = v
        df_vp.to_parquet(parquet_path, index=False)
        print(f"Updated validation predictions at: {parquet_path}")

    # Save tuning summary
    summary_data = {
        "strategy": "Chronological Expanding-Window Folds on Train",
        "fold_count": 3,
        "folds": [
            {"fold": 1, "train_years": "1-13", "val_year": "14"},
            {"fold": 2, "train_years": "1-14", "val_year": "15"},
            {"fold": 3, "train_years": "1-15", "val_year": "16"},
        ],
        "best_lightgbm": {"params": best_lgb_params, "cv_pr_auc": best_lgb_pr},
        "best_xgboost": {"params": best_xgb_params, "cv_pr_auc": best_xgb_pr},
    }
    with open(OUTPUT_DIR / "classification_tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    return summary_data


if __name__ == "__main__":
    tune_classification_models()
