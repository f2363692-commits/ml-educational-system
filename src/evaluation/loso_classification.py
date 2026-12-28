"""Phase 13: Leave-One-School-Out (LOSO) Robustness Evaluation for Classification.

Evaluates the tuned LightGBM Classifier architecture and hyperparameters
across all 20 independent schools using Leave-One-School-Out cross-validation.
For each school s:
  Train: all eligible development rows from the approved training period excluding school s
  Eval: rows belonging to school s
Evaluates ranking metrics (ROC-AUC, PR-AUC) and threshold metrics with the locked
decision threshold = 0.1150 (using Platt calibration).
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
import joblib
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.build_preprocessors import build_tree_preprocessor

DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "processed" / "splits" / "classification"
AUDIT_DIR = DATA_DIR / "processed" / "leakage_audit"
ROBUSTNESS_DIR = DATA_DIR / "processed" / "robustness"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models" / "classification"
ROBUSTNESS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
LOCKED_THRESHOLD = 0.1150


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


def run_loso_classification() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute Leave-One-School-Out classification evaluation for all 20 schools."""
    print("=" * 70)
    print("PHASE 13: LEAVE-ONE-SCHOOL-OUT (LOSO) CLASSIFICATION ROBUSTNESS AUDIT")
    print("=" * 70)

    # 1. Load Training data
    t0 = time.time()
    print(f"Loading classification train split from: {SPLITS_DIR / 'train.parquet'}")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    print(f"Train rows: {len(train_df):,} | Target: {TARGET_COL}")

    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        approved_features = [line.strip() for line in f if line.strip()]

    # Load Platt calibrator model
    calibrator_path = ARTIFACTS_DIR / "fitted_platt_calibrator.joblib"
    print(f"Loading Platt calibrator from: {calibrator_path}")
    calib_obj = joblib.load(calibrator_path)
    platt_model = calib_obj["platt_model"]

    school_meta = load_school_metadata()
    school_ids = sorted(train_df["school_id"].unique())
    assert len(school_ids) == 20, f"Expected exactly 20 schools, got {len(school_ids)}"

    # 2. Fit tree preprocessor on full train
    print("Precomputing transformed features on training period...")
    tree_prep = build_tree_preprocessor(approved_features, task="classification")
    X_all = tree_prep.fit_transform(train_df)
    X_all = np.ascontiguousarray(X_all, dtype=np.float32)
    y_all = train_df[TARGET_COL].values.astype(int)
    schools = train_df["school_id"].values
    print(f"Transformed matrix shape: {X_all.shape} in {time.time() - t0:.2f}s")

    # Hyperparameters strictly frozen from Phase 11 tuned LightGBM classifier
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
    print(f"\nStarting LOSO iterations for {len(school_ids)} schools (Threshold = {LOCKED_THRESHOLD:.4f})...")

    for i, s_id in enumerate(school_ids, start=1):
        fold_t0 = time.time()
        train_mask = (schools != s_id)
        eval_mask = (schools == s_id)

        # Strict isolation check
        assert s_id not in schools[train_mask], f"School {s_id} leaked into training fold!"
        assert (schools[eval_mask] == s_id).all(), f"Evaluation fold contains non-school-{s_id} data!"

        X_tr, y_tr = X_all[train_mask], y_all[train_mask]
        X_ev, y_ev = X_all[eval_mask], y_all[eval_mask]

        # Fit model on training fold
        model = lgb.LGBMClassifier(**lgbm_params)
        model.fit(X_tr, y_tr)

        # Predict raw probabilities
        p_raw = model.predict_proba(X_ev)[:, 1]

        # Calibrate using Platt scaling
        eps = 1e-12
        p_clipped = np.clip(p_raw, eps, 1.0 - eps)
        logit = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)
        p_cal = platt_model.predict_proba(logit)[:, 1]

        # Apply locked threshold
        y_pred = (p_cal >= LOCKED_THRESHOLD).astype(int)

        row_count = int(eval_mask.sum())
        pos_count = int(y_ev.sum())
        prevalence = float(pos_count / row_count)

        acc = float(accuracy_score(y_ev, y_pred))
        prec = float(precision_score(y_ev, y_pred, zero_division=0))
        rec = float(recall_score(y_ev, y_pred, zero_division=0))
        f1 = float(f1_score(y_ev, y_pred, zero_division=0))
        f2 = float(fbeta_score(y_ev, y_pred, beta=2, zero_division=0))
        roc_auc = float(roc_auc_score(y_ev, p_cal))
        pr_auc = float(average_precision_score(y_ev, p_cal))

        tn, fp, fn, tp = confusion_matrix(y_ev, y_pred, labels=[0, 1]).ravel()
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        support_flag = "ADEQUATE" if pos_count >= 50 else "LOW_POSITIVE_SUPPORT"

        s_info = school_meta[school_meta["school_id"] == s_id].iloc[0]
        s_name = s_info["school_name_en"]
        gov_name = s_info["governorate_name_en"]
        s_type = s_info["school_type"]

        fold_time = time.time() - fold_t0
        print(f"  [Fold {i:02d}/20] School {s_id:02d} ({s_name[:22]}...): "
              f"N={row_count:,} (Pos={pos_count:,}, {prevalence*100:.1f}%) | "
              f"PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} | Rec={rec:.4f} | F2={f2:.4f} ({fold_time:.1f}s)")

        records.append({
            "school_id": int(s_id),
            "school_name": str(s_name),
            "governorate": str(gov_name),
            "school_type": str(s_type),
            "rows": row_count,
            "positive_count": pos_count,
            "prevalence": prevalence,
            "support_status": support_flag,
            "threshold": LOCKED_THRESHOLD,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "f2": f2,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "fnr": fnr,
            "fpr": fpr,
            "fit_time_seconds": round(fold_time, 2)
        })

    results_df = pd.DataFrame(records)

    # Save by-school results
    out_csv = ROBUSTNESS_DIR / "classification_loso_by_school.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved LOSO classification results to: {out_csv}")

    # Summary statistics
    weakest_pr = results_df.loc[results_df["pr_auc"].idxmin()]
    weakest_rec = results_df.loc[results_df["recall"].idxmin()]
    best_pr = results_df.loc[results_df["pr_auc"].idxmax()]

    summary = {
        "school_count": len(results_df),
        "total_evaluated_rows": int(results_df["rows"].sum()),
        "total_positives": int(results_df["positive_count"].sum()),
        "mean_prevalence": float(results_df["prevalence"].mean()),
        "mean_roc_auc": float(results_df["roc_auc"].mean()),
        "std_roc_auc": float(results_df["roc_auc"].std()),
        "mean_pr_auc": float(results_df["pr_auc"].mean()),
        "std_pr_auc": float(results_df["pr_auc"].std()),
        "mean_recall": float(results_df["recall"].mean()),
        "std_recall": float(results_df["recall"].std()),
        "mean_f2": float(results_df["f2"].mean()),
        "std_f2": float(results_df["f2"].std()),
        "mean_precision": float(results_df["precision"].mean()),
        "std_precision": float(results_df["precision"].std()),
        "mean_fnr": float(results_df["fnr"].mean()),
        "mean_fpr": float(results_df["fpr"].mean()),
        "weakest_school": {
            "by_pr_auc": {
                "school_id": int(weakest_pr["school_id"]),
                "school_name": str(weakest_pr["school_name"]),
                "pr_auc": float(weakest_pr["pr_auc"]),
                "recall": float(weakest_pr["recall"]),
                "f2": float(weakest_pr["f2"])
            },
            "by_recall": {
                "school_id": int(weakest_rec["school_id"]),
                "school_name": str(weakest_rec["school_name"]),
                "pr_auc": float(weakest_rec["pr_auc"]),
                "recall": float(weakest_rec["recall"]),
                "f2": float(weakest_rec["f2"])
            }
        },
        "best_school": {
            "school_id": int(best_pr["school_id"]),
            "school_name": str(best_pr["school_name"]),
            "pr_auc": float(best_pr["pr_auc"]),
            "recall": float(best_pr["recall"]),
            "f2": float(best_pr["f2"])
        }
    }

    print("\n" + "=" * 50)
    print("LOSO CLASSIFICATION SUMMARY STATISTICS")
    print("=" * 50)
    print(f"Schools evaluated: {summary['school_count']}")
    print(f"Mean ROC-AUC: {summary['mean_roc_auc']:.4f} ± {summary['std_roc_auc']:.4f}")
    print(f"Mean PR-AUC: {summary['mean_pr_auc']:.4f} ± {summary['std_pr_auc']:.4f}")
    print(f"Mean Recall: {summary['mean_recall']:.4f} ± {summary['std_recall']:.4f}")
    print(f"Mean F2: {summary['mean_f2']:.4f} ± {summary['std_f2']:.4f}")
    print(f"Weakest Fold (PR-AUC): School {summary['weakest_school']['by_pr_auc']['school_id']} ({summary['weakest_school']['by_pr_auc']['school_name']}) - PR-AUC: {summary['weakest_school']['by_pr_auc']['pr_auc']:.4f}")

    return results_df, summary


if __name__ == "__main__":
    run_loso_classification()
