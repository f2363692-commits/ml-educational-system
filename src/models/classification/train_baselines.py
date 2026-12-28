"""Stage A: Baseline Classification Model Screening.

Evaluates at least 7 core classification algorithms plus baselines and benchmark:
1. DummyClassifier (most_frequent)
2. DummyClassifier (stratified)
3. Logistic Regression (Standard)
4. Logistic Regression (Balanced class_weight)
5. Decision Tree Classifier
6. Random Forest Classifier
7. HistGradientBoosting Classifier
8. XGBoost Classifier
9. LightGBM Classifier
10. LinearSVC (Controlled 10k Benchmark Subset)

Strict Rules:
- All preprocessors and models fit ONLY on Train (914,534 rows).
- Validation (123,610 rows) is transform and inference only.
- Test holdout is completely untouched (0 fit, 0 transform, 0 predict).
- Evaluates at fixed DEFAULT threshold (0.50). No threshold optimization in Phase 11.
- Metrics recorded: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, fit/inference time.
"""

import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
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
    build_linear_distance_preprocessor,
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


def load_data():
    """Load classification Train and Validation splits and approved features."""
    print("Loading classification data splits...")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet")

    with open(AUDIT_DIR / "classification_approved_features.txt", "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]

    active_features = [
        f for f in approved if f not in ZERO_VARIANCE_FEATURES and f not in METADATA_KEYS
    ]

    print(f"  Train shape: {train_df.shape} (target: {TARGET_COL})")
    print(f"  Validation shape: {val_df.shape}")
    print(f"  Approved features: {len(approved)} | Active base: {len(active_features)}")

    # Strict assertion: target absent from feature lists
    assert TARGET_COL not in active_features, "Target cannot be in predictors"
    assert "target_final_gpa_score" not in active_features, "Regression target cannot be in classification predictors"

    X_train = train_df[active_features]
    y_train = train_df[TARGET_COL].values
    X_val = val_df[active_features]
    y_val = val_df[TARGET_COL].values

    return train_df, val_df, approved, active_features, X_train, y_train, X_val, y_val


def compute_classification_metrics(y_true, y_pred, y_prob=None):
    """Compute standard classification metrics at default operating point."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    if y_prob is not None:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            roc_auc = 0.5
        try:
            pr_auc = float(average_precision_score(y_true, y_prob))
        except Exception:
            pr_auc = float(np.mean(y_true))
    else:
        roc_auc = 0.5
        pr_auc = float(np.mean(y_true))

    return {
        "accuracy": round(acc, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def train_and_screen_baselines():
    """Execute Stage A baseline model screening."""
    train_df, val_df, approved, active_features, X_train, y_train, X_val, y_val = load_data()

    print("\n--- Fitting Preprocessing Pipelines on Train ---")
    t0 = time.time()
    linear_preprocessor = build_linear_distance_preprocessor(approved, task="classification")
    X_train_linear = linear_preprocessor.fit_transform(X_train)
    X_val_linear = linear_preprocessor.transform(X_val)
    print(f"Linear Preprocessor fit & transform completed in {time.time() - t0:.2f}s")
    print(f"  X_train_linear shape: {X_train_linear.shape}, X_val_linear shape: {X_val_linear.shape}")

    t0 = time.time()
    tree_preprocessor = build_tree_preprocessor(approved, task="classification")
    X_train_tree = tree_preprocessor.fit_transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)
    print(f"Tree Preprocessor fit & transform completed in {time.time() - t0:.2f}s")
    print(f"  X_train_tree shape: {X_train_tree.shape}, X_val_tree shape: {X_val_tree.shape}")

    assert X_train_linear.shape[1] == 116, f"Expected 116 linear features, got {X_train_linear.shape[1]}"
    assert X_train_tree.shape[1] == 116, f"Expected 116 tree features, got {X_train_tree.shape[1]}"

    comparison_records = []
    val_predictions = {"actual": y_val}

    def evaluate_candidate(
        name, model, preprocessor_name, strategy_name, X_tr, X_v, y_tr, y_v, params_dict, notes=""
    ):
        print(f"\n[Screening] {name} ({strategy_name} | {preprocessor_name})...")
        t_fit_start = time.time()
        model.fit(X_tr, y_tr)
        fit_time = time.time() - t_fit_start

        # Inference on Validation
        t_inf_start = time.time()
        if hasattr(model, "predict_proba"):
            probs_v = model.predict_proba(X_v)[:, 1]
            preds_v = (probs_v >= DEFAULT_THRESHOLD).astype(int)
        elif hasattr(model, "decision_function"):
            raw_scores = model.decision_function(X_v)
            # Sigmoid mapping for AUC calculation
            probs_v = 1.0 / (1.0 + np.exp(-raw_scores))
            preds_v = (raw_scores >= 0).astype(int)
        else:
            preds_v = model.predict(X_v)
            probs_v = None
        val_inf_time = time.time() - t_inf_start

        # Metrics on Validation
        val_metrics = compute_classification_metrics(y_v, preds_v, probs_v)

        # Overfitting check: Train metrics
        if hasattr(model, "predict_proba"):
            probs_tr = model.predict_proba(X_tr)[:, 1]
            preds_tr = (probs_tr >= DEFAULT_THRESHOLD).astype(int)
            tr_roc_auc = round(float(roc_auc_score(y_tr, probs_tr)), 5)
        else:
            preds_tr = model.predict(X_tr)
            tr_roc_auc = 0.5

        tr_acc = round(float(accuracy_score(y_tr, preds_tr)), 5)
        tr_f1 = round(float(f1_score(y_tr, preds_tr, zero_division=0)), 5)

        print(
            f"  Val Acc: {val_metrics['accuracy']:.4f} | Prec: {val_metrics['precision']:.4f} | "
            f"Rec: {val_metrics['recall']:.4f} | F1: {val_metrics['f1']:.4f} | "
            f"ROC-AUC: {val_metrics['roc_auc']:.4f} | PR-AUC: {val_metrics['pr_auc']:.4f}"
        )
        print(f"  Confusion Matrix: TN={val_metrics['tn']}, FP={val_metrics['fp']}, FN={val_metrics['fn']}, TP={val_metrics['tp']}")
        print(f"  Train Acc: {tr_acc:.4f} | Train F1: {tr_f1:.4f} | Train ROC-AUC: {tr_roc_auc:.4f}")
        print(f"  Fit time: {fit_time:.2f}s | Val inference time: {val_inf_time:.2f}s")

        if probs_v is not None:
            val_predictions[f"{name}_prob"] = probs_v
        val_predictions[f"{name}_pred"] = preds_v

        record = {
            "model_name": name,
            "imbalance_strategy": strategy_name,
            "preprocessor": preprocessor_name,
            "train_rows": len(X_tr) if hasattr(X_tr, "__len__") else X_tr.shape[0],
            "validation_rows": len(X_v) if hasattr(X_v, "__len__") else X_v.shape[0],
            "threshold": DEFAULT_THRESHOLD,
            "train_accuracy": tr_acc,
            "train_f1": tr_f1,
            "train_roc_auc": tr_roc_auc,
            "validation_accuracy": val_metrics["accuracy"],
            "validation_precision": val_metrics["precision"],
            "validation_recall": val_metrics["recall"],
            "validation_f1": val_metrics["f1"],
            "validation_roc_auc": val_metrics["roc_auc"],
            "validation_pr_auc": val_metrics["pr_auc"],
            "tn": val_metrics["tn"],
            "fp": val_metrics["fp"],
            "fn": val_metrics["fn"],
            "tp": val_metrics["tp"],
            "fit_time_seconds": round(fit_time, 2),
            "inference_time_seconds": round(val_inf_time, 3),
            "hyperparameters": json.dumps(params_dict),
            "notes": notes,
        }
        comparison_records.append(record)
        gc.collect()
        return model

    # 1. DummyClassifier (most_frequent)
    dummy_mf = DummyClassifier(strategy="most_frequent")
    evaluate_candidate(
        name="Dummy (Most Frequent)",
        model=dummy_mf,
        preprocessor_name="None (Baseline)",
        strategy_name="ORIGINAL DISTRIBUTION",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"strategy": "most_frequent"},
        notes="Majority class trivial baseline (predicts 0 always)",
    )

    # 2. DummyClassifier (stratified)
    dummy_strat = DummyClassifier(strategy="stratified", random_state=42)
    evaluate_candidate(
        name="Dummy (Stratified)",
        model=dummy_strat,
        preprocessor_name="None (Baseline)",
        strategy_name="ORIGINAL DISTRIBUTION",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"strategy": "stratified", "random_state": 42},
        notes="Proportional random guess baseline",
    )

    # 3. Logistic Regression (Standard)
    lr_std = LogisticRegression(max_iter=1000, random_state=42)
    evaluate_candidate(
        name="Logistic Regression",
        model=lr_std,
        preprocessor_name="LINEAR_DISTANCE_PREPROCESSOR",
        strategy_name="ORIGINAL DISTRIBUTION",
        X_tr=X_train_linear,
        X_v=X_val_linear,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"max_iter": 1000, "class_weight": None, "random_state": 42},
        notes="Standard L2 regularized logistic regression on scaled inputs",
    )

    # 4. Logistic Regression (Class Weighted)
    lr_bal = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    evaluate_candidate(
        name="Logistic Regression (Balanced)",
        model=lr_bal,
        preprocessor_name="LINEAR_DISTANCE_PREPROCESSOR",
        strategy_name="CLASS WEIGHTING",
        X_tr=X_train_linear,
        X_v=X_val_linear,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"max_iter": 1000, "class_weight": "balanced", "random_state": 42},
        notes="Class-weighted inverse frequency penalty",
    )

    # 5. Decision Tree Classifier
    dt = DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=42)
    evaluate_candidate(
        name="Decision Tree",
        model=dt,
        preprocessor_name="TREE_PREPROCESSOR",
        strategy_name="ORIGINAL DISTRIBUTION",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"max_depth": 10, "min_samples_leaf": 50, "random_state": 42},
        notes="Single CART tree with depth and leaf size control",
    )

    # 6. Random Forest Classifier
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=50,
        max_features=0.5,
        n_jobs=-1,
        random_state=42,
    )
    evaluate_candidate(
        name="Random Forest",
        model=rf,
        preprocessor_name="TREE_PREPROCESSOR",
        strategy_name="ORIGINAL DISTRIBUTION",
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
        notes="Ensemble of 100 bagging trees",
    )

    # 7. HistGradientBoosting Classifier
    hgb = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=42,
    )
    evaluate_candidate(
        name="HistGradientBoosting",
        model=hgb,
        preprocessor_name="TREE_PREPROCESSOR",
        strategy_name="ORIGINAL DISTRIBUTION",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 31, "random_state": 42},
        notes="Histogram-based gradient boosting (sklearn)",
    )

    # 8. XGBoost Classifier
    xgb_clf = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    )
    evaluate_candidate(
        name="XGBoost Classifier",
        model=xgb_clf,
        preprocessor_name="TREE_PREPROCESSOR",
        strategy_name="ORIGINAL DISTRIBUTION",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "random_state": 42,
        },
        notes="Extreme gradient boosting baseline",
    )

    # 9. LightGBM Classifier (Original Distribution)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    evaluate_candidate(
        name="LightGBM Classifier",
        model=lgb_clf,
        preprocessor_name="TREE_PREPROCESSOR",
        strategy_name="ORIGINAL DISTRIBUTION",
        X_tr=X_train_tree,
        X_v=X_val_tree,
        y_tr=y_train,
        y_v=y_val,
        params_dict={"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "random_state": 42},
        notes="LightGBM baseline under original class distribution",
    )

    # 10. LinearSVC (Controlled 10k Benchmark Subset)
    print("\n--- SVC Controlled Computational Benchmark (10k Sample) ---")
    np.random.seed(42)
    sample_indices = np.random.choice(len(X_train), size=10000, replace=False)
    if hasattr(X_train_linear, "tocsr"):
        X_tr_svc = X_train_linear.tocsr()[sample_indices]
    else:
        X_tr_svc = X_train_linear[sample_indices]
    y_tr_svc = y_train[sample_indices]

    svc = LinearSVC(dual=False, max_iter=2000, random_state=42)
    evaluate_candidate(
        name="LinearSVC (10k Benchmark Subset)",
        model=svc,
        preprocessor_name="LINEAR_DISTANCE_PREPROCESSOR",
        strategy_name="ORIGINAL DISTRIBUTION",
        X_tr=X_tr_svc,
        X_v=X_val_linear,
        y_tr=y_tr_svc,
        y_v=y_val,
        params_dict={"dual": False, "max_iter": 2000, "subset_size": 10000, "random_state": 42},
        notes="COMPUTATIONAL BENCHMARK SUBSET: Trained on 10,000 Train rows due to O(N^2) scaling",
    )

    # Save initial comparison CSV
    df_comp = pd.DataFrame(comparison_records)
    csv_path = OUTPUT_DIR / "classification_model_comparison.csv"
    df_comp.to_csv(csv_path, index=False)
    print(f"\nSaved initial classification comparison to: {csv_path}")

    # Save validation predictions
    df_val_preds = pd.DataFrame(val_predictions)
    val_pred_path = OUTPUT_DIR / "classification_validation_predictions.parquet"
    df_val_preds.to_parquet(val_pred_path, index=False)
    print(f"Saved validation predictions to: {val_pred_path}")

    return df_comp


if __name__ == "__main__":
    train_and_screen_baselines()
