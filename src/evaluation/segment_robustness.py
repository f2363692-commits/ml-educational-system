"""Phase 13: Segment Robustness Evaluation for Regression and Classification.

Evaluates the locked Phase 10 regression pipeline and locked Phase 12 classification predictor
across key student and institutional segments on the validation dataset:
- Grade level (1 to 12)
- School type (Public, Private)
- Gender (Male, Female)
- Governorate (6 governorates)
- Attendance band (<80%, 80-89%, 90-94%, >=95%)
- Term 1 GPA band (<60, 60-69, 70-79, 80-89, 90-100)
- Prior-year GPA band (Regression)
- Prior-year risk status (Classification)
- Financial hardship status (0, 1)
- Attending home area flag (Classification)
- Attending home governorate flag (Classification)
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
ROBUSTNESS_DIR = DATA_DIR / "processed" / "robustness"
ROBUSTNESS_DIR.mkdir(parents=True, exist_ok=True)

REG_TARGET = "target_final_gpa_score"
CLS_TARGET = "target_at_risk"
LOCKED_THRESHOLD = 0.1150


def assign_attendance_band(att_rate: pd.Series) -> pd.Series:
    """Categorize attendance percentage into standard bands."""
    conditions = [
        att_rate < 80.0,
        (att_rate >= 80.0) & (att_rate < 90.0),
        (att_rate >= 90.0) & (att_rate < 95.0),
        att_rate >= 95.0,
    ]
    choices = [
        "< 80% (Chronic Absenteeism)",
        "80 - 89% (At-Risk Attendance)",
        "90 - 94% (Acceptable)",
        ">= 95% (Regular Attendance)",
    ]
    return pd.Series(np.select(conditions, choices, default="Unknown"), index=att_rate.index)


def assign_gpa_band(gpa: pd.Series) -> pd.Series:
    """Categorize GPA into standard performance bands."""
    conditions = [
        gpa.isna(),
        gpa < 60.0,
        (gpa >= 60.0) & (gpa < 70.0),
        (gpa >= 70.0) & (gpa < 80.0),
        (gpa >= 80.0) & (gpa < 90.0),
        gpa >= 90.0,
    ]
    choices = [
        "No Prior Year / Missing",
        "< 60 (Failing / Severe Risk)",
        "60 - 69 (Marginal)",
        "70 - 79 (Competent)",
        "80 - 89 (Good)",
        "90 - 100 (Excellent)",
    ]
    return pd.Series(np.select(conditions, choices, default="Unknown"), index=gpa.index)


def load_enriched_validation_data() -> pd.DataFrame:
    """Load validation split and enrich with school, governorate, and segment bins."""
    val_path = DATA_DIR / "processed" / "splits" / "classification" / "validation.parquet"
    val_df = pd.read_parquet(val_path)

    # Load school dimensions
    dim_schools = pd.read_parquet(DATA_DIR / "raw" / "dimensions" / "dim_schools.parquet")
    dim_gov = pd.read_parquet(DATA_DIR / "raw" / "dimensions" / "dim_governorates.parquet")
    m_school = dim_schools.merge(
        dim_gov[["governorate_id", "governorate_name_en"]],
        on="governorate_id",
        how="left"
    )

    val_enriched = val_df.merge(
        m_school[["school_id", "school_name_en", "governorate_name_en"]],
        on="school_id",
        how="left"
    )

    # Also load regression target if absent
    if REG_TARGET not in val_enriched.columns:
        reg_val = pd.read_parquet(DATA_DIR / "processed" / "splits" / "regression" / "validation.parquet")
        val_enriched[REG_TARGET] = reg_val[REG_TARGET].values

    # Add segment bands
    val_enriched["attendance_band"] = assign_attendance_band(val_enriched["term1_attendance_rate"])
    val_enriched["term1_gpa_band"] = assign_gpa_band(val_enriched["term1_gpa"])
    val_enriched["prior_gpa_band"] = assign_gpa_band(val_enriched["prior_year_final_gpa"])

    # Prior year risk label
    val_enriched["prior_risk_label"] = np.where(
        val_enriched["prior_year_at_risk"].isna(),
        "No Prior Year (Grade 1)",
        np.where(val_enriched["prior_year_at_risk"] == 1.0, "Prior At-Risk (1)", "Prior Safe (0)")
    )

    # Financial hardship label
    val_enriched["hardship_label"] = np.where(
        val_enriched["term1_financial_hardship_flag"] == 1,
        "Financial Hardship (1)",
        "No Hardship (0)"
    )

    # Commute labels
    val_enriched["home_area_label"] = np.where(
        val_enriched["is_attending_home_area"] == 1,
        "Attending Home Area",
        "Attending Outside Area"
    )
    val_enriched["home_gov_label"] = np.where(
        val_enriched["is_attending_home_governorate"] == 1,
        "Attending Home Governorate",
        "Attending Outside Governorate"
    )

    return val_enriched


def evaluate_regression_segments(val_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate locked regression model by segments."""
    print("\n--- Evaluating Regression Segment Robustness ---")
    reg_pipeline_path = PROJECT_ROOT / "artifacts" / "models" / "regression" / "final_regression_pipeline.joblib"
    reg_model = joblib.load(reg_pipeline_path)

    y_true = val_df[REG_TARGET].values
    y_pred = reg_model.predict(val_df)
    residuals = y_true - y_pred  # signed error

    val_df = val_df.copy()
    val_df["reg_pred"] = y_pred
    val_df["residual"] = residuals

    segment_configs = [
        ("grade_level", "grade_level_id"),
        ("school_type", "school_type"),
        ("gender", "gender"),
        ("governorate", "governorate_name_en"),
        ("attendance_band", "attendance_band"),
        ("term1_gpa_band", "term1_gpa_band"),
        ("prior_gpa_band", "prior_gpa_band"),
        ("financial_hardship", "hardship_label"),
    ]

    records = []
    for seg_type, seg_col in segment_configs:
        for val, grp in val_df.groupby(seg_col):
            n = len(grp)
            y_t = grp[REG_TARGET].values
            y_p = grp["reg_pred"].values
            res = grp["residual"].values

            mae = float(mean_absolute_error(y_t, y_p))
            mse = float(mean_squared_error(y_t, y_p))
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 and np.var(y_t) > 0 else 0.0
            mean_signed_error = float(np.mean(res))

            support = "LOW_SUPPORT" if n < 200 else "ADEQUATE"

            records.append({
                "segment_dimension": seg_type,
                "segment_value": str(val),
                "rows": int(n),
                "support_status": support,
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "r2": r2,
                "mean_signed_error": mean_signed_error,
            })

    df = pd.DataFrame(records)
    out_path = ROBUSTNESS_DIR / "regression_segment_robustness.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved regression segment results to: {out_path} ({len(df)} groups)")
    return df


def evaluate_classification_segments(val_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate locked classification model by segments using threshold = 0.1150."""
    print("\n--- Evaluating Classification Segment Robustness ---")
    cls_pipeline_path = PROJECT_ROOT / "artifacts" / "models" / "classification" / "final_classification_pipeline.joblib"
    cls_model = joblib.load(cls_pipeline_path)

    y_true = val_df[CLS_TARGET].values.astype(int)
    y_prob = cls_model.predict_proba(val_df)[:, 1]
    y_pred = (y_prob >= LOCKED_THRESHOLD).astype(int)

    val_df = val_df.copy()
    val_df["cls_prob"] = y_prob
    val_df["cls_pred"] = y_pred

    segment_configs = [
        ("grade_level", "grade_level_id"),
        ("school_type", "school_type"),
        ("gender", "gender"),
        ("governorate", "governorate_name_en"),
        ("attendance_band", "attendance_band"),
        ("term1_gpa_band", "term1_gpa_band"),
        ("prior_risk_status", "prior_risk_label"),
        ("financial_hardship", "hardship_label"),
        ("attending_home_area", "home_area_label"),
        ("attending_home_governorate", "home_gov_label"),
    ]

    records = []
    for seg_type, seg_col in segment_configs:
        for val, grp in val_df.groupby(seg_col):
            n = len(grp)
            y_t = grp[CLS_TARGET].values.astype(int)
            y_pr = grp["cls_prob"].values
            y_p = grp["cls_pred"].values

            pos_count = int(y_t.sum())
            prevalence = float(pos_count / n) if n > 0 else 0.0

            acc = float(accuracy_score(y_t, y_p))
            prec = float(precision_score(y_t, y_p, zero_division=0))
            rec = float(recall_score(y_t, y_p, zero_division=0))
            f1 = float(f1_score(y_t, y_p, zero_division=0))
            f2 = float(fbeta_score(y_t, y_p, beta=2, zero_division=0))

            # AUC metrics require both classes
            if len(np.unique(y_t)) > 1:
                roc_auc = float(roc_auc_score(y_t, y_pr))
                pr_auc = float(average_precision_score(y_t, y_pr))
            else:
                roc_auc = np.nan
                pr_auc = np.nan

            tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
            fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

            support = "ADEQUATE"
            if n < 200:
                support = "LOW_SUPPORT"
            elif pos_count < 50:
                support = "LOW_POSITIVE_SUPPORT"

            records.append({
                "segment_dimension": seg_type,
                "segment_value": str(val),
                "rows": int(n),
                "positive_count": pos_count,
                "prevalence": prevalence,
                "support_status": support,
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
            })

    df = pd.DataFrame(records)
    out_path = ROBUSTNESS_DIR / "classification_segment_robustness.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved classification segment results to: {out_path} ({len(df)} groups)")
    return df


def run_segment_robustness_audit() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute complete segment robustness analysis."""
    print("=" * 70)
    print("PHASE 13: SEGMENT ROBUSTNESS AUDIT (VALIDATION COHORT)")
    print("=" * 70)
    val_df = load_enriched_validation_data()
    reg_df = evaluate_regression_segments(val_df)
    cls_df = evaluate_classification_segments(val_df)
    return reg_df, cls_df


if __name__ == "__main__":
    run_segment_robustness_audit()
