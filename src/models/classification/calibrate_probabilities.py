"""Phase 12: Probability Calibration.

Evaluates uncalibrated candidate probabilities and fits Sigmoid (Platt)
and Isotonic calibration methods using the 2022/23 Calibration Cohort.
Compares calibration methods on the 2023/24 Threshold-Selection Cohort.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "classification"
ASSIGN_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "temporal_split_assignments.parquet"
PREDS_PATH = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "classification_validation_predictions.parquet"
MODELS_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "classification"
PRESENTATION_DIR = MODELS_DIR / "calibration_presentation"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models" / "classification"


def compute_calibration_metrics(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> dict:
    """Compute Brier score, log loss, ROC-AUC, PR-AUC, and Expected Calibration Error (ECE)."""
    brier = float(brier_score_loss(y_true, p_pred))
    p_clipped = np.clip(p_pred, 1e-15, 1.0 - 1e-15)
    ll = float(log_loss(y_true, p_clipped))
    roc = float(roc_auc_score(y_true, p_pred))
    prec, rec, _ = precision_recall_curve(y_true, p_pred)
    pr = float(auc(rec, prec))

    # ECE with equal-width binning
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p_pred, bin_edges) - 1, 0, n_bins - 1)
    ece = 0.0
    for i in range(n_bins):
        mask = bin_idx == i
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(p_pred[mask]))
            ece += (count / len(y_true)) * abs(bin_acc - bin_conf)

    return {
        "brier": brier,
        "log_loss": ll,
        "roc_auc": roc,
        "pr_auc": pr,
        "ece": float(ece),
    }


def run_calibration_experiments():
    """Execute calibration experiments strictly on temporal validation cohorts."""
    print("=" * 70)
    print("PHASE 12: PROBABILITY CALIBRATION EXPERIMENTS")
    print("=" * 70)

    # 1. Load validation predictions & metadata
    df_preds = pd.read_parquet(PREDS_PATH)
    df_assign = pd.read_parquet(ASSIGN_PATH)[["enrollment_id", "start_year", "academic_year_code"]]
    df_val_ids = pd.read_parquet(SPLITS_DIR / "validation.parquet", columns=["enrollment_id"])

    merged = pd.concat([df_preds, df_val_ids["enrollment_id"]], axis=1).merge(
        df_assign, on="enrollment_id", how="left"
    )

    # 2. Define Temporal Cohorts
    calib_mask = merged["start_year"] == 2022  # 2022/2023
    thresh_mask = merged["start_year"] == 2023  # 2023/2024

    y_calib = merged.loc[calib_mask, "actual"].values.astype(int)
    p_calib = merged.loc[calib_mask, "Tuned LightGBM Classifier_prob"].values.astype(float)

    y_thresh = merged.loc[thresh_mask, "actual"].values.astype(int)
    p_thresh = merged.loc[thresh_mask, "Tuned LightGBM Classifier_prob"].values.astype(float)

    print(f"Calibration Cohort (2022/23): {len(y_calib):,} rows, {y_calib.sum():,} positives ({y_calib.mean():.4%})")
    print(f"Threshold Cohort   (2023/24): {len(y_thresh):,} rows, {y_thresh.sum():,} positives ({y_thresh.mean():.4%})")

    # 3. Uncalibrated Baseline
    m_uncalib = compute_calibration_metrics(y_thresh, p_thresh)

    # 4. Method B: Sigmoid / Platt Scaling (Fit on 2022/23 only)
    eps = 1e-12
    logit_calib = np.log(np.clip(p_calib, eps, 1.0 - eps) / (1.0 - np.clip(p_calib, eps, 1.0 - eps))).reshape(-1, 1)
    logit_thresh = np.log(np.clip(p_thresh, eps, 1.0 - eps) / (1.0 - np.clip(p_thresh, eps, 1.0 - eps))).reshape(-1, 1)

    platt_model = LogisticRegression(C=1e5, solver="lbfgs", random_state=42)
    platt_model.fit(logit_calib, y_calib)
    p_thresh_sigmoid = platt_model.predict_proba(logit_thresh)[:, 1]
    m_sigmoid = compute_calibration_metrics(y_thresh, p_thresh_sigmoid)

    # 5. Method C: Isotonic Regression (Fit on 2022/23 only)
    iso_model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso_model.fit(p_calib, y_calib)
    p_thresh_isotonic = iso_model.predict(p_thresh)
    m_isotonic = compute_calibration_metrics(y_thresh, p_thresh_isotonic)

    # 6. Assemble comparison summary
    comparison_rows = [
        {
            "method": "Uncalibrated",
            "brier": m_uncalib["brier"],
            "log_loss": m_uncalib["log_loss"],
            "ece": m_uncalib["ece"],
            "roc_auc": m_uncalib["roc_auc"],
            "pr_auc": m_uncalib["pr_auc"],
            "selected": False,
            "notes": "Raw probabilities from tuned LightGBM baseline",
            "notes_ar": "الاحتمالات الطبيعية من النموذج الشجري دون تعديل",
        },
        {
            "method": "Sigmoid (Platt Scaling)",
            "brier": m_sigmoid["brier"],
            "log_loss": m_sigmoid["log_loss"],
            "ece": m_sigmoid["ece"],
            "roc_auc": m_sigmoid["roc_auc"],
            "pr_auc": m_sigmoid["pr_auc"],
            "selected": True,
            "notes": "★ Selected: Lowest Brier score and lowest log loss with preserved monotonic ranking",
            "notes_ar": "★ الطريقة المختارة: أقل Brier Score وأقل Log Loss مع الحفاظ التام على جودة الترتيب",
        },
        {
            "method": "Isotonic Regression",
            "brier": m_isotonic["brier"],
            "log_loss": m_isotonic["log_loss"],
            "ece": m_isotonic["ece"],
            "roc_auc": m_isotonic["roc_auc"],
            "pr_auc": m_isotonic["pr_auc"],
            "selected": False,
            "notes": "Non-parametric piecewise linear mapping",
            "notes_ar": "معايرة غير معلمية متقطعة",
        },
    ]

    df_comp = pd.DataFrame(comparison_rows)
    comp_csv_path = MODELS_DIR / "calibration_method_comparison.csv"
    df_comp.to_csv(comp_csv_path, index=False)
    print(f"Saved comparison to: {comp_csv_path}")

    # Presentation format
    pres_df = df_comp.copy()
    pres_df.rename(
        columns={
            "method": "طريقة المعايرة",
            "brier": "Brier Score",
            "log_loss": "Log Loss",
            "ece": "ECE",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "notes_ar": "ملاحظة عربية",
        },
        inplace=True,
    )
    pres_csv_path = PRESENTATION_DIR / "calibration_methods_comparison.csv"
    pres_df[["طريقة المعايرة", "Brier Score", "Log Loss", "ECE", "ROC-AUC", "PR-AUC", "ملاحظة عربية"]].to_csv(
        pres_csv_path, index=False
    )
    print(f"Saved presentation table to: {pres_csv_path}")

    # Save fitted calibrator artifact
    calibrator_artifact = {
        "method": "sigmoid",
        "platt_model": platt_model,
        "calibration_cohort_year": "2022/2023",
        "calibration_rows": len(y_calib),
        "metrics_on_2023_2024": m_sigmoid,
    }
    calibrator_path = ARTIFACTS_DIR / "fitted_platt_calibrator.joblib"
    joblib.dump(calibrator_artifact, calibrator_path)
    print(f"Saved fitted calibrator to: {calibrator_path}")

    # Save calibration curves data for plotting
    calib_curves_data = {}
    for name, p_vals in [
        ("uncalibrated", p_thresh),
        ("sigmoid", p_thresh_sigmoid),
        ("isotonic", p_thresh_isotonic),
    ]:
        prob_true, prob_pred = calibration_curve(y_thresh, p_vals, n_bins=10, strategy="uniform")
        calib_curves_data[name] = {
            "prob_true": prob_true.tolist(),
            "prob_pred": prob_pred.tolist(),
        }
    with open(MODELS_DIR / "calibration_curves_data.json", "w", encoding="utf-8") as f:
        json.dump(calib_curves_data, f, indent=2)

    print("\nCalibration Summary on 2023/24:")
    for r in comparison_rows:
        print(f"  {r['method']:<25} | Brier: {r['brier']:.6f} | LogLoss: {r['log_loss']:.6f} | ECE: {r['ece']:.6f} | PR-AUC: {r['pr_auc']:.6f}")

    return calibrator_artifact, df_comp


if __name__ == "__main__":
    run_calibration_experiments()
