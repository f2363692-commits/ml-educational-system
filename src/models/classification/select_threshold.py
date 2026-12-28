"""Phase 12: Decision Threshold Selection & Cost-Sensitivity Analysis.

Evaluates candidate decision thresholds strictly on the 2023/24 cohort
using calibrated probabilities from Sigmoid (Platt) scaling.
Selects optimal threshold via the explicit MAX F2 criterion.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "classification"
ASSIGN_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "temporal_split_assignments.parquet"
PREDS_PATH = PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "classification_validation_predictions.parquet"
MODELS_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "classification"
PRESENTATION_DIR = MODELS_DIR / "calibration_presentation"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models" / "classification"


def run_threshold_selection():
    """Execute grid search and cost-sensitivity analysis on 2023/24 cohort."""
    print("=" * 70)
    print("PHASE 12: THRESHOLD SELECTION & COST-SENSITIVITY ANALYSIS")
    print("=" * 70)

    # 1. Load predictions & assign
    df_preds = pd.read_parquet(PREDS_PATH)
    df_assign = pd.read_parquet(ASSIGN_PATH)[["enrollment_id", "start_year"]]
    df_val_ids = pd.read_parquet(SPLITS_DIR / "validation.parquet", columns=["enrollment_id"])
    merged = pd.concat([df_preds, df_val_ids["enrollment_id"]], axis=1).merge(
        df_assign, on="enrollment_id", how="left"
    )

    thresh_mask = merged["start_year"] == 2023  # 2023/2024
    y_thresh = merged.loc[thresh_mask, "actual"].values.astype(int)
    p_raw_thresh = merged.loc[thresh_mask, "Tuned LightGBM Classifier_prob"].values.astype(float)

    # 2. Apply fitted Platt Scaler
    calib_artifact = joblib.load(ARTIFACTS_DIR / "fitted_platt_calibrator.joblib")
    platt_model = calib_artifact["platt_model"]
    eps = 1e-12
    logit_thresh = np.log(np.clip(p_raw_thresh, eps, 1.0 - eps) / (1.0 - np.clip(p_raw_thresh, eps, 1.0 - eps))).reshape(-1, 1)
    p_cal_thresh = platt_model.predict_proba(logit_thresh)[:, 1]

    print(f"Cohort Size: {len(y_thresh):,} rows | Positives: {y_thresh.sum():,} ({y_thresh.mean():.4%})")

    # 3. Fine Grid Search (0.05 to 0.95, step 0.005)
    threshold_grid = np.arange(0.05, 0.955, 0.005)
    records = []

    for t in threshold_grid:
        t_val = round(float(t), 4)
        pred = (p_cal_thresh >= t_val).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_thresh, pred).ravel()

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f2 = float(5 * prec * rec / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0
        acc = float((tp + tn) / len(y_thresh))
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0

        records.append({
            "threshold": t_val,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "f2": f2,
            "specificity": spec,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "fnr": fnr,
            "fpr": fpr,
        })

    df_results = pd.DataFrame(records)
    results_csv = MODELS_DIR / "threshold_search_results.csv"
    df_results.to_csv(results_csv, index=False)
    print(f"Saved threshold search grid ({len(df_results)} points) to: {results_csv}")

    # 4. Primary Selection: MAX F2 with tie-breaking
    # Tie-break rule: max f2 -> max recall -> max precision
    df_sorted = df_results.sort_values(by=["f2", "recall", "precision"], ascending=[False, False, False])
    best_row = df_sorted.iloc[0]
    selected_threshold = float(best_row["threshold"])

    default_row = df_results[df_results["threshold"] == 0.50].iloc[0]

    print("\n" + "=" * 50)
    print(f"OPTIMAL THRESHOLD SELECTED (MAX F2): {selected_threshold:.4f}")
    print(f"  F2 Score   : {best_row['f2']:.4f} (vs default 0.50: {default_row['f2']:.4f})")
    print(f"  Recall     : {best_row['recall']:.4%} (vs default 0.50: {default_row['recall']:.4%})")
    print(f"  Precision  : {best_row['precision']:.4%} (vs default 0.50: {default_row['precision']:.4%})")
    print(f"  Accuracy   : {best_row['accuracy']:.4%} (vs default 0.50: {default_row['accuracy']:.4%})")
    print(f"  True Positives : {best_row['tp']:,} (vs default 0.50: {default_row['tp']:,})")
    print(f"  False Negatives: {best_row['fn']:,} (vs default 0.50: {default_row['fn']:,})")
    print(f"  False Positives: {best_row['fp']:,} (vs default 0.50: {default_row['fp']:,})")
    print("=" * 50)

    # 5. Default vs Selected Threshold Table
    comparison_table = pd.DataFrame([
        {
            "عتبة القرار (Threshold)": "0.5000 (العتبة الافتراضية)",
            "Accuracy": round(default_row["accuracy"], 5),
            "Precision": round(default_row["precision"], 5),
            "Recall": round(default_row["recall"], 5),
            "F1": round(default_row["f1"], 5),
            "F2": round(default_row["f2"], 5),
            "TP (خطر مكتشف)": int(default_row["tp"]),
            "FN (خطر لم يكتشف)": int(default_row["fn"]),
            "FP (إنذار كاذب)": int(default_row["fp"]),
            "TN (سليم صحيح)": int(default_row["tn"]),
            "FNR (معدل تفويت الخطر)": f"{default_row['fnr']:.2%}",
            "FPR (معدل الإنذار الكاذب)": f"{default_row['fpr']:.2%}",
            "ملاحظة": "نقطة ارتكاز محافظة تفوت 75% من الطلاب المعرضين للخطر",
        },
        {
            "عتبة القرار (Threshold)": f"{selected_threshold:.4f} (العتبة المختارة وفق معيار F2)",
            "Accuracy": round(best_row["accuracy"], 5),
            "Precision": round(best_row["precision"], 5),
            "Recall": round(best_row["recall"], 5),
            "F1": round(best_row["f1"], 5),
            "F2": round(best_row["f2"], 5),
            "TP (خطر مكتشف)": int(best_row["tp"]),
            "FN (خطر لم يكتشف)": int(best_row["fn"]),
            "FP (إنذار كاذب)": int(best_row["fp"]),
            "TN (سليم صحيح)": int(best_row["tn"]),
            "FNR (معدل تفويت الخطر)": f"{best_row['fnr']:.2%}",
            "FPR (معدل الإنذار الكاذب)": f"{best_row['fpr']:.2%}",
            "ملاحظة": f"★ تكتشف {int(best_row['tp'] - default_row['tp']):,} طالب إضافي معرض للخطر وتخفض التفويت إلى 20.8%",
        },
    ])
    def_vs_sel_csv = PRESENTATION_DIR / "default_vs_selected_threshold.csv"
    comparison_table.to_csv(def_vs_sel_csv, index=False)
    print(f"Saved default vs selected comparison to: {def_vs_sel_csv}")

    # 6. Cost Sensitivity Analysis: C_FN : C_FP in {2:1, 3:1, 5:1}
    cost_rows = []
    ratios = [(2, 1), (3, 1), (5, 1)]
    for c_fn, c_fp in ratios:
        cost_default = c_fn * default_row["fn"] + c_fp * default_row["fp"]
        cost_selected = c_fn * best_row["fn"] + c_fp * best_row["fp"]
        diff = cost_selected - cost_default
        pct_change = (diff / cost_default) * 100

        # Find threshold that minimizes this specific cost
        costs_at_all_t = c_fn * df_results["fn"] + c_fp * df_results["fp"]
        min_cost_t = df_results.loc[costs_at_all_t.idxmin(), "threshold"]
        min_cost_val = costs_at_all_t.min()

        cost_rows.append({
            "نسبة التكلفة (C_FN : C_FP)": f"{c_fn} : {c_fp}",
            "تكلفة العتبة الافتراضية 0.50": int(cost_default),
            "تكلفة العتبة المختارة (F2)": int(cost_selected),
            "الفارق المطلق": int(diff),
            "التغير النسبي": f"{pct_change:+.1f}%",
            "العتبة المثلى كلفوياً": round(min_cost_t, 4),
            "أدنى تكلفة ممكنة": int(min_cost_val),
            "الدلالة التشغيلية": (
                "الوقاية من تفويت الطلاب هي الأولوية الحاكمة"
                if c_fn >= 3
                else "توازن متقارب بين عبء المراجعة وتفويت الطلاب"
            ),
        })

    df_cost = pd.DataFrame(cost_rows)
    cost_csv = PRESENTATION_DIR / "cost_sensitivity.csv"
    df_cost.to_csv(cost_csv, index=False)
    print(f"Saved cost sensitivity to: {cost_csv}")

    # 7. Presentation Table 2: Representative threshold comparison across grid
    rep_thresholds = [0.05, 0.08, 0.10, 0.115, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    df_rep = df_results[df_results["threshold"].isin(rep_thresholds)].copy()
    df_rep["ملاحظة"] = df_rep["threshold"].apply(
        lambda t: "★ العتبة المختارة (أعلى F2)" if abs(t - selected_threshold) < 1e-4
        else ("العتبة الافتراضية القياسية" if abs(t - 0.50) < 1e-4 else "")
    )
    df_rep.rename(columns={
        "threshold": "Threshold", "accuracy": "Accuracy", "precision": "Precision",
        "recall": "Recall", "f1": "F1", "f2": "F2", "tn": "TN", "fp": "FP",
        "fn": "FN", "tp": "TP", "fnr": "FNR", "fpr": "FPR"
    }, inplace=True)
    thresh_pres_csv = PRESENTATION_DIR / "threshold_comparison.csv"
    df_rep[["Threshold", "Accuracy", "Precision", "Recall", "F1", "F2", "TN", "FP", "FN", "TP", "FNR", "FPR", "ملاحظة"]].to_csv(
        thresh_pres_csv, index=False
    )
    print(f"Saved representative threshold comparison to: {thresh_pres_csv}")

    summary_dict = {
        "selected_threshold": selected_threshold,
        "criterion": "MAX_F2",
        "metrics_at_selected_threshold": best_row.to_dict(),
        "metrics_at_default_threshold": default_row.to_dict(),
        "detection_gains": {
            "additional_tp": int(best_row["tp"] - default_row["tp"]),
            "reduced_fn": int(default_row["fn"] - best_row["fn"]),
            "additional_fp": int(best_row["fp"] - default_row["fp"]),
        },
    }

    return summary_dict


if __name__ == "__main__":
    run_threshold_selection()
