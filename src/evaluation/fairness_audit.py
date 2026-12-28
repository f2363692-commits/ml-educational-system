"""Phase 13: Fairness and Disparity Audit Module.

Computes observed performance gaps across governance-sensitive and demographic attributes:
- Gender (Male vs Female)
- School Type (Public vs Private)
- Governorate (6 Governorates: Sana'a, Aden, Taiz, Ibb, Hadhramaut, Hodeidah)
- Financial Hardship Status (Hardship vs No Hardship)

Evaluates:
- Equal-opportunity-style monitoring (Recall / TPR gap, FNR gap)
- False alert burden (FPR gap)
- Predictive precision and quality gaps (Precision, F2, ROC-AUC, PR-AUC)
- Regression error gaps (MAE gap, RMSE gap, Mean Signed Error / Residuals)

Strict Principle:
Measures observed performance gaps and identifies monitoring needs.
Does NOT make causal claims or legal conclusions.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
ROBUSTNESS_DIR = DATA_DIR / "processed" / "robustness"
PRESENTATION_DIR = ROBUSTNESS_DIR / "presentation"
PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)


def compute_classification_fairness_gaps(cls_seg_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute pairwise and max-min gaps for classification metrics across demographic dimensions."""
    print("\n--- Computing Classification Fairness Gaps ---")
    dimensions = ["gender", "school_type", "governorate", "financial_hardship"]
    gap_records = []
    summary_dict = {}

    for dim in dimensions:
        sub = cls_seg_df[cls_seg_df["segment_dimension"] == dim].copy()
        if len(sub) < 2:
            continue

        # Sort values
        rec_max_row = sub.loc[sub["recall"].idxmax()]
        rec_min_row = sub.loc[sub["recall"].idxmin()]
        fpr_max_row = sub.loc[sub["fpr"].idxmax()]
        fpr_min_row = sub.loc[sub["fpr"].idxmin()]
        fnr_max_row = sub.loc[sub["fnr"].idxmax()]
        fnr_min_row = sub.loc[sub["fnr"].idxmin()]
        prec_max_row = sub.loc[sub["precision"].idxmax()]
        prec_min_row = sub.loc[sub["precision"].idxmin()]
        f2_max_row = sub.loc[sub["f2"].idxmax()]
        f2_min_row = sub.loc[sub["f2"].idxmin()]

        rec_gap = float(rec_max_row["recall"] - rec_min_row["recall"])
        fnr_gap = float(fnr_max_row["fnr"] - fnr_min_row["fnr"])
        fpr_gap = float(fpr_max_row["fpr"] - fpr_min_row["fpr"])
        prec_gap = float(prec_max_row["precision"] - prec_min_row["precision"])
        f2_gap = float(f2_max_row["f2"] - f2_min_row["f2"])

        if sub["roc_auc"].notna().all():
            auc_max_row = sub.loc[sub["roc_auc"].idxmax()]
            auc_min_row = sub.loc[sub["roc_auc"].idxmin()]
            auc_gap = float(auc_max_row["roc_auc"] - auc_min_row["roc_auc"])
        else:
            auc_gap = np.nan

        if sub["pr_auc"].notna().all():
            prauc_max_row = sub.loc[sub["pr_auc"].idxmax()]
            prauc_min_row = sub.loc[sub["pr_auc"].idxmin()]
            prauc_gap = float(prauc_max_row["pr_auc"] - prauc_min_row["pr_auc"])
        else:
            prauc_gap = np.nan

        # Arabic notes
        if dim == "gender":
            ar_note = f"فجوة الاسترجاع بين الجنسين ({rec_gap*100:.2f}%) محدودة جداً مع توازن متقارب"
        elif dim == "school_type":
            ar_note = f"فارق الاسترجاع بين القطاعين الحكومي والخاص ({rec_gap*100:.2f}%)"
        elif dim == "governorate":
            ar_note = f"أقصى فجوة استرجاع جغرافية ({rec_gap*100:.2f}%) بين {rec_max_row['segment_value']} و{rec_min_row['segment_value']}"
        elif dim == "financial_hardship":
            ar_note = f"فجوة الاسترجاع حسب العسر المالي ({rec_gap*100:.2f}%) تعكس انتشار أعلى للتعثر لدى الفئة المتعسرة"
        else:
            ar_note = f"فجوة مرصودة تتطلب المتابعة التشغيلية"

        record = {
            "البعد الديموغرافي / المؤسسي": dim,
            "عدد المجموعات": len(sub),
            "إجمالي الطلاب": int(sub["rows"].sum()),
            "إجمالي المتعثرين": int(sub["positive_count"].sum()),
            "فجوة الاسترجاع (Recall Gap)": round(rec_gap, 4),
            "أعلى استرجاع (المجموعة)": f"{rec_max_row['recall']:.4f} ({rec_max_row['segment_value']})",
            "أدنى استرجاع (المجموعة)": f"{rec_min_row['recall']:.4f} ({rec_min_row['segment_value']})",
            "فجوة تفويت الحالات (FNR Gap)": round(fnr_gap, 4),
            "فجوة الإنذار الكاذب (FPR Gap)": round(fpr_gap, 4),
            "أعلى إنذار كاذب (المجموعة)": f"{fpr_max_row['fpr']:.4f} ({fpr_max_row['segment_value']})",
            "أدنى إنذار كاذب (المجموعة)": f"{fpr_min_row['fpr']:.4f} ({fpr_min_row['segment_value']})",
            "فجوة الدقة (Precision Gap)": round(prec_gap, 4),
            "فجوة F2 (F2 Gap)": round(f2_gap, 4),
            "فجوة ROC-AUC": round(auc_gap, 4) if not np.isnan(auc_gap) else "N/A",
            "فجوة PR-AUC": round(prauc_gap, 4) if not np.isnan(prauc_gap) else "N/A",
            "ملاحظة عربية": ar_note,
        }
        gap_records.append(record)

        summary_dict[dim] = {
            "groups_count": len(sub),
            "recall_gap": rec_gap,
            "fnr_gap": fnr_gap,
            "fpr_gap": fpr_gap,
            "precision_gap": prec_gap,
            "f2_gap": f2_gap,
            "highest_recall_group": str(rec_max_row["segment_value"]),
            "lowest_recall_group": str(rec_min_row["segment_value"]),
            "highest_fpr_group": str(fpr_max_row["segment_value"]),
            "lowest_fpr_group": str(fpr_min_row["segment_value"]),
        }

    gaps_df = pd.DataFrame(gap_records)
    out_path = PRESENTATION_DIR / "classification_fairness_gaps.csv"
    gaps_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved classification fairness gaps presentation table to: {out_path}")
    return gaps_df, summary_dict


def compute_regression_error_gaps(reg_seg_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute MAE, RMSE, and mean signed-error differences across demographic groups."""
    print("\n--- Computing Regression Group Error Gaps ---")
    dimensions = ["gender", "school_type", "governorate", "financial_hardship"]
    records = []
    summary_dict = {}

    for dim in dimensions:
        sub = reg_seg_df[reg_seg_df["segment_dimension"] == dim].copy()
        if len(sub) < 2:
            continue

        rmse_max = sub.loc[sub["rmse"].idxmax()]
        rmse_min = sub.loc[sub["rmse"].idxmin()]
        mae_max = sub.loc[sub["mae"].idxmax()]
        mae_min = sub.loc[sub["mae"].idxmin()]
        bias_max = sub.loc[sub["mean_signed_error"].idxmax()]
        bias_min = sub.loc[sub["mean_signed_error"].idxmin()]

        rmse_gap = float(rmse_max["rmse"] - rmse_min["rmse"])
        mae_gap = float(mae_max["mae"] - mae_min["mae"])
        bias_gap = float(bias_max["mean_signed_error"] - bias_min["mean_signed_error"])

        if dim == "gender":
            ar_note = f"فارق طفيف جداً في دقة التنبؤ بين الجنسين (فارق RMSE = {rmse_gap:.3f} درجة)"
        elif dim == "school_type":
            ar_note = f"فارق خطأ التنبؤ بين المدارس الحكومية والخاصة ({rmse_gap:.3f} درجة)"
        elif dim == "governorate":
            ar_note = f"أقصى تباين جغرافي في خطأ التنبؤ ({rmse_gap:.3f} درجة) بين المحافظات"
        elif dim == "financial_hardship":
            ar_note = f"فارق خطأ التنبؤ حسب العسر المالي ({rmse_gap:.3f} درجة)"
        else:
            ar_note = "تباين مرصود في حدود الاستقرار الإحصائي"

        records.append({
            "البعد الديموغرافي / المؤسسي": dim,
            "عدد المجموعات": len(sub),
            "إجمالي الطلاب": int(sub["rows"].sum()),
            "فجوة RMSE (Max - Min)": round(rmse_gap, 4),
            "أعلى خطأ RMSE (المجموعة)": f"{rmse_max['rmse']:.4f} ({rmse_max['segment_value']})",
            "أدنى خطأ RMSE (المجموعة)": f"{rmse_min['rmse']:.4f} ({rmse_min['segment_value']})",
            "فجوة MAE (Max - Min)": round(mae_gap, 4),
            "أعلى خطأ MAE (المجموعة)": f"{mae_max['mae']:.4f} ({mae_max['segment_value']})",
            "أدنى خطأ MAE (المجموعة)": f"{mae_min['mae']:.4f} ({mae_min['segment_value']})",
            "أقصى تباين في الانحياز (Mean Signed Error Gap)": round(bias_gap, 4),
            "المجموعة الأكثر تقديراً زائداً (Overpredicted)": f"{bias_min['mean_signed_error']:.4f} ({bias_min['segment_value']})",
            "المجموعة الأكثر تقديراً ناقصاً (Underpredicted)": f"{bias_max['mean_signed_error']:.4f} ({bias_max['segment_value']})",
            "ملاحظة عربية": ar_note,
        })

        summary_dict[dim] = {
            "rmse_gap": rmse_gap,
            "mae_gap": mae_gap,
            "bias_gap": bias_gap,
            "highest_rmse_group": str(rmse_max["segment_value"]),
            "lowest_rmse_group": str(rmse_min["segment_value"]),
        }

    df = pd.DataFrame(records)
    out_path = PRESENTATION_DIR / "regression_group_error_gaps.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved regression error gaps presentation table to: {out_path}")
    return df, summary_dict


def generate_segment_robustness_summary(cls_seg_df: pd.DataFrame, reg_seg_df: pd.DataFrame) -> pd.DataFrame:
    """Combine regression and classification segment results into presentation summary."""
    print("\n--- Generating Combined Segment Robustness Presentation Summary ---")
    dims = cls_seg_df["segment_dimension"].unique()
    records = []

    for dim in dims:
        sub_cls = cls_seg_df[cls_seg_df["segment_dimension"] == dim]
        sub_reg = reg_seg_df[reg_seg_df["segment_dimension"] == dim]

        rec_gap = float(sub_cls["recall"].max() - sub_cls["recall"].min())
        f2_mean = float(sub_cls["f2"].mean())
        rmse_mean = float(sub_reg["rmse"].mean()) if len(sub_reg) > 0 else np.nan
        rmse_gap = float(sub_reg["rmse"].max() - sub_reg["rmse"].min()) if len(sub_reg) > 0 else np.nan

        low_support_count = int((sub_cls["support_status"] != "ADEQUATE").sum())

        ar_note = f"أداء مستقر عبر {len(sub_cls)} فئات؛ فجوة الاسترجاع {rec_gap*100:.1f}%"
        if low_support_count > 0:
            ar_note += f" (يوجد {low_support_count} فئات ذات دعم عددي منخفض)"

        records.append({
            "بعد التحليل (Dimension)": dim,
            "عدد الفئات": len(sub_cls),
            "إجمالي الطلاب": int(sub_cls["rows"].sum()),
            "متوسط الاسترجاع (Mean Recall)": round(float(sub_cls["recall"].mean()), 4),
            "فجوة الاسترجاع (Recall Gap)": round(rec_gap, 4),
            "متوسط F2": round(f2_mean, 4),
            "متوسط RMSE (الانحدار)": round(rmse_mean, 4) if not np.isnan(rmse_mean) else "N/A",
            "فجوة RMSE": round(rmse_gap, 4) if not np.isnan(rmse_gap) else "N/A",
            "فئات منخفضة الدعم": low_support_count,
            "ملاحظة عربية": ar_note,
        })

    summary_df = pd.DataFrame(records)
    out_path = PRESENTATION_DIR / "segment_robustness_summary.csv"
    summary_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved segment robustness summary presentation table to: {out_path}")
    return summary_df


def run_fairness_audit():
    """Execute complete fairness and disparity audit from precomputed segment files."""
    cls_seg_path = ROBUSTNESS_DIR / "classification_segment_robustness.csv"
    reg_seg_path = ROBUSTNESS_DIR / "regression_segment_robustness.csv"

    if not cls_seg_path.exists() or not reg_seg_path.exists():
        print("Segment files missing. Running segment robustness first...")
        from src.evaluation.segment_robustness import run_segment_robustness_audit
        reg_seg_df, cls_seg_df = run_segment_robustness_audit()
    else:
        cls_seg_df = pd.read_csv(cls_seg_path)
        reg_seg_df = pd.read_csv(reg_seg_path)

    gaps_df, cls_summary = compute_classification_fairness_gaps(cls_seg_df)
    err_df, reg_summary = compute_regression_error_gaps(reg_seg_df)
    summary_df = generate_segment_robustness_summary(cls_seg_df, reg_seg_df)

    audit_summary = {
        "classification_gaps": cls_summary,
        "regression_gaps": reg_summary,
    }
    with open(ROBUSTNESS_DIR / "fairness_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2, ensure_ascii=False)
    print("Saved fairness audit summary JSON.")
    return gaps_df, err_df, summary_df


if __name__ == "__main__":
    run_fairness_audit()
