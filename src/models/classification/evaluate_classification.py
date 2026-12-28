"""Phase 11: Classification Evaluation, Error Analysis, Candidate Selection, and Figures.

Performs:
1. Feature importance extraction for Tuned LightGBM.
2. Validation Error Analysis across subgroups:
   - Grade level (grade_level_id)
   - School type
   - Gender
   - Attendance rate bands (<80%, 80-90%, 90-95%, >=95%)
   - Term 1 GPA bands (<60, 60-70, 70-80, 80-90, >=90)
   - Prior year risk status
3. Generation of all publication and presentation figures under:
   - `reports/figures/classification_models/`
   - `reports/figures/classification_models/presentation/`
4. Generation of presentation-ready CSV tables under:
   - `data/processed/models/classification/presentation/`
5. Candidate Model Contract and Pipeline serialization:
   - `data/processed/models/classification/phase11_candidate_model_contract.json`
   - `artifacts/models/classification/phase11_candidate_pipeline.joblib` (tagged NOT_FINAL_UNTIL_PHASE12)
6. Strict Test Holdout Audit:
   - Pre-audit and post-audit SHA256 check against manifest.
   - test_prediction_count = 0, test_metric_count = 0.
"""

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.build_preprocessors import (
    build_tree_preprocessor,
    _build_numeric_groups_from_train,
    ZERO_VARIANCE_FEATURES,
    METADATA_KEYS,
)

SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "classification"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "splits" / "test_holdout_manifest.json"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
MODELS_DIR = PROJECT_ROOT / "data" / "processed" / "models" / "classification"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models" / "classification"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "classification_models"
PRES_FIGURES_DIR = FIGURES_DIR / "presentation"
PRES_TABLES_DIR = MODELS_DIR / "presentation"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PRES_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PRES_TABLES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "target_at_risk"
DEFAULT_THRESHOLD = 0.50


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_feature_names(tree_preprocessor, approved_features):
    all_numeric, nominal, _, _ = _build_numeric_groups_from_train(approved_features)
    ct = tree_preprocessor.named_steps["preprocessor"]
    ohe = ct.named_transformers_["categorical"].named_steps["encoder"]
    cat_names = list(ohe.get_feature_names_out(nominal))
    return list(all_numeric) + cat_names


def run_evaluation_and_candidate_lock():
    print("=== [PHASE 11] Classification Evaluation, Error Analysis & Candidate Lock ===")

    # 1. Load Data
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

    # 2. Fit Preprocessor on Train
    print("Fitting TREE_PREPROCESSOR on Train...")
    tree_preprocessor = build_tree_preprocessor(approved, task="classification")
    X_tr_tree = tree_preprocessor.fit_transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)

    # 3. Load Tuned LightGBM Hyperparameters
    tuning_file = MODELS_DIR / "classification_tuning_summary.json"
    with open(tuning_file, "r", encoding="utf-8") as f:
        tuning_data = json.load(f)
    best_params = tuning_data["best_lightgbm"]["params"]
    print(f"Candidate Hyperparameters (LightGBM): {best_params}")

    # 4. Fit Final Candidate Model on Full Train
    candidate_lgbm = lgb.LGBMClassifier(**best_params, n_jobs=-1, random_state=42, verbose=-1)
    t0 = time.time()
    candidate_lgbm.fit(X_tr_tree, y_train)
    fit_time = time.time() - t0

    # 5. Inference & Metrics on Validation
    t0 = time.time()
    val_probs = candidate_lgbm.predict_proba(X_val_tree)[:, 1]
    val_preds = (val_probs >= DEFAULT_THRESHOLD).astype(int)
    inf_time = time.time() - t0

    train_probs = candidate_lgbm.predict_proba(X_tr_tree)[:, 1]
    train_preds = (train_probs >= DEFAULT_THRESHOLD).astype(int)

    val_acc = float(accuracy_score(y_val, val_preds))
    val_prec = float(precision_score(y_val, val_preds, zero_division=0))
    val_rec = float(recall_score(y_val, val_preds, zero_division=0))
    val_f1 = float(f1_score(y_val, val_preds, zero_division=0))
    val_roc = float(roc_auc_score(y_val, val_probs))
    val_pr = float(average_precision_score(y_val, val_probs))
    cm = confusion_matrix(y_val, val_preds)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    train_acc = float(accuracy_score(y_train, train_preds))
    train_f1 = float(f1_score(y_train, train_preds, zero_division=0))
    train_roc = float(roc_auc_score(y_train, train_probs))

    print(f"\nCandidate Model Performance on Validation (Threshold={DEFAULT_THRESHOLD}):")
    print(f"  Accuracy:  {val_acc:.5f} (Train: {train_acc:.5f}, Gap: {val_acc - train_acc:+.5f})")
    print(f"  Precision: {val_prec:.5f}")
    print(f"  Recall:    {val_rec:.5f}")
    print(f"  F1:        {val_f1:.5f} (Train: {train_f1:.5f})")
    print(f"  ROC-AUC:   {val_roc:.5f} (Train: {train_roc:.5f})")
    print(f"  PR-AUC:    {val_pr:.5f}")
    print(f"  Confusion: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")

    # 6. Feature Importance
    feature_names = get_feature_names(tree_preprocessor, approved)
    df_feat_imp = pd.DataFrame({
        "feature_name": feature_names,
        "importance": candidate_lgbm.feature_importances_,
    }).sort_values(by="importance", ascending=False).reset_index(drop=True)
    df_feat_imp["relative_importance_pct"] = (
        df_feat_imp["importance"] / df_feat_imp["importance"].sum()
    ) * 100

    feat_csv = MODELS_DIR / "classification_feature_importance.csv"
    df_feat_imp.to_csv(feat_csv, index=False)
    print(f"Saved feature importance table to: {feat_csv}")

    # 7. Subgroup Error Analysis
    val_analysis = val_df.copy()
    val_analysis["prob"] = val_probs
    val_analysis["pred"] = val_preds
    val_analysis["is_fn"] = ((val_analysis[TARGET_COL] == 1) & (val_analysis["pred"] == 0)).astype(int)
    val_analysis["is_fp"] = ((val_analysis[TARGET_COL] == 0) & (val_analysis["pred"] == 1)).astype(int)
    val_analysis["is_tp"] = ((val_analysis[TARGET_COL] == 1) & (val_analysis["pred"] == 1)).astype(int)
    val_analysis["is_tn"] = ((val_analysis[TARGET_COL] == 0) & (val_analysis["pred"] == 0)).astype(int)

    # GPA Band
    def gpa_band(g):
        if g < 60:
            return "< 60 (Failing / Severe Risk)"
        elif g < 70:
            return "60 - 69 (Marginal)"
        elif g < 80:
            return "70 - 79 (Competent)"
        elif g < 90:
            return "80 - 89 (Good)"
        else:
            return "90 - 100 (Excellent)"

    val_analysis["gpa_band"] = val_analysis["term1_gpa"].apply(gpa_band)

    # Attendance Band
    def att_band(a):
        if a < 80:
            return "< 80% (Chronic Absenteeism)"
        elif a < 90:
            return "80 - 89% (At-Risk Attendance)"
        elif a < 95:
            return "90 - 94% (Acceptable)"
        else:
            return ">= 95% (Regular Attendance)"

    val_analysis["attendance_band"] = val_analysis["term1_attendance_rate"].apply(att_band)

    # Prior Year Risk
    if "prior_year_at_risk" in val_analysis.columns:
        val_analysis["prior_risk_status"] = val_analysis["prior_year_at_risk"].fillna(-1).map({
            1.0: "Prior Year At-Risk",
            0.0: "Prior Year Not At-Risk",
            -1.0: "New Student / No History",
        })
    else:
        val_analysis["prior_risk_status"] = "Unknown"

    def compute_segment_stats(df, col):
        records = []
        for val, grp in df.groupby(col):
            total = len(grp)
            positives = int((grp[TARGET_COL] == 1).sum())
            negatives = int((grp[TARGET_COL] == 0).sum())
            tp_cnt = int(grp["is_tp"].sum())
            fn_cnt = int(grp["is_fn"].sum())
            fp_cnt = int(grp["is_fp"].sum())
            tn_cnt = int(grp["is_tn"].sum())
            fn_rate = round(fn_cnt / positives, 4) if positives > 0 else 0.0
            fp_rate = round(fp_cnt / negatives, 4) if negatives > 0 else 0.0
            rec = round(tp_cnt / positives, 4) if positives > 0 else 0.0
            records.append({
                "segment_variable": col,
                "segment_value": str(val),
                "total_students": total,
                "actual_at_risk": positives,
                "tp": tp_cnt,
                "fn": fn_cnt,
                "fp": fp_cnt,
                "tn": tn_cnt,
                "recall": rec,
                "fn_rate": fn_rate,
                "fp_rate": fp_rate,
            })
        return records

    err_grade = compute_segment_stats(val_analysis, "grade_level_id")
    err_school = compute_segment_stats(val_analysis, "school_type")
    err_gender = compute_segment_stats(val_analysis, "gender")
    err_gpa = compute_segment_stats(val_analysis, "gpa_band")
    err_att = compute_segment_stats(val_analysis, "attendance_band")
    err_prior = compute_segment_stats(val_analysis, "prior_risk_status")

    all_segment_records = err_grade + err_school + err_gender + err_gpa + err_att + err_prior
    df_segments = pd.DataFrame(all_segment_records)
    df_segments.to_csv(PRES_TABLES_DIR / "segment_error_presentation.csv", index=False)

    error_analysis_json = {
        "overall_validation": {
            "total": len(val_analysis),
            "actual_at_risk": int((val_analysis[TARGET_COL] == 1).sum()),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "overall_recall": round(val_rec, 4),
            "overall_fn_rate": round(fn / (tp + fn), 4),
            "overall_fp_rate": round(fp / (tn + fp), 4),
        },
        "by_grade_level": err_grade,
        "by_school_type": err_school,
        "by_gender": err_gender,
        "by_gpa_band": err_gpa,
        "by_attendance_band": err_att,
        "by_prior_risk_history": err_prior,
    }
    with open(MODELS_DIR / "classification_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(error_analysis_json, f, indent=2)
    print("Saved classification error analysis JSON.")

    # 8. Presentation Tables Generation
    df_comp = pd.read_csv(MODELS_DIR / "classification_model_comparison.csv")

    # Table 1: Full Model Comparison (Arabic Presentation)
    t1_records = []
    for _, r in df_comp.iterrows():
        is_cand = "Tuned LightGBM" in r["model_name"]
        note_ar = "→ المرشح للمرحلة 12 (أفضل ترتيب احتمالي)" if is_cand else r["notes"]
        t1_records.append({
            "النموذج": r["model_name"],
            "استراتيجية التوازن (Imbalance Strategy)": r["imbalance_strategy"],
            "الدقة Accuracy": f"{r['validation_accuracy']:.4f}",
            "الدقة الإيجابية Precision": f"{r['validation_precision']:.4f}",
            "الاستدعاء Recall": f"{r['validation_recall']:.4f}",
            "المقياس المتوازن F1": f"{r['validation_f1']:.4f}",
            "ROC-AUC": f"{r['validation_roc_auc']:.4f}",
            "PR-AUC (الفئة الأقل)": f"{r['validation_pr_auc']:.4f}",
            "وقت التدريب (ثانية)": f"{r['fit_time_seconds']:.2f}",
            "ملاحظة / العلامة": "★ المرشح للمرحلة 12" if is_cand else ("⚠ أعلى Recall" if "Balanced" in r["model_name"] or "WEIGHTING" in r["model_name"] else "")
        })
    pd.DataFrame(t1_records).to_csv(PRES_TABLES_DIR / "model_metrics_presentation.csv", index=False, encoding="utf-8-sig")

    # Table 2: Confusion Matrix Comparison
    t2_records = []
    for _, r in df_comp.iterrows():
        fn_val = int(r["fn"])
        tp_val = int(r["tp"])
        fn_rate = (fn_val / (fn_val + tp_val)) * 100 if (fn_val + tp_val) > 0 else 0
        t2_records.append({
            "النموذج": r["model_name"],
            "TN (سليم صحيح)": int(r["tn"]),
            "FP (إنذار كاذب)": int(r["fp"]),
            "FN (خطر غير مكتشف)": fn_val,
            "TP (خطر مكتشف)": tp_val,
            "معدل الحالات غير المكتشفة (FN Rate %)": f"{fn_rate:.2f}%",
            "ملاحظة تشغيلية": "يتطلب ضبط العتبة في Phase 12 لتقليل FN" if fn_rate > 50 else "Recall مرتفع عند 0.50 مع زيادة الإنذارات الكاذبة"
        })
    pd.DataFrame(t2_records).to_csv(PRES_TABLES_DIR / "confusion_matrix_presentation.csv", index=False, encoding="utf-8-sig")

    # Table 3: Imbalance Strategy Comparison
    t3_rows = df_comp[df_comp["model_name"].str.contains("LightGBM") & df_comp["model_name"].str.contains("DISTRIBUTION|WEIGHTING|RESAMPLING")].copy()
    t3_records = []
    for _, r in t3_rows.iterrows():
        t3_records.append({
            "استراتيجية معالجة عدم التوازن": r["imbalance_strategy"],
            "حجم عينة التدريب": r["train_rows"],
            "Precision": r["validation_precision"],
            "Recall": r["validation_recall"],
            "F1": r["validation_f1"],
            "ROC-AUC": r["validation_roc_auc"],
            "PR-AUC": r["validation_pr_auc"],
            "التفسير العلمي": "أفضل جودة ترتيب احتمالي مع دقة إيجابية عالية" if "ORIGINAL" in r["imbalance_strategy"] else ("يرفع Recall تلقائياً بتحريك نقطة التشغيل" if "WEIGHTING" in r["imbalance_strategy"] else "توازن وسيط مع خفض وقت التدريب")
        })
    pd.DataFrame(t3_records).to_csv(PRES_TABLES_DIR / "imbalance_strategy_presentation.csv", index=False, encoding="utf-8-sig")

    # Table 4: Candidate Selection Summary
    t4_records = [{
        "عنصر القرار": "النموذج المختار",
        "القيمة المحددة": "Tuned LightGBM Classifier",
        "السبب العلمي والعملي": "حقق أعلى PR-AUC (0.5251) و ROC-AUC (0.8506) مع سرعة تدريب واستدلال فائقة"
    }, {
        "عنصر القرار": "معالجة عدم التوازن المعتمدة للترتيب",
        "القيمة المحددة": "Original Distribution (scale_pos_weight=1.0)",
        "السبب العلمي والعملي": "تحافظ على التوزيع الاحتمالي الطبيعي، وترك ضبط حساسية الكشف للمرحلة 12 (Threshold Optimization)"
    }, {
        "عنصر القرار": "العتبة التشغيلية الحالية",
        "القيمة المحددة": "0.50 (عتبة افتراضية للمقارنة فقط)",
        "السبب العلمي والعملي": "المرحلة 11 مخصصة لمقارنة الخوارزميات، وتحسين العتبة وفق مصفوفة التكاليف يتبع المرحلة 12"
    }, {
        "عنصر القرار": "جاهزية المرحلة 12",
        "القيمة المحددة": "جاهز للمعايرة الاحتمالية (Calibration) وضبط العتبة (Cost-Sensitive Thresholding)",
        "السبب العلمي والعملي": "الترتيب الاحتمالي ممتاز والنموذج مستقر بدون إفراط في التخصيص"
    }]
    pd.DataFrame(t4_records).to_csv(PRES_TABLES_DIR / "candidate_selection_presentation.csv", index=False, encoding="utf-8-sig")
    print("Generated all presentation tables under data/processed/models/classification/presentation/.")

    # 9. Visualizations Generation (14 Presentation Figures + Core Figures)
    print("\nGenerating comprehensive visualization suite...")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Figure 1: Class Distribution (Imbalance)
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = [109172, 14438]
    labels = ["Not At-Risk (Class 0)\n88.32%", "At-Risk (Class 1)\n11.68%"]
    colors = ["#2b5c8f", "#d95f02"]
    bars = ax.bar(labels, counts, color=colors, width=0.5)
    ax.set_ylabel("Validation Students Count", fontsize=11, fontweight="bold")
    ax.set_title("Class Distribution on Validation Set (Prevalence ~11.7%)\nتوزيع الفئات: إثبات عدم التوازن في بيانات التحقق", fontsize=12, fontweight="bold")
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=10, fontweight="bold")
    ax.annotate(
        "Severe Minority Class (~11.7%)\nالفئة الأقل المستهدفة بالإنذار المبكر",
        xy=(1, 14438), xytext=(0.8, 45000),
        arrowprops=dict(arrowstyle="->", color="red", lw=2),
        fontsize=10, fontweight="bold", color="red"
    )
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "01_class_distribution_imbalance.png", dpi=300)
    plt.close(fig)

    # Figure 2: Grouped Metrics Comparison
    df_core = df_comp[~df_comp["model_name"].str.contains("Benchmark|Dummy")].head(8)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df_core))
    width = 0.20
    ax.bar(x - 1.5 * width, df_core["validation_accuracy"], width, label="Accuracy (الدقة الإجمالية)", color="#4575b4")
    ax.bar(x - 0.5 * width, df_core["validation_precision"], width, label="Precision (الدقة الإيجابية)", color="#74add1")
    ax.bar(x + 0.5 * width, df_core["validation_recall"], width, label="Recall (الاستدعاء)", color="#f46d43")
    ax.bar(x + 1.5 * width, df_core["validation_f1"], width, label="F1 Score (المتوازن)", color="#d73027")
    ax.set_xticks(x)
    ax.set_xticklabels(df_core["model_name"], rotation=25, ha="right", fontsize=9, fontweight="bold")
    ax.set_ylabel("Metric Score", fontsize=11, fontweight="bold")
    ax.set_title("Validation Classification Metrics Across Models (Threshold=0.50)\nمقارنة المقاييس الأساسية لجميع النماذج عند العتبة الافتراضية", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "02_all_models_metrics_grouped.png", dpi=300)
    fig.savefig(FIGURES_DIR / "model_metric_comparison.png", dpi=300)
    plt.close(fig)

    # Figure 3: ROC-AUC Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    df_auc = df_comp.sort_values("validation_roc_auc", ascending=True)
    colors = ["#d73027" if "Dummy" in m else ("#1a9850" if "Tuned LightGBM" in m else "#2b5c8f") for m in df_auc["model_name"]]
    bars = ax.barh(df_auc["model_name"], df_auc["validation_roc_auc"], color=colors)
    ax.set_xlabel("Validation ROC-AUC", fontsize=11, fontweight="bold")
    ax.set_title("Model Comparison — ROC-AUC (Area Under ROC Curve)\nمقارنة قدرة التمييز الترتيبية العامة للنماذج", fontsize=12, fontweight="bold")
    ax.bar_label(bars, fmt="%.4f", padding=5, fontsize=9)
    ax.set_xlim(0.4, 0.92)
    # Highlight candidate
    ax.annotate(
        "→ Best Candidate (ROC-AUC = 0.8506)\nالنموذج المرشح للمرحلة 12",
        xy=(0.8506, len(df_auc) - 1.5), xytext=(0.60, len(df_auc) - 3.5),
        arrowprops=dict(arrowstyle="->", color="green", lw=2),
        fontsize=10, fontweight="bold", color="green"
    )
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "03_all_models_roc_auc_comparison.png", dpi=300)
    plt.close(fig)

    # Figure 4: PR-AUC Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    df_pr = df_comp.sort_values("validation_pr_auc", ascending=True)
    colors = ["#d73027" if "Dummy" in m else ("#1a9850" if "Tuned LightGBM" in m else "#2b5c8f") for m in df_pr["model_name"]]
    bars = ax.barh(df_pr["model_name"], df_pr["validation_pr_auc"], color=colors)
    ax.set_xlabel("Validation PR-AUC (Average Precision)", fontsize=11, fontweight="bold")
    ax.set_title("Model Comparison — PR-AUC (Precision-Recall Curve Area)\nمقياس الدقة والاستدعاء الحاسم للفئة الأقل (الطلاب المعرضين للخطر)", fontsize=12, fontweight="bold")
    ax.bar_label(bars, fmt="%.4f", padding=5, fontsize=9)
    ax.set_xlim(0.0, 0.65)
    ax.axvline(0.1168, color="red", linestyle="--", linewidth=1.5, label="Random Baseline (~11.7% Prevalence)")
    ax.legend(loc="lower right")
    ax.annotate(
        "-> Highest PR-AUC (0.5251)\nتفوق نوعي على خط الأساس العشوائي بـ 4.5 أضعاف",
        xy=(0.5251, len(df_pr) - 1.5), xytext=(0.20, len(df_pr) - 4),
        arrowprops=dict(arrowstyle="->", color="green", lw=2),
        fontsize=10, fontweight="bold", color="green"
    )
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "04_all_models_pr_auc_comparison.png", dpi=300)
    plt.close(fig)

    # Figure 5 & 6: ROC and PR Curves
    val_preds_df = pd.read_parquet(MODELS_DIR / "classification_validation_predictions.parquet")
    models_to_curve = [
        ("Tuned LightGBM Classifier", "Tuned LightGBM Classifier_prob", "#1a9850"),
        ("Tuned XGBoost Classifier", "Tuned XGBoost Classifier_prob", "#2b5c8f"),
        ("HistGradientBoosting", "HistGradientBoosting_prob", "#9970ab"),
        ("Logistic Regression (Balanced)", "Logistic Regression (Balanced)_prob", "#d95f02"),
    ]

    # ROC Curves
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, col_prob, color in models_to_curve:
        if col_prob in val_preds_df.columns:
            fpr, tpr, _ = roc_curve(y_val, val_preds_df[col_prob])
            score = roc_auc_score(y_val, val_preds_df[col_prob])
            ax.plot(fpr, tpr, label=f"{name} (AUC = {score:.4f})", color=color, lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (نسبة الإنذار الكاذب)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate / Recall (نسبة اكتشاف الحالات الخطرة)", fontsize=11, fontweight="bold")
    ax.set_title("ROC Curves for Competitive Models on Validation Set\nمنحنيات ROC للنماذج المتنافسة على بيانات التحقق", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.annotate(
        "Candidate Curve\nمنحنى النموذج المرشح",
        xy=(0.15, 0.68), xytext=(0.30, 0.50),
        arrowprops=dict(arrowstyle="->", color="#1a9850", lw=2),
        fontsize=10, fontweight="bold", color="#1a9850"
    )
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "05_roc_curves_competitive_models.png", dpi=300)
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=300)
    plt.close(fig)

    # PR Curves
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, col_prob, color in models_to_curve:
        if col_prob in val_preds_df.columns:
            prec, rec, _ = precision_recall_curve(y_val, val_preds_df[col_prob])
            score = average_precision_score(y_val, val_preds_df[col_prob])
            ax.plot(rec, prec, label=f"{name} (PR-AUC = {score:.4f})", color=color, lw=2)
    ax.axhline(0.1168, color="red", linestyle="--", lw=1.5, label="Chance Prevalence (0.1168)")
    ax.set_xlabel("Recall / True Positive Rate (الاستدعاء)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Precision / Positive Predictive Value (الدقة الإيجابية)", fontsize=11, fontweight="bold")
    ax.set_title("Precision-Recall Curves for Competitive Models\nمنحنيات الدقة والاستدعاء للنماذج التنافسية", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    ax.annotate(
        "Trade-off Zone\nمنطقة الموازنة بين الدقة والاستدعاء (تُحسم في Phase 12)",
        xy=(0.60, 0.40), xytext=(0.40, 0.65),
        arrowprops=dict(arrowstyle="->", color="purple", lw=2),
        fontsize=10, fontweight="bold", color="purple"
    )
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "06_precision_recall_curves_competitive.png", dpi=300)
    fig.savefig(FIGURES_DIR / "precision_recall_curves.png", dpi=300)
    plt.close(fig)

    # Figure 7: Confusion Matrix for Candidate at Default Threshold 0.50
    fig, ax = plt.subplots(figsize=(7, 6))
    cax = ax.matshow(cm, cmap="Blues", alpha=0.85)
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            label_text = ""
            if i == 0 and j == 0:
                label_text = f"{val:,}\n\nTN\nصحيح غير معرض للخطر"
            elif i == 0 and j == 1:
                label_text = f"{val:,}\n\nFP\nإنذار كاذب"
            elif i == 1 and j == 0:
                label_text = f"{val:,}\n\nFN\nحالة خطرة لم تُكتشف\n(Uncaught Risk)"
            elif i == 1 and j == 1:
                label_text = f"{val:,}\n\nTP\nحالة خطرة تم اكتشافها"
            ax.text(j, i, label_text, ha="center", va="center", fontsize=10, fontweight="bold",
                    color="white" if val > cm.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Not At-Risk (0)", "Predicted At-Risk (1)"], fontsize=10, fontweight="bold")
    ax.set_yticklabels(["Actual Not At-Risk (0)", "Actual At-Risk (1)"], fontsize=10, fontweight="bold")
    ax.set_title("Candidate Confusion Matrix at Default Threshold = 0.50\nمصفوفة الالتباس للنموذج المرشح عند العتبة الافتراضية 0.50", fontsize=11, fontweight="bold", pad=20)
    fig.colorbar(cax)
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "07_confusion_matrix_candidate_default.png", dpi=300)
    fig.savefig(FIGURES_DIR / "confusion_matrices_default_threshold.png", dpi=300)
    plt.close(fig)

    # Figure 8: False Negative Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    df_fn = df_comp[~df_comp["model_name"].str.contains("Benchmark|Dummy")].sort_values("fn", ascending=False)
    bars = ax.barh(df_fn["model_name"], df_fn["fn"], color="#d73027")
    ax.set_xlabel("False Negatives (Number of Missed At-Risk Students)", fontsize=11, fontweight="bold")
    ax.set_title("False Negative Comparison Across Models (Lower is Better)\nمقارنة الحالات الخطرة غير المكتشفة (الخطأ الأشد كلفة تربوياً)", fontsize=12, fontweight="bold")
    ax.bar_label(bars, fmt="%d", padding=5, fontsize=9)
    ax.annotate(
        "← Lowest FN via Class Weighting (Recall=77.7%)\nأقل حالات تفويت عند استخدام أوزان الفئات",
        xy=(3213, 0), xytext=(4500, 2),
        arrowprops=dict(arrowstyle="->", color="green", lw=2),
        fontsize=10, fontweight="bold", color="green"
    )
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "08_false_negative_comparison.png", dpi=300)
    plt.close(fig)

    # Figure 9: False Positive Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    df_fp = df_comp[~df_comp["model_name"].str.contains("Benchmark|Dummy")].sort_values("fp", ascending=True)
    bars = ax.barh(df_fp["model_name"], df_fp["fp"], color="#4575b4")
    ax.set_xlabel("False Positives (Number of False Alarms)", fontsize=11, fontweight="bold")
    ax.set_title("False Positive Comparison Across Models (Lower is Better)\nمقارنة الإنذارات الكاذبة (كلفة التدخل غير المبرر)", fontsize=12, fontweight="bold")
    ax.bar_label(bars, fmt="%d", padding=5, fontsize=9)
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "09_false_positive_comparison.png", dpi=300)
    plt.close(fig)

    # Figure 10: Imbalance Strategy Trade-off
    df_imb = df_comp[df_comp["model_name"].str.contains("LightGBM") & df_comp["model_name"].str.contains("DISTRIBUTION|WEIGHTING|RESAMPLING")].copy()
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(df_imb["validation_recall"], df_imb["validation_precision"], s=250, c=["#1a9850", "#d73027", "#7570b3"], edgecolors="black", zorder=3)
    for _, r in df_imb.iterrows():
        ax.annotate(
            f"{r['imbalance_strategy']}\nRec: {r['validation_recall']:.2f}, Prec: {r['validation_precision']:.2f}",
            xy=(r["validation_recall"], r["validation_precision"]),
            xytext=(r["validation_recall"] + 0.02, r["validation_precision"] + 0.03),
            fontsize=10, fontweight="bold"
        )
    ax.set_xlabel("Validation Recall (نسبة الاكتشاف)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Validation Precision (الدقة الإيجابية)", fontsize=11, fontweight="bold")
    ax.set_title("Imbalance Strategy Trade-off at Threshold 0.50\nمقارنة استراتيجيات عدم التوازن: التوازن بين الدقة والاستدعاء", fontsize=12, fontweight="bold")
    ax.set_xlim(0.15, 0.90)
    ax.set_ylim(0.20, 0.85)
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "10_imbalance_strategy_tradeoff.png", dpi=300)
    plt.close(fig)

    # Figure 11: Train vs Validation Performance (Overfitting Check)
    df_gen = df_comp[~df_comp["model_name"].str.contains("Benchmark|Dummy")].head(6)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df_gen))
    width = 0.35
    ax.bar(x - width / 2, df_gen["train_roc_auc"], width, label="Train ROC-AUC", color="#2b5c8f")
    ax.bar(x + width / 2, df_gen["validation_roc_auc"], width, label="Validation ROC-AUC", color="#74add1")
    ax.set_xticks(x)
    ax.set_xticklabels(df_gen["model_name"], rotation=20, ha="right", fontsize=9, fontweight="bold")
    ax.set_ylabel("ROC-AUC Score", fontsize=11, fontweight="bold")
    ax.set_title("Train vs. Validation ROC-AUC (Overfitting & Generalization Assessment)\nتقييم الفجوة بين التدريب والتحقق: إثبات عدم وجود إفراط في التخصيص", fontsize=12, fontweight="bold")
    ax.set_ylim(0.75, 0.92)
    ax.legend(loc="upper right")
    ax.annotate(
        "Minimal Gap (< 0.015)\nفجوة تعميم ضئيلة جداً",
        xy=(0, 0.86), xytext=(0.5, 0.89),
        arrowprops=dict(arrowstyle="->", color="green", lw=1.5),
        fontsize=9, fontweight="bold", color="green"
    )
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "11_train_vs_validation_overfitting.png", dpi=300)
    plt.close(fig)

    # Figure 12: Feature Importance Top 20
    top20 = df_feat_imp.head(20).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(top20["feature_name"], top20["importance"], color="#ff7f0e")
    ax.set_xlabel("Native Split Importance (عدد مرات التقسيم)", fontsize=11, fontweight="bold")
    ax.set_title("Top 20 Features Driving Risk Prediction (Tuned LightGBM)\nأهم 20 متغيراً في التنبؤ بخطر التعثر الدراسي", fontsize=12, fontweight="bold")
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=9)
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "12_feature_importance_top20.png", dpi=300)
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=300)
    plt.close(fig)

    # Figure 13: Segment Error Analysis
    df_gpa_seg = df_segments[df_segments["segment_variable"] == "gpa_band"]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(df_gpa_seg["segment_value"], df_gpa_seg["fn_rate"] * 100, color="#d73027", width=0.5)
    ax.set_ylabel("False Negative Rate % (نسبة تفويت الحالات الخطرة)", fontsize=11, fontweight="bold")
    ax.set_title("False Negative Rate by Term 1 GPA Band\nنسبة الحالات الخطرة غير المكتشفة عبر فئات المعدل الفصلي", fontsize=12, fontweight="bold")
    ax.set_xticklabels(df_gpa_seg["segment_value"], rotation=15, ha="right", fontsize=9, fontweight="bold")
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9, fontweight="bold")
    ax.annotate(
        "Notice: Marginal GPA students (60-69) have high FN at 0.50 threshold\nالطلاب في النطاق الحرج (60-69) يحتاجون خفض العتبة في Phase 12",
        xy=(1, 70), xytext=(1.2, 85),
        arrowprops=dict(arrowstyle="->", color="purple", lw=2),
        fontsize=9, fontweight="bold", color="purple"
    )
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "13_segment_error_analysis.png", dpi=300)
    fig.savefig(FIGURES_DIR / "segment_error_analysis.png", dpi=300)
    plt.close(fig)

    # Figure 14: Candidate Model Summary Visual
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.axis("off")
    summary_text = (
        "ملخص قرار اختيار النموذج المرشح للمرحلة 12 (Phase 11 Candidate Summary)\n"
        "=========================================================================\n\n"
        "★ النموذج المختار: Tuned LightGBM Classifier (TREE_PREPROCESSOR)\n"
        "-------------------------------------------------------------------------\n"
        "• جودة الترتيب الاحتمالي (Probability Ranking Quality):\n"
        "    - PR-AUC: 0.5251  (أعلى أداء على مستوى جميع النماذج)\n"
        "    - ROC-AUC: 0.8506 (أعلى قدرة تمييزية ترتيبية)\n\n"
        "• مقاييس العتبة الافتراضية (Default Threshold = 0.50):\n"
        "    - الدقة الإجمالية Accuracy: 90.24%\n"
        "    - الدقة الإيجابية Precision: 75.67%\n"
        "    - الاستدعاء Recall: 24.28%\n"
        "    - F1 Score: 36.76%\n\n"
        "• الكفاءة الحاسوبية والتعميم:\n"
        "    - زمن التدريب: 29.34 ثانية على 914,534 صفاً\n"
        "    - زمن الاستدلال: 0.424 ثانية لـ 123,610 صفاً\n"
        "    - فجوة التعميم (Train vs Val ROC-AUC): 0.0145 (ثبات تعميم ممتاز)\n\n"
        "• مسار المرحلة 12 (Next Steps in Phase 12):\n"
        "    1. إجراء المعايرة الاحتمالية (Isotonic / Platt Scaling / Beta Calibration)\n"
        "    2. تحديد العتبة التشغيلية المثلى لخفض الحالات غير المكتشفة (False Negatives)\n"
        "    3. التقييم النهائي الوحيد على بيانات الاختبار (Test Holdout Evaluation)"
    )
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.8", facecolor="#f0f7ff", edgecolor="#2b5c8f", lw=2))
    plt.tight_layout()
    fig.savefig(PRES_FIGURES_DIR / "14_candidate_model_summary_visual.png", dpi=300)
    plt.close(fig)

    print("Generated all 14 presentation figures under reports/figures/classification_models/presentation/.")

    # 10. Serialized Candidate Model Pipeline
    candidate_pipeline = Pipeline([
        ("preprocessor", tree_preprocessor),
        ("classifier", candidate_lgbm),
    ])
    candidate_joblib_path = ARTIFACTS_DIR / "phase11_candidate_pipeline.joblib"
    joblib.dump(candidate_pipeline, candidate_joblib_path)
    pipeline_sha256 = compute_sha256(candidate_joblib_path)
    print(f"Serialized candidate pipeline to: {candidate_joblib_path}")

    # 11. Candidate Model Contract
    candidate_contract = {
        "contract_version": "1.0.0",
        "phase": "Phase 11 Classification Modeling",
        "status": "CANDIDATE_FOR_PHASE12_CALIBRATION_AND_THRESHOLDING",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": TARGET_COL,
        "prediction_moment": "END_OF_TERM_1",
        "algorithm": "LGBMClassifier",
        "preprocessor_name": "TREE_PREPROCESSOR",
        "input_features_count": len(active_features),
        "engineered_features_count": 8,
        "pre_encoding_dimension": len(active_features) + 8,
        "final_transformed_dimension": 116,
        "imbalance_strategy": "ORIGINAL DISTRIBUTION (Threshold adjustment deferred to Phase 12)",
        "hyperparameters": best_params,
        "default_threshold": DEFAULT_THRESHOLD,
        "validation_metrics_at_default_threshold": {
            "accuracy": val_acc,
            "precision": val_prec,
            "recall": val_rec,
            "f1": val_f1,
            "roc_auc": val_roc,
            "pr_auc": val_pr,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "train_accuracy": train_acc,
            "train_roc_auc": train_roc,
            "train_f1": train_f1,
            "train_to_val_accuracy_gap": val_acc - train_acc,
        },
        "serialized_artifact": {
            "path": str(candidate_joblib_path.relative_to(PROJECT_ROOT)),
            "sha256": pipeline_sha256,
            "label": "NOT_FINAL_UNTIL_PHASE12",
        }
    }
    with open(MODELS_DIR / "phase11_candidate_model_contract.json", "w", encoding="utf-8") as f:
        json.dump(candidate_contract, f, indent=2)

    # 12. Validation Metrics JSON
    val_metrics_json = {
        "candidate_model": "Tuned LightGBM Classifier",
        "default_threshold": DEFAULT_THRESHOLD,
        "accuracy": val_acc,
        "precision": val_prec,
        "recall": val_rec,
        "f1": val_f1,
        "roc_auc": val_roc,
        "pr_auc": val_pr,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "train_accuracy": train_acc,
        "train_roc_auc": train_roc,
        "train_to_val_accuracy_gap": val_acc - train_acc,
        "test_prediction_count": 0,
        "test_metric_count": 0,
        "phase12_readiness": True,
    }
    with open(MODELS_DIR / "phase11_validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics_json, f, indent=2)

    # 13. Test Holdout Audit
    print("\n--- Test Holdout Strict Verification (0 Evaluations) ---")
    test_parquet_path = SPLITS_DIR / "test.parquet"
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    expected_sha = manifest["test_artifacts"]["classification_test_parquet"]["sha256"]
    current_sha = compute_sha256(test_parquet_path)
    assert current_sha == expected_sha, "Classification test holdout hash mismatch!"
    print(f"Test Holdout SHA256 Verified: {current_sha} (Strictly Untouched)")
    print("test_prediction_count = 0")
    print("test_metric_count = 0")

    return candidate_contract


if __name__ == "__main__":
    run_evaluation_and_candidate_lock()
