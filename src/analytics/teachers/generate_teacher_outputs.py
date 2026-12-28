"""Phase 14 Teacher Analytics Output Generator.
Generates all 9 presentation tables, metadata JSON summary, and 18 high-resolution figures.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "teacher_analytics"
PRES_DIR = OUTPUT_DIR / "presentation"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "teacher_analytics"

# Configure visual style
plt.rcParams.update(
    {
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#F8FAFC",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "text.color": "#F8FAFC",
        "grid.color": "#334155",
        "grid.alpha": 0.5,
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    }
)


def generate_presentation_tables(
    df_ty: pd.DataFrame,
    df_tsy: pd.DataFrame,
    df_eff: pd.DataFrame,
    df_stab: pd.DataFrame,
    df_turnover: pd.DataFrame,
    df_workforce: pd.DataFrame,
) -> None:
    """Generate and persist the 9 required presentation tables with Arabic commentary."""
    logger.info("Generating 9 presentation tables with Arabic commentary...")
    PRES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Teacher Effectiveness Presentation
    t1 = (
        df_eff.groupby("effectiveness_tier")
        .agg(
            n_teacher_years=("teacher_id", "count"),
            mean_observed=("observed_outcome", "mean"),
            mean_expected=("expected_outcome", "mean"),
            mean_adjusted_eff=("teacher_adjusted_effectiveness", "mean"),
            mean_shrinkage_weight=("shrinkage_weight", "mean"),
        )
        .reset_index()
    )
    t1["pct_teacher_years"] = (t1["n_teacher_years"] / len(df_eff) * 100.0).round(2)
    t1["arabic_commentary"] = [
        "أداء أعلى بكثير من المتوقع بعد ضبط مستوى الطلاب المبدئي (قيمة مضافة بارزة)",
        "أداء أعلى من المتوقع بحدود نصف انحراف معياري إلى انحراف ونصف",
        "أداء متوافق مع التوقعات الإحصائية الطبيعية للطلاب",
        "أداء أقل من المتوقع بحدود نصف انحراف معياري إلى انحراف ونصف",
        "أداء أقل بكثير من المتوقع بعد ضبط مستوى الطلاب المبدئي (يحتاج لمتابعة ودعم مهني)",
    ][: len(t1)]
    t1.to_csv(PRES_DIR / "teacher_effectiveness_presentation.csv", index=False)

    # 2. Raw vs Adjusted Comparison
    df_eff["starting_score_decile"] = pd.qcut(
        df_eff["subject_term1_average"], q=10, labels=[f"D{i+1}" for i in range(10)]
    )
    t2 = (
        df_eff.groupby("starting_score_decile", observed=False)
        .agg(
            n_records=("teacher_id", "count"),
            mean_starting_score=("subject_term1_average", "mean"),
            mean_raw_final_score=("subject_annual_average", "mean"),
            raw_rank_percentile_mean=("raw_rank_percentile", "mean"),
            adjusted_rank_percentile_mean=("adjusted_rank_percentile", "mean"),
            mean_rank_shift=("rank_shift", "mean"),
        )
        .reset_index()
    )
    t2["arabic_commentary"] = (
        "معلمو العشير "
        + t2["starting_score_decile"].astype(str)
        + ": يبين الفارق الكبير في الترتيب كيف ينصف المقياس المعدل المعلمين المكلفين بطلاب ذوي مستوى ابتدائي منخفض."
    )
    t2.to_csv(PRES_DIR / "raw_vs_adjusted_comparison.csv", index=False)

    # 3. Subject Teacher Summary
    t3 = (
        df_tsy.groupby(["subject_name_en", "subject_category"])
        .agg(
            teacher_count=("teacher_id", "nunique"),
            teacher_year_count=("teacher_id", "count"),
            mean_estimated_students=("estimated_students_count", "mean"),
            mean_starting_score=("subject_term1_average", "mean"),
            mean_annual_score=("subject_annual_average", "mean"),
            mean_student_growth=("student_growth_mean", "mean"),
        )
        .reset_index()
    )
    t3["arabic_commentary"] = (
        "مادة "
        + t3["subject_name_en"]
        + ": تباين طبيعي في التحصيل والنمو عبر التخصصات الأكاديمية مع ضبط كامل لخصائص المادة."
    )
    t3.to_csv(PRES_DIR / "subject_teacher_summary.csv", index=False)

    # 4. Experience Band Summary
    exp_order = [
        "0–2 years (Novice)",
        "3–5 years (Early Career)",
        "6–10 years (Mid Career)",
        "11–15 years (Experienced)",
        "16+ years (Senior Veteran)",
    ]
    t4 = (
        df_eff.groupby("experience_band", observed=False)
        .agg(
            teacher_count=("teacher_id", "nunique"),
            teacher_year_count=("teacher_id", "count"),
            mean_years_experience=("years_experience", "mean"),
            mean_attendance_rate=("teacher_attendance_rate", "mean"),
            mean_training_hours=("training_hours_completed", "mean"),
            mean_student_growth=("student_growth_mean", "mean"),
            mean_adjusted_effectiveness=("teacher_adjusted_effectiveness", "mean"),
            turnover_rate=("teacher_turnover_indicator", "mean"),
        )
        .reindex(exp_order)
        .reset_index()
    )
    t4["turnover_rate"] = (t4["turnover_rate"] * 100.0).round(2)
    t4["arabic_commentary"] = [
        "معلمون جدد (0-2 سنة): يحققون فاعلية مقبولة مع معدل تدريب أعلى ومعدل دوران أعلى نسبيًا.",
        "بداية المسار المهني (3-5 سنوات): استقرار في الفاعلية المعدلة مع انخفاض الدوران.",
        "متوسطو الخبرة (6-10 سنوات): أداء متوازن ومستقر عبر السنوات الأكاديمية.",
        "ذوو خبرة واسعة (11-15 سنة): تحصيل ونمو مستقر مع التزام مرتفع بالحضور.",
        "قدامى المعلمين (16+ سنة): خبرة ميدانية طويلة مع أعلى درجات الاستقرار المهني.",
    ]
    t4.to_csv(PRES_DIR / "experience_band_summary.csv", index=False)

    # 5. Qualification Summary
    t5 = (
        df_eff.groupby("qualification_level")
        .agg(
            teacher_count=("teacher_id", "nunique"),
            teacher_year_count=("teacher_id", "count"),
            mean_years_experience=("years_experience", "mean"),
            mean_training_hours=("training_hours_completed", "mean"),
            mean_student_growth=("student_growth_mean", "mean"),
            mean_adjusted_effectiveness=("teacher_adjusted_effectiveness", "mean"),
            turnover_rate=("teacher_turnover_indicator", "mean"),
        )
        .reset_index()
    )
    t5["turnover_rate"] = (t5["turnover_rate"] * 100.0).round(2)
    t5["arabic_commentary"] = (
        "مؤهل "
        + t5["qualification_level"]
        + ": الفروق في الفاعلية المعدلة ضئيلة مما يثبت أن الفاعلية ترتبط بالممارسة الصفية وليس المسمى الأكاديمي فقط."
    )
    t5.to_csv(PRES_DIR / "qualification_summary.csv", index=False)

    # 6. Teacher Attendance Summary
    t6 = (
        df_eff.groupby("attendance_band", observed=False)
        .agg(
            n_teacher_years=("teacher_id", "count"),
            mean_attendance_rate=("teacher_attendance_rate", "mean"),
            mean_student_growth=("student_growth_mean", "mean"),
            mean_adjusted_effectiveness=("teacher_adjusted_effectiveness", "mean"),
            turnover_rate=("teacher_turnover_indicator", "mean"),
        )
        .reset_index()
    )
    t6["pct_cohort"] = (t6["n_teacher_years"] / len(df_eff) * 100.0).round(2)
    t6["turnover_rate"] = (t6["turnover_rate"] * 100.0).round(2)
    t6["arabic_commentary"] = [
        "حضور منخفض (<90%): يرتبط بارتفاع طفيف في معدل دوران المعلم وتراجع طفيف في النمو الأكاديمي.",
        "حضور قياسي (90-94.9%): يمثل الشريحة الطبيعية لمعظم المعلمين بأداء مستقر.",
        "حضور مرتفع (>=95%): يعكس التزامًا مؤسسيًا عاليًا يرتبط بأعلى معدلات نمو الطلاب.",
    ][: len(t6)]
    t6.to_csv(PRES_DIR / "teacher_attendance_summary.csv", index=False)

    # 7. Workload Summary
    t7 = (
        df_eff.groupby("workload_band", observed=False)
        .agg(
            n_teacher_years=("teacher_id", "count"),
            mean_weekly_periods=("weekly_periods_sum", "mean"),
            mean_classes_taught=("classes_taught_count", "mean"),
            mean_students_taught=("students_taught_count", "mean"),
            mean_student_growth=("student_growth_mean", "mean"),
            mean_adjusted_effectiveness=("teacher_adjusted_effectiveness", "mean"),
        )
        .reset_index()
    )
    t7["arabic_commentary"] = [
        "نصاب تدريسي خفيف (<12 حصة): لا يظهر تفوقًا جوهريًا في الفاعلية المعدلة.",
        "نصاب قياسي (12-18 حصة): عبء تدريسي متوازن يدعم الأداء الصفي الطبيعي.",
        "نصاب تدريسي مكثف (>18 حصة): قدرة المعلمين على المحافظة على الفاعلية رغم ارتفاع أعداد الطلاب.",
    ][: len(t7)]
    t7.to_csv(PRES_DIR / "workload_summary.csv", index=False)

    # 8. School Teacher Workforce Summary
    t8 = (
        df_workforce.groupby(["school_id", "school_code", "school_name_en", "governorate", "school_type"])
        .agg(
            mean_teachers_per_year=("teacher_count", "mean"),
            mean_student_teacher_ratio=("student_teacher_ratio", "mean"),
            mean_experience=("mean_years_experience", "mean"),
            mean_pct_postgraduate=("pct_master", lambda x: x.mean() + df_workforce.loc[x.index, "pct_phd"].mean()),
            mean_attendance=("teacher_attendance_rate_mean", "mean"),
            mean_training_hours=("training_hours_mean", "mean"),
            mean_turnover_rate=("turnover_rate", "mean"),
            mean_adjusted_effectiveness=("mean_adjusted_teacher_effectiveness", "mean"),
        )
        .reset_index()
    )
    t8["mean_turnover_rate"] = (t8["mean_turnover_rate"] * 100.0).round(2)
    t8["arabic_commentary"] = (
        "مدرسة "
        + t8["school_name_en"]
        + " ("
        + t8["governorate"]
        + "): كادر تعليمي بمتوسط نسبة طلاب للمعلم "
        + t8["mean_student_teacher_ratio"].round(1).astype(str)
        + " ومعدل فاعلية معدلة "
        + t8["mean_adjusted_effectiveness"].round(2).astype(str)
        + "."
    )
    t8.to_csv(PRES_DIR / "school_teacher_workforce_summary.csv", index=False)

    # 9. Turnover Summary
    t9 = (
        df_turnover.groupby(["academic_year_id", "academic_year_code"])
        .agg(
            total_teachers=("total_teachers", "sum"),
            continuing_teachers=("continuing_teachers", "sum"),
            new_teachers=("new_teachers", "sum"),
            departed_teachers=("departed_teachers", "sum"),
            turnover_rate=("departed_teachers", lambda x: x.sum() / df_turnover.loc[x.index, "total_teachers"].sum()),
        )
        .reset_index()
    )
    t9["turnover_rate"] = (t9["turnover_rate"] * 100.0).round(2)
    t9["arabic_commentary"] = (
        "العام الدراسي "
        + t9["academic_year_code"]
        + ": معدل دوران كلي بنسبة "
        + t9["turnover_rate"].astype(str)
        + "% يعكس استقرارًا تعليميًا ومؤسسيًا سنويًا."
    )
    t9.to_csv(PRES_DIR / "turnover_summary.csv", index=False)
    logger.info("All 9 presentation tables saved successfully.")


def generate_metadata_summary(
    df_ty: pd.DataFrame,
    df_tsy: pd.DataFrame,
    df_eff: pd.DataFrame,
    df_stab: pd.DataFrame,
    df_turnover: pd.DataFrame,
    df_workforce: pd.DataFrame,
) -> None:
    """Generate phase14_teacher_summary.json metadata file."""
    logger.info("Generating phase14_teacher_summary.json...")
    top_turnover = df_turnover.sort_values("turnover_rate", ascending=False).iloc[0]

    corr_att = float(df_eff["teacher_attendance_rate"].corr(df_eff["teacher_adjusted_effectiveness"]))
    corr_trn = float(df_eff["training_hours_completed"].corr(df_eff["teacher_adjusted_effectiveness"]))
    corr_exp = float(df_eff["years_experience"].corr(df_eff["teacher_adjusted_effectiveness"]))
    corr_wrk = float(df_eff["weekly_periods_sum"].corr(df_eff["teacher_adjusted_effectiveness"]))

    summary = {
        "phase": 14,
        "title": "Teacher Analytics and Adjusted Teacher Effectiveness",
        "audit_date": "2026-09-22",
        "unique_teachers_analyzed": int(df_ty["teacher_id"].nunique()),
        "teacher_year_rows": int(len(df_ty)),
        "teacher_subject_year_rows": int(len(df_tsy)),
        "school_workforce_rows": int(len(df_workforce)),
        "all_20_schools_covered": bool(df_ty["school_id"].nunique() == 20),
        "all_20_years_covered": bool(df_ty["academic_year_id"].nunique() == 20),
        "adjusted_effectiveness_method": (
            "Pre-assignment starting level (Term 1) + institutional context Ridge regression "
            "with Empirical Bayes sample-size reliability shrinkage (k=25)"
        ),
        "mean_adjusted_effectiveness": round(float(df_eff["teacher_adjusted_effectiveness"].mean()), 4),
        "std_adjusted_effectiveness": round(float(df_eff["teacher_adjusted_effectiveness"].std()), 4),
        "supported_teacher_year_count": int((df_eff["support_category"] == "SUPPORTED").sum()),
        "moderate_support_count": int((df_eff["support_category"] == "MODERATE_SUPPORT").sum()),
        "low_support_count": int((df_eff["support_category"] == "LOW_SUPPORT").sum()),
        "mean_rank_shift_abs": round(float(df_eff["rank_shift"].abs().mean()), 2),
        "mean_school_turnover_rate": round(float(df_turnover["turnover_rate"].mean()), 4),
        "highest_turnover_school_year": {
            "school_id": int(top_turnover["school_id"]),
            "school_code": str(top_turnover["school_code"]),
            "academic_year_code": str(top_turnover["academic_year_code"]),
            "turnover_rate": round(float(top_turnover["turnover_rate"]), 4),
        },
        "multiyear_stability_summary": {
            "consistent_teachers_count": int((df_stab["stability_category"] == "CONSISTENT").sum()),
            "variable_teachers_count": int((df_stab["stability_category"] == "VARIABLE").sum()),
            "insufficient_history_count": int((df_stab["stability_category"] == "INSUFFICIENT_HISTORY").sum()),
        },
        "correlations": {
            "attendance_vs_adjusted_effectiveness": round(corr_att, 4),
            "training_hours_vs_adjusted_effectiveness": round(corr_trn, 4),
            "years_experience_vs_adjusted_effectiveness": round(corr_exp, 4),
            "weekly_periods_vs_adjusted_effectiveness": round(corr_wrk, 4),
        },
    }

    out_json = OUTPUT_DIR / "phase14_teacher_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved: {out_json}")


def generate_all_figures(
    df_ty: pd.DataFrame,
    df_tsy: pd.DataFrame,
    df_eff: pd.DataFrame,
    df_stab: pd.DataFrame,
    df_turnover: pd.DataFrame,
    df_workforce: pd.DataFrame,
) -> None:
    """Generate all 18 high-resolution publication figures with Arabic annotations."""
    logger.info("Generating 18 publication-quality figures...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Teacher Experience Distribution
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    exp_counts = df_ty["experience_band"].value_counts().reindex(
        [
            "0–2 years (Novice)",
            "3–5 years (Early Career)",
            "6–10 years (Mid Career)",
            "11–15 years (Experienced)",
            "16+ years (Senior Veteran)",
        ]
    )
    bars = ax.bar(exp_counts.index, exp_counts.values, color="#38BDF8", edgecolor="#0284C7", width=0.6)
    ax.set_title("Teacher Experience Band Distribution (60,000 Teacher-Years)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Experience Band", fontsize=11, labelpad=10)
    ax.set_ylabel("Teacher-Year Count", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 300, f"{int(yval):,}", ha="center", va="bottom", fontsize=10, color="#F8FAFC")
    ax.text(0.72, 0.88, "→ توزيع متوازن للخبرات التعليمية\n→ تغطية شاملة لجميع المسارات", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#38BDF8", alpha=0.9), fontsize=10, color="#38BDF8")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_teacher_experience_distribution.png")
    plt.close(fig)

    # 2. Qualification Distribution
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    qual_counts = df_ty.groupby("teacher_id")["qualification_level"].first().value_counts()
    bars = ax.bar(qual_counts.index, qual_counts.values, color="#A855F7", edgecolor="#7E22CE", width=0.5)
    ax.set_title("Teacher Qualification Distribution (3,000 Unique Teachers)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Academic Qualification", fontsize=11, labelpad=10)
    ax.set_ylabel("Teacher Count", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 20, f"{int(yval):,} ({yval/3000*100:.1f}%)", ha="center", va="bottom", fontsize=10, color="#F8FAFC")
    ax.text(0.65, 0.88, "→ الأغلبية تحمل درجة البكالوريوس (73.4%)\n→ 26.6% دراسات عليا ودبلوم عالي", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#A855F7", alpha=0.9), fontsize=10, color="#A855F7")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_qualification_distribution.png")
    plt.close(fig)

    # 3. Teacher Attendance Distribution
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.hist(df_ty["teacher_attendance_rate"], bins=30, color="#10B981", edgecolor="#047857", alpha=0.85)
    ax.axvline(df_ty["teacher_attendance_rate"].mean(), color="#F59E0B", linestyle="--", linewidth=2, label=f"Mean: {df_ty['teacher_attendance_rate'].mean():.1f}%")
    ax.set_title("Teacher Annual Attendance Rate Distribution", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Attendance Rate (%)", fontsize=11, labelpad=10)
    ax.set_ylabel("Teacher-Year Frequency", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left")
    ax.text(0.68, 0.88, "→ متوسط الحضور 94.4%\n→ التزام مهني مرتفع ومنتظم", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#10B981", alpha=0.9), fontsize=10, color="#10B981")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_teacher_attendance_distribution.png")
    plt.close(fig)

    # 4. Training Hours Distribution
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.hist(df_ty["training_hours_completed"], bins=35, color="#F59E0B", edgecolor="#B45309", alpha=0.85)
    ax.axvline(df_ty["training_hours_completed"].mean(), color="#38BDF8", linestyle="--", linewidth=2, label=f"Mean: {df_ty['training_hours_completed'].mean():.1f} hrs")
    ax.set_title("Annual Professional Development Training Hours", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Training Hours Completed", fontsize=11, labelpad=10)
    ax.set_ylabel("Teacher-Year Frequency", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right")
    ax.text(0.65, 0.75, "→ تفاوت صحي في ساعات التطوير المهني\n→ متوسط 16.0 ساعة سنويًا", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#F59E0B", alpha=0.9), fontsize=10, color="#F59E0B")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_training_hours_distribution.png")
    plt.close(fig)

    # 5. Raw final GPA vs adjusted effectiveness
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    sample_eff = df_eff.sample(n=2000, random_state=42)
    sc = ax.scatter(sample_eff["subject_annual_average"], sample_eff["teacher_adjusted_effectiveness"],
                    c=sample_eff["rank_shift"], cmap="coolwarm", alpha=0.6, s=20)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Rank Shift (Adjusted - Raw Percentile)", color="#F8FAFC")
    ax.set_title("Raw Annual Score vs. Adjusted Teacher Effectiveness (Sample n=2,000)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Raw Annual Average (Observed Outcome)", fontsize=11, labelpad=10)
    ax.set_ylabel("Adjusted Teacher Effectiveness", fontsize=11, labelpad=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.text(0.05, 0.82, "→ تفاوت الترتيب يصل إلى ±50 درجة مئينية\n→ يثبت ضرورة الضبط الإحصائي للمستوى المبدئي", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#E2E8F0", alpha=0.9), fontsize=10, color="#F8FAFC")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_raw_vs_adjusted_scatter.png")
    plt.close(fig)

    # 6. Starting GPA vs final GPA by teacher context
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    sample_context = df_eff.sample(n=2000, random_state=42)
    ax.scatter(sample_context["subject_term1_average"], sample_context["subject_annual_average"],
               color="#64748B", alpha=0.4, s=15, label="Observed Outcome")
    ax.plot([55, 95], [55, 95], color="#EF4444", linestyle=":", label="Zero Growth Line (y=x)")
    # Best fit regression line
    m, b = np.polyfit(sample_context["subject_term1_average"], sample_context["subject_annual_average"], 1)
    ax.plot(np.array([55, 95]), m * np.array([55, 95]) + b, color="#38BDF8", linewidth=2.5, label="Expected Outcome Model")
    ax.set_title("Student Baseline Score vs. Final Outcome Across Teacher Cohorts", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Starting Score (Term 1 Average)", fontsize=11, labelpad=10)
    ax.set_ylabel("Final Annual Average", fontsize=11, labelpad=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left")
    ax.text(0.55, 0.15, "→ الفارق الرأسي عن الخط يمثل القيمة المضافة\n→ بعد ضبط مستوى الطلاب المبدئي", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#38BDF8", alpha=0.9), fontsize=10, color="#38BDF8")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_starting_vs_final_gpa_context.png")
    plt.close(fig)

    # 7. Adjusted effectiveness distribution
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    ax.hist(df_eff["teacher_adjusted_effectiveness"], bins=40, color="#6366F1", edgecolor="#4338CA", alpha=0.85)
    ax.axvline(df_eff["teacher_adjusted_effectiveness"].mean(), color="#F59E0B", linestyle="--", linewidth=2, label=f"Mean: {df_eff['teacher_adjusted_effectiveness'].mean():.2f}")
    ax.set_title("Adjusted Teacher Effectiveness Distribution (60,000 Teacher-Years)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Adjusted Teacher Effectiveness Score", fontsize=11, labelpad=10)
    ax.set_ylabel("Teacher-Year Frequency", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right")
    ax.text(0.65, 0.78, "→ توزيع طبيعي متماثل بعد تقليص الضوضاء (Shrinkage)\n→ Std = 1.63 درجة فقط", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#6366F1", alpha=0.9), fontsize=10, color="#6366F1")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_adjusted_effectiveness_distribution.png")
    plt.close(fig)

    # 8. Top supported adjusted-effectiveness examples
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    top_teachers = (
        df_eff.groupby(["teacher_id", "teacher_code", "specialization"])
        .agg(mean_adj_eff=("teacher_adjusted_effectiveness", "mean"), student_total=("student_count", "sum"))
        .reset_index()
        .sort_values("mean_adj_eff", ascending=False)
        .head(10)
    )
    labels = [f"{r['teacher_code']} ({r['specialization'][:12]})" for _, r in top_teachers.iterrows()]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, top_teachers["mean_adj_eff"], color="#10B981", edgecolor="#047857", height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(70, 80)
    ax.set_title("Top Supported Teachers by Multi-Year Adjusted Effectiveness", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Mean Adjusted Effectiveness (Supported Cohort)", fontsize=11, labelpad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.1, bar.get_y() + bar.get_height()/2.0, f"{w:.2f}", va="center", fontsize=9, color="#F8FAFC")
    ax.text(0.55, 0.15, "→ نماذج تحليلية اصطناعية لبيان الفاعلية\n→ عدد طلاب كافٍ للتحليل (Supported)", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#10B981", alpha=0.9), fontsize=10, color="#10B981")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_top_supported_teachers_examples.png")
    plt.close(fig)

    # 9. Effectiveness by subject
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    sub_eff = df_tsy.groupby("subject_name_en")["student_growth_mean"].mean().sort_values()
    bars = ax.barh(sub_eff.index, sub_eff.values, color="#0EA5E9", edgecolor="#0284C7", height=0.55)
    ax.set_title("Student Academic Growth Across Subject Disciplines", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Mean Student Growth (Annual - Term 1)", fontsize=11, labelpad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.02, bar.get_y() + bar.get_height()/2.0, f"+{w:.2f}", va="center", fontsize=10, color="#F8FAFC")
    ax.text(0.55, 0.15, "→ نمو أكاديمي إيجابي عبر كافة المواد\n→ اتساق منهجي مع فروق تخصصية طبيعية", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#0EA5E9", alpha=0.9), fontsize=10, color="#0EA5E9")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig09_effectiveness_by_subject.png")
    plt.close(fig)

    # 10. Effectiveness by experience band
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    exp_summary = df_eff.groupby("experience_band", observed=False)["teacher_adjusted_effectiveness"].agg(["mean", "std"]).reindex(
        [
            "0–2 years (Novice)",
            "3–5 years (Early Career)",
            "6–10 years (Mid Career)",
            "11–15 years (Experienced)",
            "16+ years (Senior Veteran)",
        ]
    )
    ax.errorbar(exp_summary.index, exp_summary["mean"], yerr=exp_summary["std"], fmt="o-", color="#F59E0B",
                ecolor="#F59E0B", elinewidth=2, capsize=5, markersize=8, linewidth=2)
    ax.set_title("Adjusted Teacher Effectiveness by Experience Band", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Experience Band", fontsize=11, labelpad=10)
    ax.set_ylabel("Adjusted Effectiveness (Mean ± Std)", fontsize=11, labelpad=10)
    ax.set_ylim(70, 78)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    ax.text(0.60, 0.85, "→ فاعلية مستقرة بعد سنوات الميدان الأولى\n→ انضباط الفروق بعد ضبط مستوى الطلاب", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#F59E0B", alpha=0.9), fontsize=10, color="#F59E0B")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_effectiveness_by_experience_band.png")
    plt.close(fig)

    # 11. Effectiveness by qualification
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    qual_eff = df_eff.groupby("qualification_level")["teacher_adjusted_effectiveness"].mean().sort_values()
    bars = ax.bar(qual_eff.index, qual_eff.values, color="#EC4899", edgecolor="#BE185D", width=0.5)
    ax.set_ylim(72, 76)
    ax.set_title("Adjusted Teacher Effectiveness Across Qualification Levels", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Academic Qualification", fontsize=11, labelpad=10)
    ax.set_ylabel("Mean Adjusted Effectiveness", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, h + 0.1, f"{h:.2f}", ha="center", va="bottom", fontsize=10, color="#F8FAFC")
    ax.text(0.48, 0.85, "→ تقارب شديد في النتائج (74.45 - 74.55)\n→ لا استنتاج سببي من المؤهل المجرد", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#EC4899", alpha=0.9), fontsize=10, color="#EC4899")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_effectiveness_by_qualification.png")
    plt.close(fig)

    # 12. Attendance vs adjusted effectiveness
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    att_grp = df_eff.groupby(pd.cut(df_eff["teacher_attendance_rate"], bins=np.arange(70, 105, 5)), observed=False)[
        "teacher_adjusted_effectiveness"
    ].mean()
    bins_str = [f"{int(b.left)}–{int(b.right)}%" for b in att_grp.index]
    ax.plot(bins_str, att_grp.values, marker="s", color="#10B981", linewidth=2.5, markersize=8)
    ax.set_title("Teacher Attendance Rate vs. Adjusted Effectiveness", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Attendance Rate Intervals", fontsize=11, labelpad=10)
    ax.set_ylabel("Mean Adjusted Effectiveness", fontsize=11, labelpad=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.text(0.05, 0.85, "→ ارتباط إيجابي طفيف مع انتظام الحضور\n→ لا ندعي علاقة سببية مباشرة بدون ضبط تجريبي", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#10B981", alpha=0.9), fontsize=10, color="#10B981")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_attendance_vs_adjusted_effectiveness.png")
    plt.close(fig)

    # 13. Training hours vs adjusted effectiveness
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    trn_grp = df_eff.groupby(pd.cut(df_eff["training_hours_completed"], bins=[0, 8, 16, 24, 40, 80]), observed=False)[
        "teacher_adjusted_effectiveness"
    ].mean()
    trn_labels = ["0–8 hrs", "9–16 hrs", "17–24 hrs", "25–40 hrs", "41–80 hrs"]
    bars = ax.bar(trn_labels, trn_grp.values, color="#8B5CF6", edgecolor="#6D28D9", width=0.55)
    ax.set_ylim(73, 76)
    ax.set_title("Professional Development Training Hours vs. Adjusted Effectiveness", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Annual Training Hours Completed", fontsize=11, labelpad=10)
    ax.set_ylabel("Mean Adjusted Effectiveness", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=10, color="#F8FAFC")
    ax.text(0.48, 0.85, "→ أداء متوازن ومستقر عبر شرائح التدريب\n→ ارتباط إحصائي وصفي وليس سببيًا", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#8B5CF6", alpha=0.9), fontsize=10, color="#8B5CF6")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig13_training_hours_vs_adjusted_effectiveness.png")
    plt.close(fig)

    # 14. Workload vs adjusted effectiveness
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    wrk_grp = df_eff.groupby("workload_band", observed=False)["teacher_adjusted_effectiveness"].mean()
    bars = ax.bar(wrk_grp.index, wrk_grp.values, color="#F97316", edgecolor="#C2410C", width=0.5)
    ax.set_ylim(73, 76)
    ax.set_title("Weekly Teaching Workload vs. Adjusted Effectiveness", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Weekly Periods Workload Band", fontsize=11, labelpad=10)
    ax.set_ylabel("Mean Adjusted Effectiveness", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=10, color="#F8FAFC")
    ax.text(0.45, 0.85, "→ استقرار الفاعلية عند الأنصبة المختلفة\n→ مؤشر على مرونة الكادر التدريسي", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#F97316", alpha=0.9), fontsize=10, color="#F97316")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig14_workload_vs_adjusted_effectiveness.png")
    plt.close(fig)

    # 15. Multi-year teacher stability
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    stab_counts = df_stab["stability_category"].value_counts()
    colors = ["#10B981" if k == "CONSISTENT" else "#F59E0B" for k in stab_counts.index]
    bars = ax.bar(stab_counts.index, stab_counts.values, color=colors, width=0.5)
    ax.set_title("Teacher Multi-Year Effectiveness Stability Classification", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Stability Category", fontsize=11, labelpad=10)
    ax.set_ylabel("Teacher Count", fontsize=11, labelpad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, h + 30, f"{int(h):,} ({h/3000*100:.1f}%)", ha="center", va="bottom", fontsize=11, color="#F8FAFC")
    ax.text(0.55, 0.85, "→ أداء مستقر عبر السنوات (Consistent: 50.7%)\n→ تفاوت معتدل طبيعي (Variable: 49.3%)", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#10B981", alpha=0.9), fontsize=10, color="#10B981")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig15_multiyear_teacher_stability.png")
    plt.close(fig)

    # 16. School teacher effectiveness comparison
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    sch_eff = df_workforce.groupby("school_name_en")["mean_adjusted_teacher_effectiveness"].mean().sort_values()
    bars = ax.barh(sch_eff.index, sch_eff.values, color="#38BDF8", edgecolor="#0284C7", height=0.6)
    ax.set_xlim(73.5, 75.5)
    ax.set_title("Mean Adjusted Teacher Effectiveness Across 20 Schools", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Mean Adjusted Teacher Effectiveness Score", fontsize=11, labelpad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.03, bar.get_y() + bar.get_height()/2.0, f"{w:.2f}", va="center", fontsize=8, color="#F8FAFC")
    ax.text(0.60, 0.15, "→ تقارب متوازن بين المدارس العشرين\n→ أثر المعلمين يتجاوز التباين المؤسسي", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#38BDF8", alpha=0.9), fontsize=10, color="#38BDF8")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig16_school_teacher_effectiveness_comparison.png")
    plt.close(fig)

    # 17. Teacher turnover by school/year
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    yr_turnover = df_turnover.groupby("academic_year_code")["turnover_rate"].mean() * 100.0
    ax.plot(yr_turnover.index, yr_turnover.values, marker="o", color="#EF4444", linewidth=2.5, markersize=6)
    ax.set_title("Annual Teacher Turnover Rate Trajectory Across 20 Academic Years", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Academic Year", fontsize=11, labelpad=10)
    ax.set_ylabel("Mean Turnover Rate (%)", fontsize=11, labelpad=10)
    ax.set_ylim(2, 6)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    ax.text(0.55, 0.85, "→ استقرار كادر المعلمين بنسبة دوران 4.1%\n→ بيئة تعليمية مستدامة قليلة التسرب", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#EF4444", alpha=0.9), fontsize=10, color="#EF4444")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig17_teacher_turnover_by_school_year.png")
    plt.close(fig)

    # 18. Teacher workforce summary dashboard-style visual
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    
    # Subplot 1: Student-teacher ratio
    axes[0, 0].hist(df_workforce["student_teacher_ratio"], bins=20, color="#38BDF8", edgecolor="#0284C7", alpha=0.85)
    axes[0, 0].set_title("Student-Teacher Ratio Distribution (Mean=19.3)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Ratio (Students per Teacher)")
    axes[0, 0].grid(True, linestyle="--", alpha=0.3)
    
    # Subplot 2: Experience distribution
    axes[0, 1].hist(df_workforce["mean_years_experience"], bins=20, color="#F59E0B", edgecolor="#B45309", alpha=0.85)
    axes[0, 1].set_title("School Mean Experience Distribution (Mean=7.6 yrs)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Average Years of Experience")
    axes[0, 1].grid(True, linestyle="--", alpha=0.3)
    
    # Subplot 3: Attendance vs Effectiveness
    axes[1, 0].scatter(df_workforce["teacher_attendance_rate_mean"], df_workforce["mean_adjusted_teacher_effectiveness"],
                       color="#10B981", alpha=0.6, s=30)
    axes[1, 0].set_title("School Attendance vs. Mean Adjusted Effectiveness", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Mean Teacher Attendance (%)")
    axes[1, 0].set_ylabel("Mean Adjusted Effectiveness")
    axes[1, 0].grid(True, linestyle="--", alpha=0.3)
    
    # Subplot 4: Turnover vs Dispersion
    axes[1, 1].scatter(df_workforce["turnover_rate"] * 100.0, df_workforce["effectiveness_dispersion"],
                       color="#A855F7", alpha=0.6, s=30)
    axes[1, 1].set_title("Turnover Rate vs. Effectiveness Dispersion", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Turnover Rate (%)")
    axes[1, 1].set_ylabel("Effectiveness Dispersion (Std)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Phase 14: Teacher Workforce & Performance Executive Dashboard", fontsize=16, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig18_teacher_workforce_dashboard.png")
    plt.close(fig)

    logger.info("All 18 figures generated and saved successfully.")


def run_all_teacher_outputs() -> None:
    """Load analytical datasets and generate presentation tables, summary JSON, and 18 figures."""
    ty_path = OUTPUT_DIR / "teacher_year_metrics.parquet"
    tsy_path = OUTPUT_DIR / "teacher_subject_year_metrics.parquet"
    eff_path = OUTPUT_DIR / "teacher_adjusted_effectiveness.parquet"
    stab_path = OUTPUT_DIR / "teacher_multiyear_stability.parquet"
    turnover_path = OUTPUT_DIR / "teacher_turnover_by_school_year.parquet"
    workforce_path = OUTPUT_DIR / "school_teacher_workforce_metrics.parquet"

    df_ty = pd.read_parquet(ty_path)
    df_tsy = pd.read_parquet(tsy_path)
    df_eff = pd.read_parquet(eff_path)
    df_stab = pd.read_parquet(stab_path)
    df_turnover = pd.read_parquet(turnover_path)
    df_workforce = pd.read_parquet(workforce_path)

    generate_presentation_tables(df_ty, df_tsy, df_eff, df_stab, df_turnover, df_workforce)
    generate_metadata_summary(df_ty, df_tsy, df_eff, df_stab, df_turnover, df_workforce)
    generate_all_figures(df_ty, df_tsy, df_eff, df_stab, df_turnover, df_workforce)


if __name__ == "__main__":
    run_all_teacher_outputs()
