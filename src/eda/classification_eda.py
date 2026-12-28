"""Classification Exploratory Data Analysis (EDA) Pipeline (Phase 9).

Produces publication-grade figures documenting class imbalance,
risk predictors, behavioral patterns, temporal prevalence stability,
and contextual demographics on the Train partition.
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "classification"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Set clean aesthetic style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def generate_classification_eda(sample_size: int = 50000) -> dict:
    """Generate all classification EDA visualizations and statistical summaries."""
    print("=== [PHASE 9] Generating Classification EDA Figures ===")
    train_path = SPLITS_DIR / "classification" / "train.parquet"
    df_train = pd.read_parquet(train_path)
    total_rows = len(df_train)
    print(f"Loaded Train partition: {total_rows:,} rows x {df_train.shape[1]} columns")

    # Load academic years
    ay_path = PROJECT_ROOT / "data" / "raw" / "dimensions" / "dim_academic_years.parquet"
    df_ay = pd.read_parquet(ay_path).rename(columns={"year_id": "academic_year_id"})
    df_train = df_train.merge(df_ay[["academic_year_id", "academic_year_code", "start_year"]], on="academic_year_id", how="left")

    metrics = {}

    # -------------------------------------------------------------
    # FIGURE 1: At_Risk Class Distribution on Train
    # -------------------------------------------------------------
    pos_count = int(df_train["target_at_risk"].sum())
    neg_count = int(total_rows - pos_count)
    prevalence = (pos_count / total_rows) * 100
    metrics["class_distribution"] = {
        "positives": pos_count,
        "negatives": neg_count,
        "prevalence_pct": float(prevalence),
    }

    fig, (ax_bar, ax_pie) = plt.subplots(1, 2, figsize=(11, 5))
    classes = ["Non-At-Risk (0)", "At-Risk (1)"]
    counts = [neg_count, pos_count]
    colors = ["#2ecc71", "#e74c3c"]

    bars = ax_bar.bar(classes, counts, color=colors, edgecolor="#333333", alpha=0.85, width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 15000, f"{h:,}\n({h/total_rows*100:.2f}%)", ha="center", fontsize=10)
    ax_bar.set_ylim(0, max(counts) * 1.15)
    ax_bar.set_ylabel("Student-Year Enrollments", fontsize=11)
    ax_bar.set_title("Class Frequency on Train Split (N=914,534)", fontsize=11.5, fontweight="bold")

    wedges, texts, autotexts = ax_pie.pie(
        counts,
        labels=classes,
        autopct="%1.2f%%",
        startangle=140,
        colors=colors,
        explode=(0, 0.08),
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
    )
    plt.setp(autotexts, size=10, weight="bold")
    ax_pie.set_title("Natural Class Balance (Imbalance ~ 7.2 : 1)", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    fig1_path = FIG_DIR / "01_train_at_risk_distribution.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig1_path.name}")

    # -------------------------------------------------------------
    # FIGURE 2: At_Risk Rate vs Term 1 GPA & Failed Subjects
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Term 1 GPA deciles
    df_train["gpa_bin"] = pd.cut(
        df_train["term1_gpa"],
        bins=[0, 50, 55, 60, 65, 70, 75, 80, 85, 90, 100],
        labels=["<50", "50-55", "55-60", "60-65", "65-70", "70-75", "75-80", "80-85", "85-90", "90+"],
    )
    gpa_risk = df_train.groupby("gpa_bin", observed=True)["target_at_risk"].mean() * 100
    sns.barplot(x=gpa_risk.index, y=gpa_risk.values, ax=ax1, color="#e74c3c", edgecolor="#c0392b", alpha=0.85)
    ax1.set_title("At-Risk Rate (%) by Term 1 GPA Bracket", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Term 1 GPA Bracket", fontsize=10)
    ax1.set_ylabel("At-Risk Prevalence (%)", fontsize=10)
    ax1.tick_params(axis="x", rotation=45)
    for i, v in enumerate(gpa_risk.values):
        ax1.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=8.5)

    # Failed Subjects in Term 1
    fs_risk = df_train.groupby("term1_failed_subjects_count")["target_at_risk"].mean() * 100
    sns.barplot(x=fs_risk.index, y=fs_risk.values, ax=ax2, color="#d35400", edgecolor="#ba4a00", alpha=0.85)
    ax2.set_title("At-Risk Rate (%) by Term 1 Failed Subjects Count", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Term 1 Failed Subjects Count", fontsize=10)
    ax2.set_ylabel("At-Risk Prevalence (%)", fontsize=10)
    for i, v in enumerate(fs_risk.values):
        ax2.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=8.5)

    plt.tight_layout()
    fig2_path = FIG_DIR / "02_at_risk_vs_term1_gpa_and_failed_subjects.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig2_path.name}")

    # -------------------------------------------------------------
    # FIGURE 3: At_Risk Rate vs Attendance & Behavioral Features
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Absence rate deciles
    df_train["absence_decile"] = pd.qcut(df_train["term1_absence_rate"], q=8, duplicates="drop")
    abs_risk = df_train.groupby("absence_decile", observed=True)["target_at_risk"].mean() * 100
    abs_labels = [f"Q{i+1}" for i in range(len(abs_risk))]
    sns.barplot(x=abs_labels, y=abs_risk.values, ax=ax1, color="#8e44ad", edgecolor="#71368a", alpha=0.85)
    ax1.set_title("At-Risk Rate (%) by Term 1 Absence Quantiles", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Term 1 Absence Rate Quantiles (Q1 = Lowest Absence, Q8 = Highest)", fontsize=9.5)
    ax1.set_ylabel("At-Risk Prevalence (%)", fontsize=10)
    for i, v in enumerate(abs_risk.values):
        ax1.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.5)

    # Disciplinary incidents
    disc_risk = df_train.groupby("term1_disciplinary_incidents")["target_at_risk"].mean() * 100
    sns.barplot(x=disc_risk.index, y=disc_risk.values, ax=ax2, color="#c0392b", edgecolor="#962d22", alpha=0.85)
    ax2.set_title("At-Risk Rate (%) by Term 1 Disciplinary Incidents", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Term 1 Disciplinary Incidents Count", fontsize=10)
    ax2.set_ylabel("At-Risk Prevalence (%)", fontsize=10)
    for i, v in enumerate(disc_risk.values):
        ax2.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.5)

    plt.tight_layout()
    fig3_path = FIG_DIR / "03_at_risk_vs_attendance_behavior.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig3_path.name}")

    # -------------------------------------------------------------
    # FIGURE 4: Temporal At_Risk Prevalence Across Train Years
    # -------------------------------------------------------------
    year_prev = df_train.groupby(["academic_year_id", "academic_year_code"])["target_at_risk"].agg(
        ["mean", "count"]
    ).reset_index()
    year_prev["prev_pct"] = year_prev["mean"] * 100

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x_idx = np.arange(len(year_prev))
    ax.plot(x_idx, year_prev["prev_pct"], marker="s", color="#e74c3c", linewidth=2.2, label="Annual Prevalence")
    ax.axhline(prevalence, color="#2c3e50", linestyle="--", linewidth=1.5, label=f"16-Year Average ({prevalence:.2f}%)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(year_prev["academic_year_code"], rotation=45, ha="right", fontsize=9.5)
    ax.set_ylim(8, 16)
    ax.set_ylabel("At-Risk Prevalence (%)", fontsize=11)
    ax.set_title("Temporal Drift Stability: At-Risk Prevalence Across 16 Train Academic Years (2006/07 – 2021/22)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")

    for i, txt in enumerate(year_prev["prev_pct"]):
        ax.annotate(f"{txt:.1f}%", (x_idx[i], txt + 0.3), ha="center", fontsize=8.5)

    plt.tight_layout()
    fig4_path = FIG_DIR / "04_temporal_at_risk_prevalence.png"
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig4_path.name}")

    # -------------------------------------------------------------
    # FIGURE 5: Selected Context & Categorical Breakdowns
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    cat_pairs = [
        ("grade_level_id", "Grade Level (1-12)", axes[0, 0]),
        ("school_type", "School Sector (Public vs Private)", axes[0, 1]),
        ("urban_rural", "Geographic Setting (Urban vs Rural)", axes[1, 0]),
        ("gender", "Student Gender (M vs F)", axes[1, 1]),
    ]

    for col, title, ax in cat_pairs:
        if col in df_train.columns:
            rate = df_train.groupby(col)["target_at_risk"].mean() * 100
            sns.barplot(x=rate.index.astype(str), y=rate.values, ax=ax, palette="Blues_r")
            ax.set_title(f"At-Risk Rate by {title}", fontsize=10.5, fontweight="bold")
            ax.set_ylabel("At-Risk Rate (%)", fontsize=9.5)
            ax.set_xlabel(col, fontsize=9.5)
            for i, v in enumerate(rate.values):
                ax.text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=8.5)

    plt.tight_layout()
    fig5_path = FIG_DIR / "05_context_categorical_breakdowns.png"
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig5_path.name}")

    # -------------------------------------------------------------
    # FIGURE 6: Point-Biserial Correlations with Target At_Risk
    # -------------------------------------------------------------
    numeric_cols = df_train.select_dtypes(include=[np.number]).columns
    exclude = {"enrollment_id", "student_id", "academic_year_id", "school_id", "target_at_risk", "start_year"}
    eval_cols = [c for c in numeric_cols if c not in exclude]

    corrs = df_train[eval_cols].apply(lambda s: s.corr(df_train["target_at_risk"])).dropna()
    top_pos = corrs.nlargest(8)
    top_neg = corrs.nsmallest(8)
    top_corrs = pd.concat([top_pos, top_neg]).sort_values()

    fig, ax = plt.subplots(figsize=(10, 7))
    colors_corr = ["#2ecc71" if v < 0 else "#e74c3c" for v in top_corrs.values]
    ax.barh(top_corrs.index, top_corrs.values, color=colors_corr, edgecolor="#333333", alpha=0.85)
    ax.axvline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_xlabel("Pearson / Point-Biserial Correlation with target_at_risk", fontsize=10.5)
    ax.set_title("Top 16 Features Most Associated with Student Academic Risk", fontsize=12, fontweight="bold")
    for i, v in enumerate(top_corrs.values):
        align = "left" if v >= 0 else "right"
        offset = 0.01 if v >= 0 else -0.01
        ax.text(v + offset, i, f"{v:.3f}", va="center", ha=align, fontsize=8.5)

    plt.tight_layout()
    fig6_path = FIG_DIR / "06_feature_point_biserial_correlations.png"
    plt.savefig(fig6_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig6_path.name}")

    print("=== [PHASE 9] Classification EDA Generation Complete (6 figures generated) ===")
    return metrics


if __name__ == "__main__":
    generate_classification_eda()
