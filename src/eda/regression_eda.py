"""Regression Exploratory Data Analysis (EDA) Pipeline (Phase 9).

Produces publication-grade figures documenting target distributions,
predictor relationships, missingness structure, temporal trends,
and correlation patterns on the Train partition.
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "regression"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Set clean aesthetic style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def generate_regression_eda(sample_size: int = 25000) -> dict:
    """Generate all regression EDA visualizations and statistical summaries."""
    print("=== [PHASE 9] Generating Regression EDA Figures ===")
    train_path = SPLITS_DIR / "regression" / "train.parquet"
    df_train = pd.read_parquet(train_path)
    total_rows = len(df_train)
    print(f"Loaded Train partition: {total_rows:,} rows x {df_train.shape[1]} columns")

    # Reproducible subsample for scatter / hexbin visualizations
    np.random.seed(42)
    sample_indices = np.random.choice(total_rows, size=min(sample_size, total_rows), replace=False)
    df_sample = df_train.iloc[sample_indices].copy()

    # Load academic years to display readable year codes for temporal plots
    ay_path = PROJECT_ROOT / "data" / "raw" / "dimensions" / "dim_academic_years.parquet"
    df_ay = pd.read_parquet(ay_path).rename(columns={"year_id": "academic_year_id"})
    df_train = df_train.merge(df_ay[["academic_year_id", "academic_year_code", "start_year"]], on="academic_year_id", how="left")
    df_sample = df_sample.merge(df_ay[["academic_year_id", "academic_year_code", "start_year"]], on="academic_year_id", how="left")

    metrics = {}

    # -------------------------------------------------------------
    # FIGURE 1: Final GPA Target Distribution on Train
    # -------------------------------------------------------------
    fig, (ax_box, ax_hist) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [0.2, 0.8]}
    )
    gpa = df_train["target_final_gpa_score"]
    mean_val, median_val, std_val = gpa.mean(), gpa.median(), gpa.std()
    skew_val = gpa.skew()
    metrics["target_stats"] = {
        "mean": float(mean_val),
        "median": float(median_val),
        "std": float(std_val),
        "skewness": float(skew_val),
        "min": float(gpa.min()),
        "max": float(gpa.max()),
    }

    sns.boxplot(x=gpa, ax=ax_box, color="#3498db", fliersize=1.5)
    ax_box.axvline(mean_val, color="#e74c3c", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
    ax_box.axvline(median_val, color="#2ecc71", linestyle="-", linewidth=1.5, label=f"Median: {median_val:.2f}")
    ax_box.set(xlabel="", title="Target Distribution: Final GPA Score (Train Cohort, N=914,534)")
    ax_box.legend(loc="upper left")

    sns.histplot(gpa, bins=60, kde=True, ax=ax_hist, color="#2980b9", edgecolor="white", alpha=0.65)
    ax_hist.axvline(mean_val, color="#e74c3c", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.2f}")
    ax_hist.axvline(median_val, color="#2ecc71", linestyle="-", linewidth=1.5, label=f"Median: {median_val:.2f}")
    ax_hist.set_xlabel("Final GPA Score (0 - 100 Scale)", fontsize=11)
    ax_hist.set_ylabel("Student Count", fontsize=11)
    ax_hist.legend(loc="upper left")

    # Annotate stats box
    stats_text = (
        f"N = {total_rows:,}\n"
        f"Mean = {mean_val:.2f}\n"
        f"Std Dev = {std_val:.2f}\n"
        f"Median = {median_val:.2f}\n"
        f"Skewness = {skew_val:.3f}\n"
        f"Min = {gpa.min():.2f}\n"
        f"Max = {gpa.max():.2f}"
    )
    ax_hist.text(
        0.95, 0.95, stats_text, transform=ax_hist.transAxes,
        fontsize=10, verticalalignment="top", horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="#bdc3c7")
    )
    plt.tight_layout()
    fig1_path = FIG_DIR / "01_train_final_gpa_distribution.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig1_path.name}")

    # -------------------------------------------------------------
    # FIGURE 2: Term 1 GPA vs Final GPA Relationship
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 7))
    hb = ax.hexbin(
        df_sample["term1_gpa"],
        df_sample["target_final_gpa_score"],
        gridsize=55,
        cmap="YlGnBu",
        mincnt=1,
        bins="log",
    )
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Log10(Sample Density)", fontsize=10)

    # Linear fit line
    m, b = np.polyfit(df_sample["term1_gpa"], df_sample["target_final_gpa_score"], 1)
    corr_val = df_train["term1_gpa"].corr(df_train["target_final_gpa_score"])
    r2_val = corr_val ** 2
    x_range = np.linspace(df_sample["term1_gpa"].min(), df_sample["term1_gpa"].max(), 100)
    ax.plot(x_range, m * x_range + b, color="#e74c3c", linewidth=2.5, label=f"Fit Line: y = {m:.2f}x + {b:.2f}")

    ax.set_title(f"Term 1 GPA vs Final GPA (Pearson r = {corr_val:.3f}, R² = {r2_val:.3f})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Term 1 GPA (Cutoff Predictor)", fontsize=11)
    ax.set_ylabel("Final GPA Score (Target)", fontsize=11)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig2_path = FIG_DIR / "02_term1_gpa_vs_final_gpa.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig2_path.name}")

    # -------------------------------------------------------------
    # FIGURE 3: Missingness / Feature Quality Overview
    # -------------------------------------------------------------
    null_counts = df_train.isna().sum()
    null_pct = (null_counts / total_rows) * 100
    missing_feats = null_pct[null_pct > 0].sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    y_pos = np.arange(len(missing_feats))
    bars = ax.barh(y_pos, missing_feats.values, color="#e67e22", edgecolor="#d35400", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(missing_feats.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Missing Percentage (%) in Train Partition", fontsize=11)
    ax.set_title("Missing Value Distribution on Train Split (25 / 105 Predictors)", fontsize=12, fontweight="bold")

    # Add text labels on bars
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.5, bar.get_y() + bar.get_height() / 2, f"{width:.1f}%", va="center", fontsize=8.5)

    ax.set_xlim(0, max(missing_feats.values) + 8)
    plt.tight_layout()
    fig3_path = FIG_DIR / "03_missingness_overview.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig3_path.name}")

    # -------------------------------------------------------------
    # FIGURE 4: Temporal Target Trend by Academic Year
    # -------------------------------------------------------------
    year_stats = df_train.groupby(["academic_year_id", "academic_year_code"])["target_final_gpa_score"].agg(
        ["mean", "std", "count"]
    ).reset_index()

    fig, ax = plt.subplots(figsize=(12, 6))
    x_idx = np.arange(len(year_stats))
    ax.plot(x_idx, year_stats["mean"], marker="o", color="#2c3e50", linewidth=2, label="Mean Final GPA")
    ax.fill_between(
        x_idx,
        year_stats["mean"] - year_stats["std"],
        year_stats["mean"] + year_stats["std"],
        color="#3498db",
        alpha=0.2,
        label="±1 Std Dev",
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(year_stats["academic_year_code"], rotation=45, ha="right", fontsize=9.5)
    ax.set_ylim(60, 90)
    ax.set_ylabel("Final GPA Score", fontsize=11)
    ax.set_title("Temporal Stability: Final GPA Distribution Across 16 Train Academic Years (2006/07 – 2021/22)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig4_path = FIG_DIR / "04_temporal_gpa_trend.png"
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig4_path.name}")

    # -------------------------------------------------------------
    # FIGURE 5: Key Domain Feature Relationships with Final GPA
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    domain_pairs = [
        ("term1_homework_completion_rate", "Term 1 Homework Completion (%)", "#27ae60", axes[0, 0]),
        ("term1_attendance_rate", "Term 1 Attendance Rate (%)", "#8e44ad", axes[0, 1]),
        ("term1_behavior_score", "Term 1 Behavior Score", "#e67e22", axes[1, 0]),
        ("term1_unexcused_absences", "Term 1 Unexcused Absences Count", "#c0392b", axes[1, 1]),
    ]

    for col, lbl, color, ax in domain_pairs:
        if col in df_sample.columns:
            sub = df_sample.dropna(subset=[col, "target_final_gpa_score"])
            r = sub[col].corr(sub["target_final_gpa_score"])
            sns.regplot(
                data=sub,
                x=col,
                y="target_final_gpa_score",
                scatter_kws={"alpha": 0.15, "s": 12, "color": color},
                line_kws={"color": "#2c3e50", "linewidth": 2},
                ax=ax,
            )
            ax.set_title(f"{lbl} vs Final GPA (r = {r:.3f})", fontsize=10.5, fontweight="bold")
            ax.set_xlabel(lbl, fontsize=9.5)
            ax.set_ylabel("Final GPA Score", fontsize=9.5)

    plt.tight_layout()
    fig5_path = FIG_DIR / "05_key_domain_relationships.png"
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig5_path.name}")

    # -------------------------------------------------------------
    # FIGURE 6: Curated Correlation Matrix (Key Domain Predictors)
    # -------------------------------------------------------------
    curated_cols = [
        "target_final_gpa_score",
        "term1_gpa",
        "term1_homework_score_mean",
        "term1_attendance_rate",
        "term1_behavior_score",
        "term1_unexcused_absences",
        "term1_failed_subjects_count",
        "prior_year_final_gpa",
        "student_age_at_year_start",
        "term1_parent_app_engagement_index",
    ]
    avail_cols = [c for c in curated_cols if c in df_train.columns]
    corr_matrix = df_train[avail_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Curated Correlation Heatmap: Target & Key Predictive Indicators", fontsize=12, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9.5)
    plt.yticks(fontsize=9.5)
    plt.tight_layout()
    fig6_path = FIG_DIR / "06_correlation_matrix_curated.png"
    plt.savefig(fig6_path, dpi=300)
    plt.close()
    print(f"  Saved: {fig6_path.name}")

    print("=== [PHASE 9] Regression EDA Generation Complete (6 figures generated) ===")
    return metrics


if __name__ == "__main__":
    generate_regression_eda()
