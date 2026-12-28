"""Adjusted Teacher Effectiveness and Value-Added Modeling.
Implements pre-assignment baseline adjustment, empirical shrinkage, and rank shift analysis.
"""

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "teacher_analytics"


def compute_adjusted_effectiveness(df: pd.DataFrame, k_shrinkage: float = 25.0) -> pd.DataFrame:
    """Compute baseline-adjusted, shrunk teacher effectiveness across teacher-years."""
    logger.info("Computing starting-level adjusted teacher effectiveness...")
    df_eff = df.copy()

    # 1. Prepare features for expected outcome model
    # Target: subject_annual_average (observed outcome)
    y = df_eff["subject_annual_average"].values

    # Predictors: starting level (subject_term1_average), institutional context, teacher background
    feature_cols = [
        "subject_term1_average",
        "years_experience",
        "weekly_periods_sum",
        "teacher_attendance_rate",
    ]
    categorical_cols = [
        "school_id",
        "academic_year_id",
        "qualification_level",
        "specialization",
    ]

    # One-hot encode context
    X_num = df_eff[feature_cols].copy()
    X_cat = pd.get_dummies(df_eff[categorical_cols].astype(str), drop_first=True)
    X = pd.concat([X_num, X_cat], axis=1).values

    # 2. Fit Ridge Regression baseline adjustment model
    model = Ridge(alpha=10.0)
    model.fit(X, y)
    expected_outcome = model.predict(X)
    raw_residual = y - expected_outcome

    df_eff["expected_outcome"] = np.round(expected_outcome, 4)
    df_eff["observed_outcome"] = np.round(y, 4)
    df_eff["raw_residual"] = np.round(raw_residual, 4)

    # 3. Empirical Bayes / Reliability Shrinkage
    # Shrunk effect pulls small-sample estimates toward 0 (the population average residual)
    student_count = df_eff["student_count"].values
    shrinkage_weight = student_count / (student_count + k_shrinkage)
    shrunk_effect = shrinkage_weight * raw_residual

    df_eff["shrinkage_weight"] = np.round(shrinkage_weight, 4)
    df_eff["shrunk_effect"] = np.round(shrunk_effect, 4)

    # 4. Standardized adjusted effectiveness score (anchored to population mean outcome)
    overall_mean = float(np.mean(y))
    teacher_adjusted_effectiveness = overall_mean + shrunk_effect
    df_eff["teacher_adjusted_effectiveness"] = np.round(teacher_adjusted_effectiveness, 4)

    # 5. Effectiveness category based on standard deviations from mean
    eff_std = float(np.std(teacher_adjusted_effectiveness))
    z_score = (teacher_adjusted_effectiveness - overall_mean) / (eff_std if eff_std > 0 else 1.0)
    df_eff["effectiveness_z_score"] = np.round(z_score, 4)

    conditions = [
        z_score >= 1.5,
        (z_score >= 0.5) & (z_score < 1.5),
        (z_score >= -0.5) & (z_score < 0.5),
        (z_score >= -1.5) & (z_score < -0.5),
        z_score < -1.5,
    ]
    labels = [
        "Well Above Expected",
        "Above Expected",
        "As Expected",
        "Below Expected",
        "Well Below Expected",
    ]
    df_eff["effectiveness_tier"] = np.select(conditions, labels, default="As Expected")

    # 6. Rank Percentiles (computed within each academic year for temporal consistency)
    df_eff["raw_rank_percentile"] = (
        df_eff.groupby("academic_year_id")["subject_annual_average"]
        .rank(pct=True)
        .mul(100.0)
        .round(2)
    )
    df_eff["adjusted_rank_percentile"] = (
        df_eff.groupby("academic_year_id")["teacher_adjusted_effectiveness"]
        .rank(pct=True)
        .mul(100.0)
        .round(2)
    )
    df_eff["rank_shift"] = (
        df_eff["adjusted_rank_percentile"] - df_eff["raw_rank_percentile"]
    ).round(2)

    logger.info(
        f"Computed adjusted effectiveness: Mean={df_eff['teacher_adjusted_effectiveness'].mean():.2f}, "
        f"Std={df_eff['teacher_adjusted_effectiveness'].std():.2f}, "
        f"Mean Rank Shift Abs={df_eff['rank_shift'].abs().mean():.2f} percentiles."
    )
    return df_eff


def run_adjusted_effectiveness_pipeline() -> pd.DataFrame:
    """Load teacher-year metrics, execute adjustment, and persist artifact."""
    ty_path = OUTPUT_DIR / "teacher_year_metrics.parquet"
    if not ty_path.exists():
        from src.analytics.teachers.build_teacher_metrics import run_teacher_metrics_pipeline
        df_ty, _ = run_teacher_metrics_pipeline()
    else:
        df_ty = pd.read_parquet(ty_path)

    df_eff = compute_adjusted_effectiveness(df_ty)

    out_path = OUTPUT_DIR / "teacher_adjusted_effectiveness.parquet"
    df_eff.to_parquet(out_path, index=False)
    logger.info(f"Saved: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return df_eff


if __name__ == "__main__":
    run_adjusted_effectiveness_pipeline()
