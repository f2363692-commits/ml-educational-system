"""Multi-Year Teacher Stability and Consistency Analysis Module.
Calculates longitudinal consistency, variance, and trajectory across academic years.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "teacher_analytics"


def compute_teacher_stability(df_eff: pd.DataFrame) -> pd.DataFrame:
    """Compute multi-year stability metrics for all unique teachers."""
    logger.info("Computing multi-year teacher stability and consistency...")

    def get_trend_slope(group: pd.DataFrame) -> float:
        if len(group) < 3:
            return 0.0
        x = group["academic_year_id"].values
        y = group["teacher_adjusted_effectiveness"].values
        x_centered = x - np.mean(x)
        denom = np.sum(x_centered**2)
        if denom == 0:
            return 0.0
        return float(np.sum(x_centered * (y - np.mean(y))) / denom)

    # Aggregations per teacher
    records = []
    for teacher_id, grp in df_eff.groupby("teacher_id"):
        n_years = len(grp)
        mean_eff = float(grp["teacher_adjusted_effectiveness"].mean())
        std_eff = float(grp["teacher_adjusted_effectiveness"].std()) if n_years > 1 else 0.0
        min_eff = float(grp["teacher_adjusted_effectiveness"].min())
        max_eff = float(grp["teacher_adjusted_effectiveness"].max())
        eff_range = max_eff - min_eff
        trend_slope = get_trend_slope(grp)

        # Profile attributes from latest year
        latest = grp.sort_values("academic_year_id").iloc[-1]

        # Stability classification
        if n_years < 3:
            stability_category = "INSUFFICIENT_HISTORY"
        elif std_eff <= 1.60:
            stability_category = "CONSISTENT"
        else:
            stability_category = "VARIABLE"

        records.append(
            {
                "teacher_id": teacher_id,
                "teacher_code": latest["teacher_code"],
                "gender": latest["gender"],
                "qualification_level": latest["qualification_level"],
                "specialization": latest["specialization"],
                "years_experience_latest": latest["years_experience"],
                "experience_band_latest": latest["experience_band"],
                "school_id_latest": latest["school_id"],
                "school_code_latest": latest["school_code"],
                "school_name_latest": latest["school_name_en"],
                "governorate_latest": latest["governorate"],
                "active_years_count": n_years,
                "mean_adjusted_effectiveness": round(mean_eff, 4),
                "std_adjusted_effectiveness": round(std_eff, 4),
                "min_adjusted_effectiveness": round(min_eff, 4),
                "max_adjusted_effectiveness": round(max_eff, 4),
                "effectiveness_range": round(eff_range, 4),
                "effectiveness_trend_slope": round(trend_slope, 4),
                "stability_category": stability_category,
            }
        )

    df_stab = pd.DataFrame(records)
    logger.info(
        f"Computed stability for {len(df_stab):,} teachers: "
        f"Consistent={sum(df_stab['stability_category'] == 'CONSISTENT')}, "
        f"Variable={sum(df_stab['stability_category'] == 'VARIABLE')}, "
        f"Insufficient History={sum(df_stab['stability_category'] == 'INSUFFICIENT_HISTORY')}."
    )
    return df_stab


def run_teacher_stability_pipeline() -> pd.DataFrame:
    """Load adjusted effectiveness, compute multi-year stability, and persist."""
    eff_path = OUTPUT_DIR / "teacher_adjusted_effectiveness.parquet"
    if not eff_path.exists():
        from src.analytics.teachers.adjusted_effectiveness import run_adjusted_effectiveness_pipeline
        df_eff = run_adjusted_effectiveness_pipeline()
    else:
        df_eff = pd.read_parquet(eff_path)

    df_stab = compute_teacher_stability(df_eff)
    out_path = OUTPUT_DIR / "teacher_multiyear_stability.parquet"
    df_stab.to_parquet(out_path, index=False)
    logger.info(f"Saved: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return df_stab


if __name__ == "__main__":
    run_teacher_stability_pipeline()
