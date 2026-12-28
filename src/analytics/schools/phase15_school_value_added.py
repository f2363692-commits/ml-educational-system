"""Phase 15: School Value Added.
Computes value-added metrics for each school.
"""
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "school_analytics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def compute_school_value_added():
    enrollments = pd.read_parquet(PROJECT_ROOT / "data" / "raw" / "facts" / "fact_student_enrollment.parquet", columns=["enrollment_id", "school_id", "academic_year_id"])
    records = pd.read_parquet(PROJECT_ROOT / "data" / "raw" / "facts" / "fact_academic_records.parquet", columns=["enrollment_id", "term1_gpa", "final_gpa_score"])
    
    df = enrollments.merge(records, on="enrollment_id")
    
    # Predict expected final GPA based on term 1 GPA
    X = df[["term1_gpa"]].values
    y = df["final_gpa_score"].values
    
    model = Ridge(alpha=10.0)
    model.fit(X, y)
    df["expected_gpa"] = model.predict(X)
    df["residual"] = df["final_gpa_score"] - df["expected_gpa"]
    
    # Aggregate by school and year
    school_metrics = df.groupby(["school_id", "academic_year_id"]).agg(
        student_count=("enrollment_id", "count"),
        raw_residual_mean=("residual", "mean"),
        term1_gpa_mean=("term1_gpa", "mean"),
        final_gpa_mean=("final_gpa_score", "mean")
    ).reset_index()
    
    # Shrinkage (similar to teachers)
    k_shrinkage = 100.0
    school_metrics["shrinkage_weight"] = school_metrics["student_count"] / (school_metrics["student_count"] + k_shrinkage)
    school_metrics["shrunk_effect"] = school_metrics["shrinkage_weight"] * school_metrics["raw_residual_mean"]
    
    overall_mean = df["final_gpa_score"].mean()
    school_metrics["school_value_added"] = overall_mean + school_metrics["shrunk_effect"]
    
    out_path = OUTPUT_DIR / "school_value_added.parquet"
    school_metrics.to_parquet(out_path, index=False)
    logger.info(f"Saved: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

if __name__ == "__main__":
    compute_school_value_added()
