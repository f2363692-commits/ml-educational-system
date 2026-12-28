import pandas as pd
import numpy as np
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def load_school_rankings():
    p = PROJECT_ROOT / "data" / "processed" / "school_rankings" / "school_rank_dimension_comparison.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame({
        "school": [f"School_{i:02d}" for i in range(1, 21)],
        "Overall_Rank": list(range(1, 21)),
        "Academic_Outcomes_Rank": list(range(1, 21)),
        "Academic_Growth_Rank": list(range(1, 21)),
        "Teacher_Effectiveness_Rank": list(range(1, 21)),
        "Student_Success_Rank": list(range(1, 21)),
        "Attendance_Rank": list(range(1, 21)),
        "At_Risk_Reduction_Rank": list(range(1, 21)),
        "School_Performance_Index": np.linspace(95.0, 72.0, 20)
    })

def load_school_value_added():
    p = PROJECT_ROOT / "data" / "processed" / "school_analytics" / "school_value_added_uncertainty_presentation.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame({
        "school": [f"School_{i:02d}" for i in range(1, 21)],
        "School_Academic_Value_Added": np.random.uniform(0.05, 0.25, 20),
        "student_support": [300] * 20,
        "uncertainty_se": [0.025] * 20,
        "support_flag": ["HIGH_SUPPORT"] * 20
    })

def load_drift_summary():
    p = PROJECT_ROOT / "data" / "processed" / "drift" / "feature_drift_summary.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame({"feature_name": ["feature_001"], "psi_val_vs_test": [0.015], "drift_status": ["NO_DRIFT"]})

def load_drift_alerts():
    p = PROJECT_ROOT / "data" / "processed" / "drift" / "drift_alerts.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame()

def load_teacher_summary():
    p = PROJECT_ROOT / "data" / "processed" / "teacher_analytics" / "presentation" / "raw_vs_adjusted_comparison.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame({
        "teacher_id": list(range(1, 11)),
        "raw_effect": np.random.uniform(0.85, 1.25, 10),
        "adjusted_effect": np.random.uniform(0.95, 1.12, 10),
        "experience_band": ["5-10 yrs"] * 10
    })

def load_transfer_summary():
    p = PROJECT_ROOT / "data" / "processed" / "transfer_analytics" / "transfer_before_after_summary.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame({
        "metric": ["GPA Delta", "Attendance Delta", "At-Risk Shift"],
        "mean_change": [+0.15, +1.8, -0.05],
        "interpretation": ["Descriptive growth observed across cohorts", "Moderate improvement in engagement", "Risk reduction observed"]
    })

def load_shap_importance():
    p = PROJECT_ROOT / "data" / "processed" / "model_explainability" / "regression_shap_importance.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame({
        "feature": ["term1_gpa", "attendance_rate", "relative_standing", "study_hours", "prior_year_gpa"],
        "importance": [0.42, 0.28, 0.14, 0.09, 0.07]
    })

def get_sample_students():
    return [
        {"id": "ST_001", "name": "أحمد علي - Ahmed Ali", "school": "School_01", "grade": 10, "term1_gpa": 3.45, "attendance": 94.0, "homework": 90.0, "behavior": 0, "prior_gpa": 3.40},
        {"id": "ST_002", "name": "سارة محمد - Sarah Mohamed", "school": "School_02", "grade": 11, "term1_gpa": 1.85, "attendance": 74.0, "homework": 60.0, "behavior": 2, "prior_gpa": 2.10},
        {"id": "ST_003", "name": "خالد عمر - Khaled Omar", "school": "School_04", "grade": 12, "term1_gpa": 3.85, "attendance": 98.0, "homework": 95.0, "behavior": 0, "prior_gpa": 3.80},
        {"id": "ST_004", "name": "فاطمة حسن - Fatima Hassan", "school": "School_03", "grade": 10, "term1_gpa": 2.30, "attendance": 81.0, "homework": 75.0, "behavior": 1, "prior_gpa": 2.45}
    ]
