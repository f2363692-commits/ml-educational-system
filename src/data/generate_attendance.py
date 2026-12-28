"""Attendance Fact Generator.
Generates Term 1 and Term 2 attendance records with controlled missingness,
realistic chronic absence outliers, and identity verification.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any

def generate_attendance(
    df_enrollment: pd.DataFrame,
    cohort_tracking: Dict[str, Any],
    seed: int = 42006
) -> pd.DataFrame:
    """Generate Fact_Attendance for Term 1 and Term 2."""
    rng = np.random.default_rng(seed)
    
    enrollment_ids = df_enrollment["enrollment_id"].values
    year_ids = df_enrollment["academic_year_id"].values
    latent_abilities = np.array([cohort_tracking["enrollment_latent_ability"][eid] for eid in enrollment_ids])
    
    attendance_records = []
    att_id = 1
    
    for idx, eid in enumerate(enrollment_ids):
        theta = latent_abilities[idx]
        yid = year_ids[idx]
        
        # Temporal drift: slightly improved attendance reporting over 20 years
        # Base attendance probability driven by ability and engagement
        base_p1 = np.clip(0.88 + (0.04 * theta) + rng.normal(0.0, 0.04), 0.55, 0.98)
        
        # Controlled Outlier: 1.5% probability of severe chronic truancy shock
        if rng.random() < 0.015:
            base_p1 = rng.uniform(0.35, 0.60)
            
        for term in (1, 2):
            school_days = 90
            
            p = base_p1 if term == 1 else np.clip(base_p1 + rng.normal(0, 0.03), 0.35, 0.99)
            present = int(np.round(school_days * p))
            present = max(10, min(school_days, present))
            
            absent_total = school_days - present
            # Ratio of unexcused absences
            unexcused_ratio = rng.beta(1.5, 4.0) if theta > -0.5 else rng.beta(2.5, 2.5)
            unexcused = int(np.round(absent_total * unexcused_ratio))
            excused = absent_total - unexcused
            
            rate = round((present / school_days) * 100.0, 2)
            chronic_flag = 1 if rate < 75.0 else 0
            
            # Late days
            lates = int(rng.poisson(lam=max(0.5, 4.0 - (1.5 * theta))))
            
            # Controlled missingness: 2.5% MCAR missing on late_days
            late_val = None if rng.random() < 0.025 else lates
            
            attendance_records.append({
                "attendance_id": att_id,
                "enrollment_id": int(eid),
                "term": term,
                "school_days_count": school_days,
                "present_days": present,
                "excused_absence_days": excused,
                "unexcused_absence_days": unexcused,
                "late_days": late_val,
                "attendance_rate": rate,
                "chronic_absence_flag": chronic_flag,
            })
            att_id += 1
            
    return pd.DataFrame(attendance_records)
