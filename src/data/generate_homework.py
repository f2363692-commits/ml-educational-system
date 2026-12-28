"""Homework Fact Generator.
Generates Student-Subject-Term homework submissions, completion rates, and scores.
Enforces logical submission boundaries and controlled homework disconnect outliers.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any

def generate_homework(
    df_assessments: pd.DataFrame,
    cohort_tracking: Dict[str, Any],
    seed: int = 42007
) -> pd.DataFrame:
    """Generate Fact_Homework aligned with subject assessments."""
    rng = np.random.default_rng(seed)
    
    # We generate one homework record for every subject assessment
    enrollment_ids = df_assessments["enrollment_id"].values
    subject_ids = df_assessments["subject_id"].values
    terms = df_assessments["term"].values
    scores = df_assessments["term_total_score"].values
    
    homework_records = []
    
    for i in range(len(df_assessments)):
        eid = int(enrollment_ids[i])
        sub_id = int(subject_ids[i])
        term = int(terms[i])
        exam_score = float(scores[i])
        
        assigned = int(rng.integers(12, 22))
        
        # Base submission probability correlated with academic score
        base_sub_p = np.clip((exam_score / 100.0) + rng.normal(0.08, 0.08), 0.20, 1.0)
        
        # Controlled Outlier: 3% homework disconnect (high exam score, but neglects homework)
        if exam_score > 75.0 and rng.random() < 0.03:
            base_sub_p = rng.uniform(0.15, 0.35)
            
        submitted = int(np.round(assigned * base_sub_p))
        submitted = max(0, min(assigned, submitted))
        
        # Late submissions
        max_lates = min(submitted, int(np.ceil(submitted * 0.40)))
        lates = int(rng.integers(0, max_lates + 1)) if max_lates > 0 else 0
        
        # Homework score correlated with exam score
        hw_score = np.clip(exam_score + rng.normal(3.0, 6.0), 10.0, 100.0)
        
        comp_rate = round((submitted / assigned) * 100.0, 2)
        
        homework_records.append({
            "homework_id": i + 1,
            "enrollment_id": eid,
            "subject_id": sub_id,
            "term": term,
            "assignments_assigned": assigned,
            "assignments_submitted": submitted,
            "late_submissions": lates,
            "average_score": round(hw_score, 1),
            "completion_rate": comp_rate,
        })
        
    return pd.DataFrame(homework_records)
