"""Behavior Fact Generator.
Generates student behavioral records, positive reinforcement events, disciplinary incidents,
and engagement ratings with controlled missingness.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any

def generate_behavior(
    df_enrollment: pd.DataFrame,
    cohort_tracking: Dict[str, Any],
    seed: int = 42008
) -> pd.DataFrame:
    """Generate Fact_Behavior for Term 1 and Term 2."""
    rng = np.random.default_rng(seed)
    
    enrollment_ids = df_enrollment["enrollment_id"].values
    latent_abilities = np.array([cohort_tracking["enrollment_latent_ability"][eid] for eid in enrollment_ids])
    
    behavior_records = []
    beh_id = 1
    
    for idx, eid in enumerate(enrollment_ids):
        theta = latent_abilities[idx]
        
        for term in (1, 2):
            # 82% of students have 0 disciplinary incidents
            if rng.random() < 0.82:
                disc_incidents = 0
                severe_incidents = 0
            else:
                disc_incidents = int(rng.integers(1, 6))
                severe_incidents = int(rng.integers(0, min(2, disc_incidents) + 1))
                
            positive_events = int(rng.poisson(lam=max(0.5, 2.5 + (1.2 * theta))))
            lates = int(rng.poisson(lam=max(0.2, 2.0 - (0.8 * theta))))
            
            # Engagement score
            eng_score = float(np.clip(75.0 + (10.0 * theta) + rng.normal(0, 8.0), 20.0, 99.0))
            
            # Composite behavior score
            beh_score = float(np.clip(95.0 - (8.0 * disc_incidents) - (12.0 * severe_incidents) + (2.0 * positive_events), 25.0, 100.0))
            
            # Controlled missingness: 3.5% MAR missing on classroom_engagement_score
            eng_val = None if rng.random() < 0.035 else round(eng_score, 1)
            
            behavior_records.append({
                "behavior_id": beh_id,
                "enrollment_id": int(eid),
                "term": term,
                "disciplinary_incidents": disc_incidents,
                "severe_incidents": severe_incidents,
                "positive_behavior_events": positive_events,
                "lateness_count": lates,
                "classroom_engagement_score": eng_val,
                "behavior_score": round(beh_score, 1),
            })
            beh_id += 1
            
    return pd.DataFrame(behavior_records)
