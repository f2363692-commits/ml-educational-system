"""Parent Engagement Fact Generator.
Generates parent portal interactions, conference meeting attendance,
and alert response metrics with authentic 20-year digital adoption drift.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any

def generate_parent_engagement(
    df_enrollment: pd.DataFrame,
    cohort_tracking: Dict[str, Any],
    seed: int = 42009
) -> pd.DataFrame:
    """Generate Fact_Parent_Engagement with historical technological drift."""
    rng = np.random.default_rng(seed)
    
    enrollment_ids = df_enrollment["enrollment_id"].values
    year_ids = df_enrollment["academic_year_id"].values
    latent_abilities = np.array([cohort_tracking["enrollment_latent_ability"][eid] for eid in enrollment_ids])
    
    parent_records = []
    parent_id = 1
    
    for idx, eid in enumerate(enrollment_ids):
        theta = latent_abilities[idx]
        yid = int(year_ids[idx]) # 1 to 20
        
        # Temporal Drift: digital adoption scaling from 2006 to 2025
        # Year 1 (2006): mean logins ~ 1.5
        # Year 20 (2025): mean logins ~ 14.5
        year_tech_factor = 1.0 + (yid - 1) * 0.65
        
        for term in (1, 2):
            base_logins = rng.negative_binomial(n=2, p=0.45)
            logins = int(np.round(base_logins * year_tech_factor + max(0, 1.5 * theta)))
            
            days_since = int(rng.integers(1, 45)) if logins > 0 else int(rng.integers(45, 120))
            
            meetings_sched = 3
            # Most parents attend 1, 2, or 3 meetings
            att_prob = np.clip(0.65 + (0.05 * theta), 0.30, 0.95)
            attended = int(rng.binomial(n=meetings_sched, p=att_prob))
            
            resp_rate = float(np.clip(60.0 + (8.0 * theta) + (yid * 0.8) + rng.normal(0, 10.0), 15.0, 100.0))
            
            # Controlled missingness: 4.0% MAR (rural/non-smartphone families without app notifications)
            resp_val = None if rng.random() < 0.04 else round(resp_rate, 1)
            
            app_index = float(np.clip((logins * 3.5) + (resp_rate * 0.5) + rng.normal(0, 5), 10.0, 100.0))
            contacts = int(rng.poisson(lam=max(0.3, 1.8 - (0.4 * theta))))
            
            parent_records.append({
                "parent_engagement_id": parent_id,
                "enrollment_id": int(eid),
                "term": term,
                "parent_login_count": logins,
                "days_since_last_parent_login": days_since,
                "meeting_attendance_count": attended,
                "meetings_scheduled_count": meetings_sched,
                "notification_response_rate": resp_val,
                "parent_app_engagement_index": round(app_index, 1),
                "school_contact_count": contacts,
            })
            parent_id += 1
            
    return pd.DataFrame(parent_records)
