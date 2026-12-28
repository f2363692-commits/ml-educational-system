"""Finance Fact Generator.
Generates tuition billing, payment status, discounts, and hardship flags per term.
Maintains logical accounting identities and explicitly distinguishes:
A. Structural / Not Applicable Nulls (when paid_amount == 0.0, no transaction occurred)
B. True Missingness / Recording Failures (when paid_amount > 0.0, but payment_date is omitted)
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple

def generate_finance(
    df_enrollment: pd.DataFrame,
    df_schools: pd.DataFrame,
    cohort_tracking: Dict[str, Any],
    seed: int = 42010,
    audit_output_path: Path = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate Fact_Finance for Term 1 and Term 2 with explicit missingness semantics."""
    rng = np.random.default_rng(seed)
    
    school_type_map = df_schools.set_index("school_id")["school_type"].to_dict()
    
    enrollment_ids = df_enrollment["enrollment_id"].values
    school_ids = df_enrollment["school_id"].values
    year_ids = df_enrollment["academic_year_id"].values
    latent_abilities = np.array([cohort_tracking["enrollment_latent_ability"][eid] for eid in enrollment_ids])
    
    finance_records = []
    fin_id = 1
    
    structural_null_count = 0
    true_missing_count = 0
    total_paid_count = 0
    total_unpaid_count = 0
    
    for idx, eid in enumerate(enrollment_ids):
        sid = int(school_ids[idx])
        yid = int(year_ids[idx])
        y_cal = 2006 + (yid - 1)
        sch_type = school_type_map.get(sid, "Public")
        theta = latent_abilities[idx]
        
        # Public tuition is nominal ($200); Private is higher ($1200)
        base_tuition = 1200.0 if sch_type == "Private" else 200.0
        
        for term in (1, 2):
            tuition = base_tuition * 0.50 # per term
            
            # Merit / hardship discount (12% receive discounts)
            has_discount = (rng.random() < 0.12)
            discount = float(np.round(tuition * rng.uniform(0.15, 0.40), 1)) if has_discount else 0.0
            net_due = tuition - discount
            
            # Payment behavior & financial hardship
            hardship = 1 if (theta < -0.8 and rng.random() < 0.25) else (1 if rng.random() < 0.06 else 0)
            
            if hardship == 1:
                paid = float(np.round(net_due * rng.uniform(0.0, 0.45), 1))
                status = "Unpaid" if paid == 0.0 else "Partially_Paid"
            else:
                if rng.random() < 0.78:
                    paid = net_due
                    status = "Fully_Paid"
                else:
                    paid = float(np.round(net_due * rng.uniform(0.50, 0.90), 1))
                    status = "Partially_Paid"
                    
            balance = round(max(0.0, net_due - paid), 1)
            
            # EXPLICIT MISSINGNESS SEMANTICS:
            # 1. Structural Null: No payment occurred -> payment_date is structurally not applicable
            # 2. True Missing: Payment occurred, but administrative record is missing (2.0% MCAR)
            if paid == 0.0:
                p_date = None
                structural_null_count += 1
                total_unpaid_count += 1
            else:
                total_paid_count += 1
                if rng.random() < 0.020:
                    # True recording failure
                    p_date = None
                    true_missing_count += 1
                else:
                    p_month = "10" if term == 1 else "03"
                    p_date = f"{y_cal if term == 1 else y_cal+1}-{p_month}-15"
            
            finance_records.append({
                "finance_id": fin_id,
                "enrollment_id": int(eid),
                "term": term,
                "tuition_due": round(tuition, 1),
                "discount_amount": round(discount, 1),
                "net_tuition_due": round(net_due, 1),
                "paid_amount": round(paid, 1),
                "balance_remaining": balance,
                "payment_status": status,
                "payment_date": p_date,
                "installments_count": 2 if sch_type == "Private" else 1,
                "financial_hardship_flag": hardship,
            })
            fin_id += 1
            
    df_finance = pd.DataFrame(finance_records)
    
    finance_audit = {
        "total_finance_records": len(df_finance),
        "total_paid_records": total_paid_count,
        "total_unpaid_records": total_unpaid_count,
        "structural_null_count": structural_null_count,
        "structural_null_rate_overall": float(structural_null_count / len(df_finance) * 100.0),
        "true_missing_count": true_missing_count,
        "true_missing_rate_among_paid": float(true_missing_count / max(1, total_paid_count) * 100.0),
        "true_missing_rate_overall": float(true_missing_count / len(df_finance) * 100.0),
    }
    
    if audit_output_path:
        with open(audit_output_path, "w", encoding="utf-8") as f:
            json.dump(finance_audit, f, indent=2)
            
    return df_finance, finance_audit
