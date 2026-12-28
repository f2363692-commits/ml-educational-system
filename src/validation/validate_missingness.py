"""Phase 5 Comprehensive Missingness Validator.
Profiles NULL and NaN values for every column across all 23 tables.
Classifies missingness into Structural Null, Intended True Missing, Unexpected Missing, or Not Applicable.
Specifically verifies controlled missingness contracts in Attendance, Behavior, Parent Engagement, Teacher Performance, and Finance.
"""
import sqlite3
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any

# Explicitly approved missingness contracts
CONTROLLED_MISSINGNESS_SPEC = {
    ("Fact_Attendance", "late_days"): {
        "type": "Intended True Missing (MCAR)",
        "expected_pct_range": (1.5, 3.5),
        "description": "Administrative logging omission (~2.5% MCAR)"
    },
    ("Fact_Behavior", "classroom_engagement_score"): {
        "type": "Intended True Missing (MAR)",
        "expected_pct_range": (2.5, 4.5),
        "description": "Non-reported behavioral observation logs (~3.5% MAR)"
    },
    ("Fact_Parent_Engagement", "notification_response_rate"): {
        "type": "Intended True Missing (MAR)",
        "expected_pct_range": (3.0, 5.0),
        "description": "Rural / non-app families without smartphone notifications (~4.0% MAR)"
    },
    ("Fact_Teacher_Performance", "training_hours_completed"): {
        "type": "Intended True Missing (MCAR)",
        "expected_pct_range": (1.0, 3.0),
        "description": "Professional development self-reporting gap (~2.0% MCAR)"
    },
    ("Fact_Finance", "payment_date"): {
        "type": "Dual (Structural Null + Intended True Missing)",
        "expected_pct_range": (1.5, 3.0),
        "description": "Structural null when unpaid (paid_amount==0); True missing (2% MCAR) when paid"
    },
    ("Fact_Student_Enrollment", "withdrawal_date"): {
        "type": "Structural Null (Not Applicable for Non-Withdrawn)",
        "expected_pct_range": (94.0, 98.0),
        "description": "Structural null when promotion_status != 'Withdrawn'"
    },
    ("Fact_Academic_Records", "annual_class_rank"): {
        "type": "Structural Null (Phase 16 Analytics Placeholder)",
        "expected_pct_range": (99.0, 100.0),
        "description": "Reserved analytical column, unpopulated per Phase 4B Analytics Boundary"
    },
}

def audit_missingness(db_path: Path) -> List[Dict[str, Any]]:
    """Profile null values for every column across all tables in the SQLite database."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    
    # Get all tables
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    tables = [r[0] for r in cur.fetchall()]
    
    profile_rows = []
    
    for table in tables:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        total_rows = cur.fetchone()[0]
        
        cur.execute(f"PRAGMA table_info({table})")
        columns_info = cur.fetchall()
        
        for col_tuple in columns_info:
            col_name = col_tuple[1]
            col_type = col_tuple[2]
            is_not_null = bool(col_tuple[3])
            is_pk = bool(col_tuple[5])
            
            if total_rows == 0:
                null_count = 0
                null_pct = 0.0
            else:
                cur.execute(f"SELECT COUNT(*) FROM {table} WHERE {col_name} IS NULL")
                null_count = cur.fetchone()[0]
                null_pct = round((null_count / total_rows) * 100.0, 4)
                
            # Classify missingness
            key = (table, col_name)
            if null_count == 0:
                missing_type = "Not Applicable (Zero Nulls)"
                status = "PASS"
                notes = "Complete data (100% non-null)"
            elif key in CONTROLLED_MISSINGNESS_SPEC:
                spec = CONTROLLED_MISSINGNESS_SPEC[key]
                missing_type = spec["type"]
                min_p, max_p = spec["expected_pct_range"]
                if min_p <= null_pct <= max_p:
                    status = "PASS (CONTROLLED)"
                else:
                    status = "WARN (OUTSIDE_ENVELOPE)"
                notes = spec["description"]
            elif is_pk or col_name.endswith("_id") or col_name in ["final_gpa_score", "at_risk"]:
                missing_type = "Unexpected Missing (CRITICAL)"
                status = "FAIL"
                notes = "Critical key or target variable contains forbidden nulls!"
            else:
                missing_type = "Unexpected Missing (MAJOR)"
                status = "FAIL"
                notes = "Uncontrolled null values in production table"
                
            profile_rows.append({
                "table_name": table,
                "column_name": col_name,
                "data_type": col_type,
                "total_rows": total_rows,
                "null_count": null_count,
                "null_percentage": null_pct,
                "missingness_classification": missing_type,
                "status": status,
                "contract_notes": notes
            })
            
    conn.close()
    return profile_rows

def audit_finance_missingness_details(db_path: Path) -> Dict[str, Any]:
    """Perform detailed breakdown of Fact_Finance structural nulls vs true missing dates."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    
    # 1. Total finance rows
    cur.execute("SELECT COUNT(*) FROM Fact_Finance")
    total_fin = cur.fetchone()[0]
    
    # 2. Structural nulls: paid_amount == 0.0 with payment_date IS NULL
    cur.execute("SELECT COUNT(*) FROM Fact_Finance WHERE paid_amount == 0.0 AND payment_date IS NULL")
    struct_nulls = cur.fetchone()[0]
    
    # 3. Structural non-null violation: paid_amount == 0.0 with payment_date IS NOT NULL
    cur.execute("SELECT COUNT(*) FROM Fact_Finance WHERE paid_amount == 0.0 AND payment_date IS NOT NULL")
    struct_violations = cur.fetchone()[0]
    
    # 4. Total paid records
    cur.execute("SELECT COUNT(*) FROM Fact_Finance WHERE paid_amount > 0.0")
    total_paid = cur.fetchone()[0]
    
    # 5. True missing: paid_amount > 0.0 but payment_date IS NULL
    cur.execute("SELECT COUNT(*) FROM Fact_Finance WHERE paid_amount > 0.0 AND payment_date IS NULL")
    true_missing = cur.fetchone()[0]
    
    true_missing_pct_paid = round((true_missing / total_paid) * 100.0, 4) if total_paid > 0 else 0.0
    
    conn.close()
    
    return {
        "total_finance_records": total_fin,
        "structural_null_count": struct_nulls,
        "structural_null_pct_overall": round((struct_nulls / total_fin) * 100.0, 4),
        "structural_violations_count": struct_violations,
        "total_paid_records": total_paid,
        "true_missing_count": true_missing,
        "true_missing_pct_among_paid": true_missing_pct_paid,
        "total_null_payment_dates": struct_nulls + true_missing,
        "overall_null_pct": round(((struct_nulls + true_missing) / total_fin) * 100.0, 4),
        "status": "PASS" if struct_violations == 0 and 1.5 <= true_missing_pct_paid <= 2.5 else "WARN"
    }

if __name__ == "__main__":
    db = Path(__file__).resolve().parents[2] / "database/educational_system.db"
    res = audit_missingness(db)
    df = pd.DataFrame(res)
    out_csv = Path(__file__).resolve().parents[2] / "data/validation/tables/missingness_profile.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Missingness profiling completed. Saved to {out_csv}")
    
    print("\nColumns with Null Values:")
    null_cols = df[df["null_count"] > 0]
    print(null_cols[["table_name", "column_name", "null_count", "null_percentage", "missingness_classification", "status"]])
    
    print("\nFinance Detailed Audit:")
    fin_details = audit_finance_missingness_details(db)
    for k, v in fin_details.items():
        print(f"  {k:30s}: {v}")
