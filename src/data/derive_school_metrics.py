"""School-Year Macro Metrics Derivation Module.
Aggregates student outcomes, attendance, teacher staffing, and value-added
to produce Fact_School_Year_Metrics for all 20 schools across 20 years (400 rows).
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

def derive_school_year_metrics(
    df_enrollment: pd.DataFrame,
    df_academic_records: pd.DataFrame,
    df_attendance: pd.DataFrame,
    df_homework: pd.DataFrame,
    df_schools: pd.DataFrame,
    num_years: int = 20,
    school_year_hw_rates: Dict[Tuple[int, int], float] = None
) -> pd.DataFrame:
    """Aggregate school-level annual metrics, value-added, and composite performance index."""
    school_ids = df_schools["school_id"].values
    
    # Merge enrollment with academic records
    df_student_annual = df_enrollment.merge(df_academic_records, on="enrollment_id")
    
    # Merge attendance (term 1 and 2 mean)
    att_mean = df_attendance.groupby("enrollment_id")["attendance_rate"].mean().reset_index()
    df_student_annual = df_student_annual.merge(att_mean, on="enrollment_id", how="left")
    
    # Merge homework if DataFrame provided
    if df_homework is not None:
        hw_mean = df_homework.groupby("enrollment_id")["completion_rate"].mean().reset_index()
        df_student_annual = df_student_annual.merge(hw_mean, on="enrollment_id", how="left")
    
    metrics_records = []
    metric_id = 1
    
    for yid in range(1, num_years + 1):
        for sid in school_ids:
            school_year_data = df_student_annual[
                (df_student_annual["school_id"] == sid) & 
                (df_student_annual["academic_year_id"] == yid)
            ]
            
            student_count = len(school_year_data)
            teacher_count = max(8, int(np.ceil(student_count / 26))) if student_count > 0 else 10
            st_ratio = round(student_count / teacher_count, 1) if teacher_count > 0 else 25.0
            
            if student_count > 0:
                avg_t1_gpa = round(float(school_year_data["term1_gpa"].mean()), 2)
                avg_final_gpa = round(float(school_year_data["final_gpa_score"].mean()), 2)
                pass_rate = round(float((school_year_data["annual_passed"] == 1).mean() * 100.0), 1)
                excellence_rate = round(float((school_year_data["final_gpa_score"] >= 90.0).mean() * 100.0), 1)
                at_risk_rate = round(float((school_year_data["at_risk"] == 1).mean() * 100.0), 1)
                repeat_rate = round(float((school_year_data["promotion_status"] == "Repeated").mean() * 100.0), 1)
                withdraw_rate = round(float((school_year_data["promotion_status"] == "Withdrawn").mean() * 100.0), 1)
                att_rate = round(float(school_year_data["attendance_rate"].mean()), 1)
                if df_homework is not None:
                    hw_rate = round(float(school_year_data["completion_rate"].mean()), 1)
                elif school_year_hw_rates and (sid, yid) in school_year_hw_rates:
                    hw_rate = school_year_hw_rates[(sid, yid)]
                else:
                    hw_rate = 78.0
                
                # Value added: growth from Term 1 to Final GPA beyond baseline
                va_score = round(avg_final_gpa - avg_t1_gpa + ((pass_rate - 85.0) * 0.1), 2)
                
                # Composite performance index
                perf_idx = round(np.clip(
                    (avg_final_gpa * 0.40) + 
                    (pass_rate * 0.25) + 
                    (att_rate * 0.15) + 
                    (hw_rate * 0.10) + 
                    (max(0, 100 - at_risk_rate * 3) * 0.10),
                    30.0, 98.0
                ), 1)
            else:
                avg_t1_gpa = 72.0
                avg_final_gpa = 73.0
                pass_rate = 85.0
                excellence_rate = 10.0
                at_risk_rate = 12.0
                repeat_rate = 8.0
                withdraw_rate = 4.0
                att_rate = 88.0
                hw_rate = 78.0
                va_score = 0.5
                perf_idx = 75.0
                
            # Performance Tier
            if perf_idx >= 88.0:
                tier = "A+"
            elif perf_idx >= 80.0:
                tier = "A"
            elif perf_idx >= 70.0:
                tier = "B"
            elif perf_idx >= 60.0:
                tier = "C"
            else:
                tier = "D"
                
            metrics_records.append({
                "school_metric_id": metric_id,
                "school_id": int(sid),
                "academic_year_id": int(yid),
                "student_enrollment_count": int(student_count),
                "teacher_count": int(teacher_count),
                "student_teacher_ratio": st_ratio,
                "average_term1_gpa": avg_t1_gpa,
                "average_final_gpa": avg_final_gpa,
                "pass_rate": pass_rate,
                "excellence_rate": excellence_rate,
                "at_risk_rate": at_risk_rate,
                "repeat_rate": repeat_rate,
                "withdrawal_rate": withdraw_rate,
                "attendance_rate": att_rate,
                "homework_completion_rate": hw_rate,
                "school_academic_value_added": va_score,
                "school_performance_index": perf_idx,
                "school_performance_tier": tier,
            })
            metric_id += 1
            
    return pd.DataFrame(metrics_records)
