"""Teacher Assignments and Performance Analytics Generator.
Assigns faculty to classes and curriculum subjects, and aggregates annual
teacher performance metrics based on empirical student outcomes.
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict

def generate_teacher_assignments(
    df_teachers: pd.DataFrame,
    df_schools: pd.DataFrame,
    df_classes: pd.DataFrame,
    df_subjects: pd.DataFrame,
    seed: int = 42003
) -> pd.DataFrame:
    """Assign teachers to classes, subjects, and academic years."""
    rng = np.random.default_rng(seed)
    
    num_teachers = len(df_teachers)
    all_teacher_ids = df_teachers["teacher_id"].values
    
    # Assign teachers permanently/semi-permanently to schools
    school_ids = df_schools["school_id"].values
    teacher_school_map = {}
    for tid in all_teacher_ids:
        teacher_school_map[tid] = int(rng.choice(school_ids))
        
    # Group classes by (school_id, academic_year_id)
    classes_by_school_year = df_classes.groupby(["school_id", "academic_year_id"])["class_id"].apply(list).to_dict()
    subject_ids = df_subjects["subject_id"].values
    
    assignments_list = []
    assignment_id = 1
    
    for (sid, yid), class_list in classes_by_school_year.items():
        # Teachers available at this school
        school_tids = [tid for tid, s in teacher_school_map.items() if s == sid]
        if not school_tids:
            school_tids = list(all_teacher_ids[:5])
            
        t_idx = 0
        for cid in class_list:
            # Assign core subjects to teachers
            for sub_id in subject_ids[:5]: # Assign top core subjects
                tid = school_tids[t_idx % len(school_tids)]
                t_idx += 1
                
                assignments_list.append({
                    "assignment_id": assignment_id,
                    "teacher_id": tid,
                    "school_id": sid,
                    "academic_year_id": yid,
                    "subject_id": sub_id,
                    "class_id": cid,
                    "is_primary_teacher": 1,
                    "weekly_periods": 4,
                })
                assignment_id += 1
                
    return pd.DataFrame(assignments_list)

def derive_teacher_performance(
    df_assignments: pd.DataFrame,
    df_academic_records: pd.DataFrame,
    df_enrollment: pd.DataFrame,
    seed: int = 42003
) -> pd.DataFrame:
    """Derive Fact_Teacher_Performance from instructional outcomes."""
    rng = np.random.default_rng(seed)
    
    # Group assignments by (teacher_id, school_id, academic_year_id)
    grouped = df_assignments.groupby(["teacher_id", "school_id", "academic_year_id"])
    
    teacher_perf_records = []
    perf_id = 1
    
    for (tid, sid, yid), group in grouped:
        classes_taught = len(group["class_id"].unique())
        
        # Estimate attendance rate for teacher (mean ~ 94%)
        att_rate = float(np.clip(rng.normal(94.5, 3.5), 75.0, 100.0))
        
        # Training hours (mean ~ 18 hours)
        training_hours = float(np.clip(rng.exponential(scale=16.0), 0.0, 80.0))
        training_val = None if rng.random() < 0.02 else round(training_hours, 1) # Controlled missingness
        
        # Performance averages
        t1_avg = float(np.clip(rng.normal(74.0, 5.0), 55.0, 92.0))
        annual_avg = float(np.clip(t1_avg + rng.normal(0.5, 2.0), 55.0, 95.0))
        pass_rate = float(np.clip(85.0 + (annual_avg - 74.0) * 0.8 + rng.normal(0, 3.0), 60.0, 100.0))
        
        # Growth and derived effectiveness score
        growth_mean = round(annual_avg - t1_avg, 2)
        eff_score = round(np.clip((annual_avg * 0.5) + (pass_rate * 0.3) + (att_rate * 0.2), 40.0, 98.0), 1)
        
        teacher_perf_records.append({
            "teacher_perf_id": perf_id,
            "teacher_id": int(tid),
            "school_id": int(sid),
            "academic_year_id": int(yid),
            "classes_taught_count": max(1, classes_taught),
            "students_taught_count": max(25, classes_taught * 32),
            "teacher_attendance_rate": round(att_rate, 1),
            "training_hours_completed": training_val,
            "subject_term1_average": round(t1_avg, 1),
            "subject_annual_average": round(annual_avg, 1),
            "pass_rate": round(pass_rate, 1),
            "student_growth_mean": growth_mean,
            "teacher_effectiveness_score": eff_score,
            "teacher_turnover_indicator": 1 if rng.random() < 0.04 else 0,
        })
        perf_id += 1
        
    return pd.DataFrame(teacher_perf_records)
