"""Academic Assessments and Records Generator.
Generates Term 1 and Term 2 subject assessments and calculates end-of-year
outcomes (Final_GPA_Score) and the exact approved composite At_Risk classification label.
Includes school subject strength modifiers (STEM, Language, Remedial Growth)
and realistic Term 2 dynamics for an empirical correlation between 0.88 and 0.95.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any
from config.synthetic_generation_config import SYNTHETIC_SCHOOLS_SPEC

def generate_academics(
    df_enrollment: pd.DataFrame,
    df_bridge: pd.DataFrame,
    df_subjects: pd.DataFrame,
    df_schools: pd.DataFrame,
    cohort_tracking: Dict[str, Any],
    seed: int = 42005,
    audit_output_path: Path = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Generate Fact_Subject_Assessments and Fact_Academic_Records.
    
    Returns:
        df_assessments: Fact_Subject_Assessments (Term 1 & Term 2)
        df_academic_records: Fact_Academic_Records (Term 1 observables + Ground Truth Targets)
        at_risk_audit: Internal audit metrics for At_Risk condition decomposition
    """
    rng = np.random.default_rng(seed)
    
    # Pre-map subject difficulty: code -> difficulty offset
    diff_map = {
        "Foundational": -4.0,
        "Intermediate": 0.0,
        "Advanced": 5.0,
    }
    subj_diff_series = df_subjects.set_index("subject_id")["difficulty_band"].map(diff_map).to_dict()
    subject_cat_map = df_subjects.set_index("subject_id")["subject_category"].to_dict()
    
    # Pre-map school specs and strengths
    school_spec_map = {s["school_id"]: s for s in SYNTHETIC_SCHOOLS_SPEC}
    school_mod_series = df_schools.set_index("school_id")["school_type"].apply(
        lambda t: 0.20 if t == "Private" else 0.0
    ).to_dict()
    
    # Pre-map subjects per grade
    grade_subjects_map = df_bridge.groupby("grade_level_id")["subject_id"].apply(list).to_dict()
    
    enrollment_ids = df_enrollment["enrollment_id"].values
    grade_ids = df_enrollment["grade_level_id"].values
    school_ids = df_enrollment["school_id"].values
    year_ids = df_enrollment["academic_year_id"].values
    
    latent_abilities = np.array([cohort_tracking["enrollment_latent_ability"][eid] for eid in enrollment_ids])
    enrollment_promotion_status = cohort_tracking.get("enrollment_promotion_status", {})
    
    assessments_list = []
    academic_records_list = []
    
    # Condition tracking arrays for internal audit
    cond_gpa_failure_list = []
    cond_repeated_list = []
    cond_withdrawn_list = []
    cond_failed_subj_list = []
    cond_chronic_abs_list = []
    at_risk_list = []
    
    assessment_id = 1
    
    for idx in range(len(df_enrollment)):
        eid = int(enrollment_ids[idx])
        gid = int(grade_ids[idx])
        sid = int(school_ids[idx])
        yid = int(year_ids[idx])
        y_cal = 2006 + (yid - 1)
        
        theta = float(latent_abilities[idx])
        sch_effect = school_mod_series.get(sid, 0.0)
        sch_strength = school_spec_map[sid].get("primary_strength", "Standard")
        prom_status = enrollment_promotion_status.get(eid, "Promoted")
        
        # Student motivation & circumstances in Term 1 and Term 2
        effort_term1 = float(rng.normal(0.0, 1.0))
        effort_term2 = float(0.50 * effort_term1 + np.sqrt(1 - 0.25) * rng.normal(0.0, 1.0))
        
        term1_circumstance = float(rng.normal(0.0, 3.8))
        term2_circumstance = float(rng.normal(0.0, 4.2))
        
        # Educational dynamics: decline shock (burnout, family illness) or remedial recovery (tutoring, extra effort)
        growth_shock = 0.0
        u_shock = rng.random()
        if u_shock < 0.10:
            # 10% decline shock
            growth_shock = float(rng.uniform(-14.0, -5.0))
        elif u_shock < 0.22 and theta < 0.2:
            # Remedial recovery surge for struggling students
            growth_shock = float(rng.uniform(4.0, 12.0))

        assigned_subjects = grade_subjects_map.get(gid, [1, 2, 3, 4])
        t1_subject_scores = []
        t2_subject_scores = []
        t1_failed_count = 0
        t2_failed_count = 0

        for sub_id in assigned_subjects:
            d_k = subj_diff_series.get(sub_id, 0.0)
            sub_cat = subject_cat_map.get(sub_id, "General")
            
            # School Subject Strength Effect
            subj_boost = 0.0
            if sch_strength == "STEM" and sub_cat == "STEM":
                subj_boost = 4.5
            elif sch_strength == "Language" and sub_cat == "Languages":
                subj_boost = 4.8
            elif sch_strength == "Social_Sciences" and sub_cat in ["Social_Sciences", "Religious_Studies"]:
                subj_boost = 4.5
            elif sch_strength == "Technology" and sub_id == 10:
                subj_boost = 6.0
                
            # Remedial growth boost for lower ability students at specialized schools
            remedial_boost = 0.0
            if sch_strength == "Remedial_Growth" and theta < 0.0:
                remedial_boost = min(6.0, abs(theta) * 3.5)
            
            # --- TERM 1 SCORE ---
            raw_t1 = (
                74.0 
                + (10.5 * theta) 
                + (4.0 * effort_term1) 
                + term1_circumstance 
                + (2.5 * sch_effect) 
                + (0.8 * subj_boost) 
                - d_k 
                + rng.normal(0.0, 4.0)
            )
            score_t1 = float(np.clip(raw_t1, 15.0, 99.5))
            t1_subject_scores.append(score_t1)
            if score_t1 < 50.0:
                t1_failed_count += 1
                
            # Component breakdown for Term 1 (total = 100)
            q1 = np.clip(score_t1 * 0.20 + rng.normal(0, 0.8), 0.0, 20.0)
            o1 = np.clip(score_t1 * 0.10 + rng.normal(0, 0.5), 0.0, 10.0)
            c1 = np.clip(score_t1 * 0.20 + rng.normal(0, 0.8), 0.0, 20.0)
            m1 = np.clip(score_t1 * 0.20 + rng.normal(0, 0.8), 0.0, 20.0)
            f1 = np.clip(score_t1 - (q1 + o1 + c1 + m1), 0.0, 30.0)
            
            assessments_list.append({
                "assessment_id": assessment_id,
                "enrollment_id": eid,
                "subject_id": sub_id,
                "term": 1,
                "quiz_score": round(q1, 1),
                "oral_score": round(o1, 1),
                "coursework_score": round(c1, 1),
                "midterm_score": round(m1, 1),
                "term_final_exam_score": round(f1, 1),
                "term_total_score": round(score_t1, 1),
                "is_term_passed": 1 if score_t1 >= 50.0 else 0,
                "assessment_date": f"{y_cal+1}-01-10",
            })
            assessment_id += 1
            
            # --- TERM 2 SCORE (STRICTLY FUTURE) ---
            # Calibrated predictive equation yielding r(T1, Final) between 0.88 and 0.95
            raw_t2 = (
                74.0 
                + (9.5 * theta) 
                + (4.5 * effort_term2) 
                + term2_circumstance 
                + growth_shock 
                + (2.5 * sch_effect) 
                + (0.8 * subj_boost) 
                + remedial_boost 
                - d_k 
                + rng.normal(0.0, 5.0)
            )
            score_t2 = float(np.clip(raw_t2, 12.0, 99.8))
            t2_subject_scores.append(score_t2)
            if score_t2 < 50.0:
                t2_failed_count += 1
                
            # Component breakdown for Term 2
            q2 = np.clip(score_t2 * 0.20 + rng.normal(0, 0.8), 0.0, 20.0)
            o2 = np.clip(score_t2 * 0.10 + rng.normal(0, 0.5), 0.0, 10.0)
            c2 = np.clip(score_t2 * 0.20 + rng.normal(0, 0.8), 0.0, 20.0)
            m2 = np.clip(score_t2 * 0.20 + rng.normal(0, 0.8), 0.0, 20.0)
            f2 = np.clip(score_t2 - (q2 + o2 + c2 + m2), 0.0, 30.0)
            
            assessments_list.append({
                "assessment_id": assessment_id,
                "enrollment_id": eid,
                "subject_id": sub_id,
                "term": 2,
                "quiz_score": round(q2, 1),
                "oral_score": round(o2, 1),
                "coursework_score": round(c2, 1),
                "midterm_score": round(m2, 1),
                "term_final_exam_score": round(f2, 1),
                "term_total_score": round(score_t2, 1),
                "is_term_passed": 1 if score_t2 >= 50.0 else 0,
                "assessment_date": f"{y_cal+1}-05-25",
            })
            assessment_id += 1
            
        # Annual Aggregate Metrics
        term1_gpa = float(np.mean(t1_subject_scores))
        term2_gpa = float(np.mean(t2_subject_scores))
        
        # Final GPA Score: authentic 50/50 blend with minor exam variation
        raw_final_gpa = 0.50 * term1_gpa + 0.50 * term2_gpa
        final_gpa = float(np.clip(raw_final_gpa, 15.0, 99.8))
        
        # In Version 2 Canonical Contract, C5 evaluates persisted Fact_Attendance
        # and At_Risk is finalized by derive_at_risk_from_persisted_outcomes() post-attendance.
        c_gpa_failure = bool(final_gpa < 55.0)
        c_repeated = bool(prom_status == "Repeated")
        c_withdrawn = bool(prom_status == "Withdrawn")
        c_failed_subjects = bool(t2_failed_count >= 3)
        c_chronic_absence = False  # Derived canonically from Fact_Attendance
        
        at_risk_flag = 1 if (c_gpa_failure or c_repeated or c_withdrawn or c_failed_subjects) else 0
        annual_passed_flag = 1 if (final_gpa >= 50.0 and t2_failed_count <= 2 and prom_status != "Withdrawn") else 0
        
        # Store internal audit conditions (NOT exposed in final feature table)
        cond_gpa_failure_list.append(c_gpa_failure)
        cond_repeated_list.append(c_repeated)
        cond_withdrawn_list.append(c_withdrawn)
        cond_failed_subj_list.append(c_failed_subjects)
        cond_chronic_abs_list.append(c_chronic_absence)
        at_risk_list.append(at_risk_flag)
        
        if final_gpa >= 90.0:
            standing = "Excellent"
        elif final_gpa >= 80.0:
            standing = "Very_Good"
        elif final_gpa >= 65.0:
            standing = "Good"
        elif final_gpa >= 50.0:
            standing = "Pass"
        else:
            standing = "Fail"
            
        academic_records_list.append({
            "academic_record_id": eid,
            "enrollment_id": eid,
            "term1_gpa": round(term1_gpa, 2),
            "term1_credits_passed": float(len(assigned_subjects) - t1_failed_count),
            "term1_failed_subjects_count": int(t1_failed_count),
            "term2_gpa": round(term2_gpa, 2),
            "term2_credits_passed": float(len(assigned_subjects) - t2_failed_count),
            "term2_failed_subjects_count": int(t2_failed_count),
            "final_gpa_score": round(final_gpa, 2), # REGRESSION TARGET
            "annual_passed": int(annual_passed_flag),
            "academic_standing": standing,
            "at_risk": int(at_risk_flag),           # CLASSIFICATION TARGET
        })
        
    df_assessments = pd.DataFrame(assessments_list)
    df_academic_records = pd.DataFrame(academic_records_list)
    
    # Compile internal audit summary
    total_recs = len(df_academic_records)
    c1_arr = np.array(cond_gpa_failure_list)
    c2_arr = np.array(cond_repeated_list)
    c3_arr = np.array(cond_withdrawn_list)
    c4_arr = np.array(cond_failed_subj_list)
    c5_arr = np.array(cond_chronic_abs_list)
    ar_arr = np.array(at_risk_list)
    
    # Calculate multi-condition overlap
    num_conditions_met = c1_arr.astype(int) + c2_arr.astype(int) + c3_arr.astype(int) + c4_arr.astype(int) + c5_arr.astype(int)
    
    at_risk_audit = {
        "total_academic_records": total_recs,
        "total_at_risk": int(ar_arr.sum()),
        "at_risk_prevalence": float(ar_arr.mean() * 100.0),
        "condition_gpa_failure": {"count": int(c1_arr.sum()), "pct": float(c1_arr.mean() * 100.0)},
        "condition_repeated": {"count": int(c2_arr.sum()), "pct": float(c2_arr.mean() * 100.0)},
        "condition_withdrawn": {"count": int(c3_arr.sum()), "pct": float(c3_arr.mean() * 100.0)},
        "condition_failed_subjects": {"count": int(c4_arr.sum()), "pct": float(c4_arr.mean() * 100.0)},
        "condition_chronic_absence": {"count": int(c5_arr.sum()), "pct": float(c5_arr.mean() * 100.0)},
        "pairwise_overlap": {
            "gpa_failure_AND_repeated": int((c1_arr & c2_arr).sum()),
            "gpa_failure_AND_failed_subjects": int((c1_arr & c4_arr).sum()),
            "repeated_AND_failed_subjects": int((c2_arr & c4_arr).sum()),
            "withdrawn_AND_gpa_failure": int((c3_arr & c1_arr).sum()),
            "chronic_absence_AND_gpa_failure": int((c5_arr & c1_arr).sum()),
        },
        "multi_condition_overlap": {
            "met_exactly_1_condition": int((num_conditions_met == 1).sum()),
            "met_exactly_2_conditions": int((num_conditions_met == 2).sum()),
            "met_3_or_more_conditions": int((num_conditions_met >= 3).sum()),
        }
    }
    
    if audit_output_path:
        with open(audit_output_path, "w", encoding="utf-8") as f:
            json.dump(at_risk_audit, f, indent=2)
            
    return df_assessments, df_academic_records, at_risk_audit


def generate_and_stream_academics_homework(
    df_enrollment: pd.DataFrame,
    df_bridge: pd.DataFrame,
    df_subjects: pd.DataFrame,
    df_schools: pd.DataFrame,
    cohort_tracking: Dict[str, Any],
    fact_dir: Path,
    target_db: Path,
    seed_academic: int = 42005,
    seed_homework: int = 42007,
    audit_output_path: Path = None,
    chunk_size: int = 50_000,
) -> Tuple[int, int, pd.DataFrame, Dict[str, Any], Dict[Tuple[int, int], float], int, int]:
    """Memory-efficient streaming generator for Fact_Subject_Assessments and Fact_Homework.
    Generates assessments and homework in aligned batches of enrollment records,
    streaming directly to Parquet and SQLite without holding 16M+ records in RAM.
    
    Returns:
        assess_parquet_size: bytes of Fact_Subject_Assessments.parquet
        hw_parquet_size: bytes of Fact_Homework.parquet
        df_academic_records: Complete Fact_Academic_Records DataFrame (~1.16M rows)
        at_risk_audit: Approved 5-condition audit dictionary
        school_year_hw_rates: Dict of (school_id, year_id) -> mean homework completion rate
        total_assessments_count: Total assessments rows written
        total_homework_count: Total homework rows written
    """
    import gc
    import sqlite3
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.data.generation_utils import audit_dataframe_leakage, get_peak_memory_mb

    rng_acad = np.random.default_rng(seed_academic)
    rng_hw = np.random.default_rng(seed_homework)
    
    diff_map = {
        "Foundational": -4.0,
        "Intermediate": 0.0,
        "Advanced": 5.0,
    }
    subj_diff_series = df_subjects.set_index("subject_id")["difficulty_band"].map(diff_map).to_dict()
    subject_cat_map = df_subjects.set_index("subject_id")["subject_category"].to_dict()
    school_spec_map = {s["school_id"]: s for s in SYNTHETIC_SCHOOLS_SPEC}
    school_mod_series = df_schools.set_index("school_id")["school_type"].apply(
        lambda t: 0.20 if t == "Private" else 0.0
    ).to_dict()
    grade_subjects_map = df_bridge.groupby("grade_level_id")["subject_id"].apply(list).to_dict()
    
    enrollment_ids = df_enrollment["enrollment_id"].values
    grade_ids = df_enrollment["grade_level_id"].values
    school_ids = df_enrollment["school_id"].values
    year_ids = df_enrollment["academic_year_id"].values
    
    latent_abilities = np.array([cohort_tracking["enrollment_latent_ability"][eid] for eid in enrollment_ids])
    enrollment_promotion_status = cohort_tracking.get("enrollment_promotion_status", {})
    
    total_enrollments = len(df_enrollment)
    num_chunks = int(np.ceil(total_enrollments / chunk_size))
    
    assess_parquet_path = fact_dir / "fact_subject_assessments.parquet"
    hw_parquet_path = fact_dir / "fact_homework.parquet"
    
    pq_writer_assess = None
    pq_writer_hw = None
    assess_schema = None
    hw_schema = None
    
    # Open persistent SQLite connection with WAL mode
    db_conn = sqlite3.connect(str(target_db))
    db_conn.execute("PRAGMA foreign_keys = ON;")
    db_conn.execute("PRAGMA synchronous = NORMAL;")
    db_conn.execute("PRAGMA journal_mode = WAL;")
    db_conn.execute("PRAGMA cache_size = -64000;")
    
    all_academic_records = []
    
    # Audit condition tracking
    cond_gpa_failure_list = []
    cond_repeated_list = []
    cond_withdrawn_list = []
    cond_failed_subj_list = []
    cond_chronic_abs_list = []
    at_risk_list = []
    
    # School-Year Homework stats tracking: (school_id, year_id) -> [sum_comp_rate, count]
    hw_school_year_stats: Dict[Tuple[int, int], List[float]] = {}
    
    assessment_id = 1
    homework_id = 1
    
    print(f"  Streaming {total_enrollments:,} enrollments in {num_chunks} chunks of ~{chunk_size:,}...")
    
    for chunk_idx in range(num_chunks):
        c_start = chunk_idx * chunk_size
        c_end = min(c_start + chunk_size, total_enrollments)
        
        chunk_assessments = []
        chunk_homework = []
        
        for idx in range(c_start, c_end):
            eid = int(enrollment_ids[idx])
            gid = int(grade_ids[idx])
            sid = int(school_ids[idx])
            yid = int(year_ids[idx])
            y_cal = 2006 + (yid - 1)
            
            theta = float(latent_abilities[idx])
            sch_effect = school_mod_series.get(sid, 0.0)
            sch_strength = school_spec_map[sid].get("primary_strength", "Standard")
            prom_status = enrollment_promotion_status.get(eid, "Promoted")
            
            effort_term1 = float(rng_acad.normal(0.0, 1.0))
            effort_term2 = float(0.50 * effort_term1 + np.sqrt(1 - 0.25) * rng_acad.normal(0.0, 1.0))
            
            term1_circumstance = float(rng_acad.normal(0.0, 3.8))
            term2_circumstance = float(rng_acad.normal(0.0, 4.2))
            
            growth_shock = 0.0
            u_shock = rng_acad.random()
            if u_shock < 0.10:
                growth_shock = float(rng_acad.uniform(-14.0, -5.0))
            elif u_shock < 0.22 and theta < 0.2:
                growth_shock = float(rng_acad.uniform(4.0, 12.0))
                
            assigned_subjects = grade_subjects_map.get(gid, [1, 2, 3, 4])
            t1_subject_scores = []
            t2_subject_scores = []
            t1_failed_count = 0
            t2_failed_count = 0
            
            for sub_id in assigned_subjects:
                d_k = subj_diff_series.get(sub_id, 0.0)
                sub_cat = subject_cat_map.get(sub_id, "General")
                
                subj_boost = 0.0
                if sch_strength == "STEM" and sub_cat == "STEM":
                    subj_boost = 4.5
                elif sch_strength == "Language" and sub_cat == "Languages":
                    subj_boost = 4.8
                elif sch_strength == "Social_Sciences" and sub_cat in ["Social_Sciences", "Religious_Studies"]:
                    subj_boost = 4.5
                elif sch_strength == "Technology" and sub_id == 10:
                    subj_boost = 6.0
                    
                remedial_boost = 0.0
                if sch_strength == "Remedial_Growth" and theta < 0.0:
                    remedial_boost = min(6.0, abs(theta) * 3.5)
                    
                # Term 1 Assessment
                raw_t1 = (
                    74.0 
                    + (10.5 * theta) 
                    + (4.0 * effort_term1) 
                    + term1_circumstance 
                    + (2.5 * sch_effect) 
                    + (0.8 * subj_boost) 
                    - d_k 
                    + rng_acad.normal(0.0, 4.0)
                )
                score_t1 = float(np.clip(raw_t1, 15.0, 99.5))
                t1_subject_scores.append(score_t1)
                if score_t1 < 50.0:
                    t1_failed_count += 1
                    
                q1 = np.clip(score_t1 * 0.20 + rng_acad.normal(0, 0.8), 0.0, 20.0)
                o1 = np.clip(score_t1 * 0.10 + rng_acad.normal(0, 0.5), 0.0, 10.0)
                c1 = np.clip(score_t1 * 0.20 + rng_acad.normal(0, 0.8), 0.0, 20.0)
                m1 = np.clip(score_t1 * 0.20 + rng_acad.normal(0, 0.8), 0.0, 20.0)
                f1 = np.clip(score_t1 - (q1 + o1 + c1 + m1), 0.0, 30.0)
                
                chunk_assessments.append({
                    "assessment_id": assessment_id,
                    "enrollment_id": eid,
                    "subject_id": sub_id,
                    "term": 1,
                    "quiz_score": round(q1, 1),
                    "oral_score": round(o1, 1),
                    "coursework_score": round(c1, 1),
                    "midterm_score": round(m1, 1),
                    "term_final_exam_score": round(f1, 1),
                    "term_total_score": round(score_t1, 1),
                    "is_term_passed": 1 if score_t1 >= 50.0 else 0,
                    "assessment_date": f"{y_cal+1}-01-10",
                })
                
                # Term 1 Homework aligned
                hw_assigned_t1 = int(rng_hw.integers(12, 22))
                base_sub_p1 = np.clip((score_t1 / 100.0) + rng_hw.normal(0.08, 0.08), 0.20, 1.0)
                if score_t1 > 75.0 and rng_hw.random() < 0.03:
                    base_sub_p1 = rng_hw.uniform(0.15, 0.35)
                sub1 = int(np.round(hw_assigned_t1 * base_sub_p1))
                sub1 = max(0, min(hw_assigned_t1, sub1))
                max_lates1 = min(sub1, int(np.ceil(sub1 * 0.40)))
                lates1 = int(rng_hw.integers(0, max_lates1 + 1)) if max_lates1 > 0 else 0
                hw_score1 = np.clip(score_t1 + rng_hw.normal(3.0, 6.0), 10.0, 100.0)
                comp_rate1 = round((sub1 / hw_assigned_t1) * 100.0, 2)
                
                chunk_homework.append({
                    "homework_id": homework_id,
                    "enrollment_id": eid,
                    "subject_id": sub_id,
                    "term": 1,
                    "assignments_assigned": hw_assigned_t1,
                    "assignments_submitted": sub1,
                    "late_submissions": lates1,
                    "average_score": round(hw_score1, 1),
                    "completion_rate": comp_rate1,
                })
                
                sy_key = (sid, yid)
                if sy_key not in hw_school_year_stats:
                    hw_school_year_stats[sy_key] = [0.0, 0]
                hw_school_year_stats[sy_key][0] += comp_rate1
                hw_school_year_stats[sy_key][1] += 1
                
                assessment_id += 1
                homework_id += 1
                
                # Term 2 Assessment
                raw_t2 = (
                    74.0 
                    + (9.5 * theta) 
                    + (4.5 * effort_term2) 
                    + term2_circumstance 
                    + growth_shock 
                    + (2.5 * sch_effect) 
                    + (0.8 * subj_boost) 
                    + remedial_boost 
                    - d_k 
                    + rng_acad.normal(0.0, 5.0)
                )
                score_t2 = float(np.clip(raw_t2, 12.0, 99.8))
                t2_subject_scores.append(score_t2)
                if score_t2 < 50.0:
                    t2_failed_count += 1
                    
                q2 = np.clip(score_t2 * 0.20 + rng_acad.normal(0, 0.8), 0.0, 20.0)
                o2 = np.clip(score_t2 * 0.10 + rng_acad.normal(0, 0.5), 0.0, 10.0)
                c2 = np.clip(score_t2 * 0.20 + rng_acad.normal(0, 0.8), 0.0, 20.0)
                m2 = np.clip(score_t2 * 0.20 + rng_acad.normal(0, 0.8), 0.0, 20.0)
                f2 = np.clip(score_t2 - (q2 + o2 + c2 + m2), 0.0, 30.0)
                
                chunk_assessments.append({
                    "assessment_id": assessment_id,
                    "enrollment_id": eid,
                    "subject_id": sub_id,
                    "term": 2,
                    "quiz_score": round(q2, 1),
                    "oral_score": round(o2, 1),
                    "coursework_score": round(c2, 1),
                    "midterm_score": round(m2, 1),
                    "term_final_exam_score": round(f2, 1),
                    "term_total_score": round(score_t2, 1),
                    "is_term_passed": 1 if score_t2 >= 50.0 else 0,
                    "assessment_date": f"{y_cal+1}-05-25",
                })
                
                # Term 2 Homework aligned
                hw_assigned_t2 = int(rng_hw.integers(12, 22))
                base_sub_p2 = np.clip((score_t2 / 100.0) + rng_hw.normal(0.08, 0.08), 0.20, 1.0)
                if score_t2 > 75.0 and rng_hw.random() < 0.03:
                    base_sub_p2 = rng_hw.uniform(0.15, 0.35)
                sub2 = int(np.round(hw_assigned_t2 * base_sub_p2))
                sub2 = max(0, min(hw_assigned_t2, sub2))
                max_lates2 = min(sub2, int(np.ceil(sub2 * 0.40)))
                lates2 = int(rng_hw.integers(0, max_lates2 + 1)) if max_lates2 > 0 else 0
                hw_score2 = np.clip(score_t2 + rng_hw.normal(3.0, 6.0), 10.0, 100.0)
                comp_rate2 = round((sub2 / hw_assigned_t2) * 100.0, 2)
                
                chunk_homework.append({
                    "homework_id": homework_id,
                    "enrollment_id": eid,
                    "subject_id": sub_id,
                    "term": 2,
                    "assignments_assigned": hw_assigned_t2,
                    "assignments_submitted": sub2,
                    "late_submissions": lates2,
                    "average_score": round(hw_score2, 1),
                    "completion_rate": comp_rate2,
                })
                
                hw_school_year_stats[sy_key][0] += comp_rate2
                hw_school_year_stats[sy_key][1] += 1
                
                assessment_id += 1
                homework_id += 1
                
            term1_gpa = float(np.mean(t1_subject_scores))
            term2_gpa = float(np.mean(t2_subject_scores))
            raw_final_gpa = 0.50 * term1_gpa + 0.50 * term2_gpa
            final_gpa = float(np.clip(raw_final_gpa, 15.0, 99.8))
            
            # In Version 2 Canonical Contract, C5 evaluates persisted Fact_Attendance
            # and At_Risk is finalized by derive_at_risk_from_persisted_outcomes() post-attendance.
            c_gpa_failure = bool(final_gpa < 55.0)
            c_repeated = bool(prom_status == "Repeated")
            c_withdrawn = bool(prom_status == "Withdrawn")
            c_failed_subjects = bool(t2_failed_count >= 3)
            c_chronic_absence = False  # Derived canonically from Fact_Attendance
            
            at_risk_flag = 1 if (c_gpa_failure or c_repeated or c_withdrawn or c_failed_subjects) else 0
            annual_passed_flag = 1 if (final_gpa >= 50.0 and t2_failed_count <= 2 and prom_status != "Withdrawn") else 0
            
            cond_gpa_failure_list.append(c_gpa_failure)
            cond_repeated_list.append(c_repeated)
            cond_withdrawn_list.append(c_withdrawn)
            cond_failed_subj_list.append(c_failed_subjects)
            cond_chronic_abs_list.append(c_chronic_absence)
            at_risk_list.append(at_risk_flag)
            
            if final_gpa >= 90.0:
                standing = "Excellent"
            elif final_gpa >= 80.0:
                standing = "Very_Good"
            elif final_gpa >= 65.0:
                standing = "Good"
            elif final_gpa >= 50.0:
                standing = "Pass"
            else:
                standing = "Fail"
                
            all_academic_records.append({
                "academic_record_id": eid,
                "enrollment_id": eid,
                "term1_gpa": round(term1_gpa, 2),
                "term1_credits_passed": float(len(assigned_subjects) - t1_failed_count),
                "term1_failed_subjects_count": int(t1_failed_count),
                "term2_gpa": round(term2_gpa, 2),
                "term2_credits_passed": float(len(assigned_subjects) - t2_failed_count),
                "term2_failed_subjects_count": int(t2_failed_count),
                "final_gpa_score": round(final_gpa, 2),
                "annual_passed": int(annual_passed_flag),
                "academic_standing": standing,
                "at_risk": int(at_risk_flag),
            })
            
        # Stream assessments chunk to Parquet & SQLite
        df_chunk_assess = pd.DataFrame(chunk_assessments)
        df_chunk_hw = pd.DataFrame(chunk_homework)
        
        leaks_a = audit_dataframe_leakage(df_chunk_assess, "Fact_Subject_Assessments")
        if leaks_a:
            raise ValueError(f"CRITICAL LEAKAGE in Fact_Subject_Assessments: {leaks_a}")
        leaks_h = audit_dataframe_leakage(df_chunk_hw, "Fact_Homework")
        if leaks_h:
            raise ValueError(f"CRITICAL LEAKAGE in Fact_Homework: {leaks_h}")
            
        table_a = pa.Table.from_pandas(df_chunk_assess, preserve_index=False)
        table_h = pa.Table.from_pandas(df_chunk_hw, preserve_index=False)
        
        if pq_writer_assess is None:
            assess_schema = table_a.schema
            hw_schema = table_h.schema
            pq_writer_assess = pq.ParquetWriter(str(assess_parquet_path), assess_schema, compression="snappy")
            pq_writer_hw = pq.ParquetWriter(str(hw_parquet_path), hw_schema, compression="snappy")
            
        pq_writer_assess.write_table(table_a)
        pq_writer_hw.write_table(table_h)
        
        df_chunk_assess.to_sql("Fact_Subject_Assessments", db_conn, if_exists="append", index=False, chunksize=25000)
        df_chunk_hw.to_sql("Fact_Homework", db_conn, if_exists="append", index=False, chunksize=25000)
        db_conn.commit()
        
        mem_mb = get_peak_memory_mb()
        print(f"    Chunk {chunk_idx+1:2d}/{num_chunks}: {c_end:>9,} enrollments | "
              f"{len(chunk_assessments):>7,} assessments & hw | Peak RAM: {mem_mb:5.1f} MB")
              
        del chunk_assessments, chunk_homework, df_chunk_assess, df_chunk_hw, table_a, table_h
        gc.collect()
        
    pq_writer_assess.close()
    pq_writer_hw.close()
    db_conn.close()
    
    total_assessments_count = assessment_id - 1
    total_homework_count = homework_id - 1
    assess_file_size = assess_parquet_path.stat().st_size
    hw_file_size = hw_parquet_path.stat().st_size
    
    print(f"  -> [Fact_Subject_Assessments   ] {total_assessments_count:>9,} rows | {assess_file_size / 1024:>7.1f} KB Parquet")
    print(f"  -> [Fact_Homework              ] {total_homework_count:>9,} rows | {hw_file_size / 1024:>7.1f} KB Parquet")
    
    df_academic_records = pd.DataFrame(all_academic_records)
    
    # Audit summary
    total_recs = len(df_academic_records)
    c1_arr = np.array(cond_gpa_failure_list)
    c2_arr = np.array(cond_repeated_list)
    c3_arr = np.array(cond_withdrawn_list)
    c4_arr = np.array(cond_failed_subj_list)
    c5_arr = np.array(cond_chronic_abs_list)
    ar_arr = np.array(at_risk_list)
    num_conditions_met = c1_arr.astype(int) + c2_arr.astype(int) + c3_arr.astype(int) + c4_arr.astype(int) + c5_arr.astype(int)
    
    at_risk_audit = {
        "total_academic_records": total_recs,
        "total_at_risk": int(ar_arr.sum()),
        "at_risk_prevalence": float(ar_arr.mean() * 100.0),
        "condition_gpa_failure": {"count": int(c1_arr.sum()), "pct": float(c1_arr.mean() * 100.0)},
        "condition_repeated": {"count": int(c2_arr.sum()), "pct": float(c2_arr.mean() * 100.0)},
        "condition_withdrawn": {"count": int(c3_arr.sum()), "pct": float(c3_arr.mean() * 100.0)},
        "condition_failed_subjects": {"count": int(c4_arr.sum()), "pct": float(c4_arr.mean() * 100.0)},
        "condition_chronic_absence": {"count": int(c5_arr.sum()), "pct": float(c5_arr.mean() * 100.0)},
        "pairwise_overlap": {
            "gpa_failure_AND_repeated": int((c1_arr & c2_arr).sum()),
            "gpa_failure_AND_failed_subjects": int((c1_arr & c4_arr).sum()),
            "repeated_AND_failed_subjects": int((c2_arr & c4_arr).sum()),
            "withdrawn_AND_gpa_failure": int((c3_arr & c1_arr).sum()),
            "chronic_absence_AND_gpa_failure": int((c5_arr & c1_arr).sum()),
        },
        "multi_condition_overlap": {
            "met_exactly_1_condition": int((num_conditions_met == 1).sum()),
            "met_exactly_2_conditions": int((num_conditions_met == 2).sum()),
            "met_3_or_more_conditions": int((num_conditions_met >= 3).sum()),
        }
    }
    
    if audit_output_path:
        with open(audit_output_path, "w", encoding="utf-8") as f:
            json.dump(at_risk_audit, f, indent=2)
            
    school_year_hw_rates = {
        k: round(v[0] / max(1, v[1]), 1) for k, v in hw_school_year_stats.items()
    }
    
    return (
        assess_file_size,
        hw_file_size,
        df_academic_records,
        at_risk_audit,
        school_year_hw_rates,
        total_assessments_count,
        total_homework_count,
    )


def derive_at_risk_from_persisted_outcomes(
    df_academic_records: pd.DataFrame,
    df_enrollment: pd.DataFrame,
    df_attendance: pd.DataFrame,
    audit_output_path: Path = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Version 2 Canonical At_Risk Derivation Contract.
    
    Deterministically computes At_Risk solely from persisted observable end-of-year outcomes:
    - C1: final_gpa_score < 55.0 (using persisted rounded GPA)
    - C2: promotion_status == 'Repeated'
    - C3: promotion_status == 'Withdrawn'
    - C4: term2_failed_subjects_count >= 3
    - C5: Term 2 absence rate > 30% AND final_gpa_score < 65.0
    """
    df_acad = df_academic_records.copy()
    
    # Map promotion_status from df_enrollment
    prom_map = dict(zip(df_enrollment["enrollment_id"], df_enrollment["promotion_status"]))
    prom_statuses = df_acad["enrollment_id"].map(prom_map)
    
    # Map term 2 attendance
    att_term2 = df_attendance[df_attendance["term"] == 2]
    total_absent = att_term2["excused_absence_days"] + att_term2["unexcused_absence_days"]
    school_days = att_term2["school_days_count"]
    abs_rate = total_absent / school_days
    
    abs_map = dict(zip(att_term2["enrollment_id"], abs_rate))
    t2_abs_rates = df_acad["enrollment_id"].map(abs_map).fillna(0.0)
    
    # 5 Canonical Conditions
    c1 = (df_acad["final_gpa_score"] < 55.0).values
    c2 = (prom_statuses == "Repeated").values
    c3 = (prom_statuses == "Withdrawn").values
    c4 = (df_acad["term2_failed_subjects_count"] >= 3).values
    c5 = ((t2_abs_rates > 0.30) & (df_acad["final_gpa_score"] < 65.0)).values
    
    canonical_at_risk = (c1 | c2 | c3 | c4 | c5).astype(int)
    df_acad["at_risk"] = canonical_at_risk
    
    # Audit summary
    N = len(df_acad)
    num_cond = c1.astype(int) + c2.astype(int) + c3.astype(int) + c4.astype(int) + c5.astype(int)
    audit = {
        "version": "2.0.0",
        "contract_name": "Canonical At_Risk Persisted Observable Target Contract V2",
        "total_academic_records": N,
        "total_at_risk": int(canonical_at_risk.sum()),
        "at_risk_prevalence": float(canonical_at_risk.mean() * 100.0),
        "condition_gpa_failure": {"count": int(c1.sum()), "pct": float(c1.mean() * 100.0)},
        "condition_repeated": {"count": int(c2.sum()), "pct": float(c2.mean() * 100.0)},
        "condition_withdrawn": {"count": int(c3.sum()), "pct": float(c3.mean() * 100.0)},
        "condition_failed_subjects": {"count": int(c4.sum()), "pct": float(c4.mean() * 100.0)},
        "condition_chronic_absence": {"count": int(c5.sum()), "pct": float(c5.mean() * 100.0)},
        "pairwise_overlap": {
            "gpa_failure_AND_repeated": int((c1 & c2).sum()),
            "gpa_failure_AND_failed_subjects": int((c1 & c4).sum()),
            "repeated_AND_failed_subjects": int((c2 & c4).sum()),
            "withdrawn_AND_gpa_failure": int((c3 & c1).sum()),
            "chronic_absence_AND_gpa_failure": int((c5 & c1).sum()),
        },
        "multi_condition_overlap": {
            "met_exactly_1_condition": int((num_cond == 1).sum()),
            "met_exactly_2_conditions": int((num_cond == 2).sum()),
            "met_3_or_more_conditions": int((num_cond >= 3).sum()),
        }
    }
    if audit_output_path:
        with open(audit_output_path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
            
    return df_acad, audit
