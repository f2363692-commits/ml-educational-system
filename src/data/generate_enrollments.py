"""Classes and Longitudinal Student Enrollment Generator.
Generates class cohort sections and simulates year-by-year student progression,
grade advancement, retention, inter-year transfers, and graduation.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Any
from config.synthetic_generation_config import (
    SYNTHETIC_SCHOOLS_SPEC,
    LONGITUDINAL_TRANSITION_PROBABILITIES,
)

def generate_classes(
    df_schools: pd.DataFrame, 
    num_years: int = 20,
    is_pilot: bool = True
) -> pd.DataFrame:
    """Pre-generate class cohorts for each school, academic year, and grade level.
    In Pilot mode, generates 1 active section (Section A) per school/year/grade (4,800 classes)
    to ensure zero empty classes and realistic student density.
    """
    classes_list = []
    class_id = 1
    section_names = [chr(ord("A") + i) for i in range(16)]
    
    for _, school in df_schools.iterrows():
        sid = school["school_id"]
        cap = school["capacity"]
        
        # In pilot scale, 1 section per grade per year perfectly holds the ~14 students
        # In full production scale, scale sections according to capacity
        sections_per_grade = 1 if is_pilot else max(2, min(14, int(np.ceil(cap / (12 * 38)))))
        
        for y in range(1, num_years + 1):
            for g in range(1, 13):
                for sec_idx in range(sections_per_grade):
                    sec_char = section_names[sec_idx]
                    classes_list.append({
                        "class_id": class_id,
                        "class_code": f"CLS-S{sid:02d}-Y{y:02d}-G{g:02d}-{sec_char}",
                        "school_id": sid,
                        "academic_year_id": y,
                        "grade_level_id": g,
                        "section_name": sec_char,
                        "room_number": f"{g}{sec_char}-{sec_idx+1}",
                        "capacity": 38,
                        "class_type": "Standard",
                    })
                    class_id += 1
                    
    return pd.DataFrame(classes_list)

def select_transfer_destination(
    from_school_id: int,
    student_ability: float,
    transfer_reason: str,
    school_spec_map: Dict[int, Dict[str, Any]],
    all_school_ids: np.ndarray,
    current_occupancies: Dict[int, int],
    rng: np.random.Generator
) -> int:
    """Probabilistically select transfer destination based on geographic compatibility,
    remaining capacity, student academic profile, and transfer reason.
    """
    candidate_schools = [s for s in all_school_ids if s != from_school_id]
    from_gov = school_spec_map[from_school_id]["governorate_id"]
    from_area = school_spec_map[from_school_id]["area_id"]
    
    weights = []
    for s in candidate_schools:
        s_info = school_spec_map[s]
        rem_cap = max(1, s_info["capacity"] - current_occupancies.get(s, 0))
        w = float(rem_cap) / 1000.0
        
        # 1. Geographic Compatibility
        if transfer_reason == "Relocation":
            if s_info["governorate_id"] != from_gov:
                w *= 3.5
            elif s_info["area_id"] != from_area:
                w *= 2.0
            else:
                w *= 0.5
        else:
            # High local affinity
            if s_info["area_id"] == from_area:
                w *= 4.5
            elif s_info["governorate_id"] == from_gov:
                w *= 2.5
            else:
                w *= 0.4
                
        # 2. Reason & Profile Alignment
        if transfer_reason == "Academic_Improvement":
            if student_ability > 0.4:
                if s_info["primary_strength"] in ["STEM", "Technology"] or s_info["school_type"] == "Private":
                    w *= 3.0
            elif student_ability < -0.4:
                if s_info["primary_strength"] in ["Remedial_Growth", "Attendance_Culture"]:
                    w *= 3.0
        elif transfer_reason == "Financial_Reasons":
            if s_info["school_type"] == "Public":
                w *= 3.5
            else:
                w *= 0.3
        elif transfer_reason == "Parent_Preference":
            if s_info["primary_strength"] in ["Attendance_Culture", "Language"]:
                w *= 2.5
                
        weights.append(max(0.01, w))
        
    probs = np.array(weights) / sum(weights)
    return int(rng.choice(candidate_schools, p=probs))

def simulate_longitudinal_enrollments(
    df_students: pd.DataFrame,
    student_latent_traits: Dict[str, np.ndarray],
    df_schools: pd.DataFrame,
    df_classes: pd.DataFrame,
    seed: int = 42004
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Simulate year-by-year cohort progression, inter-year transfers, and class allocation.
    Enforces strict repeat, withdrawal, and graduation consistency.
    """
    rng = np.random.default_rng(seed)
    
    num_students = len(df_students)
    entry_years = student_latent_traits["entry_year_id"]
    entry_grades = student_latent_traits["entry_grade"]
    initial_schools = student_latent_traits["initial_school_id"]
    abilities = student_latent_traits["latent_ability"]
    
    # Class lookup map: (school_id, year_id, grade_level_id) -> list of class_ids
    classes_grouped = df_classes.groupby(["school_id", "academic_year_id", "grade_level_id"])["class_id"].apply(list).to_dict()
    
    # Pre-map schools for transfer logic
    school_spec_map = {s["school_id"]: s for s in SYNTHETIC_SCHOOLS_SPEC}
    # Add governorate_id and area_id from df_schools
    for _, row in df_schools.iterrows():
        sid = row["school_id"]
        school_spec_map[sid]["governorate_id"] = row["governorate_id"]
        school_spec_map[sid]["area_id"] = row["area_id"]
        school_spec_map[sid]["capacity"] = row["capacity"]
        school_spec_map[sid]["school_type"] = row["school_type"]
        
    all_school_ids = df_schools["school_id"].values
    
    enrollments_records = []
    transfers_records = []
    
    # Student active state tracking
    active_students: Dict[int, Dict[str, Any]] = {}
    
    enrollment_id = 1
    transfer_id = 1
    
    # Latent mappings for downstream facts
    enrollment_latent_ability = {}
    enrollment_student_map = {}
    enrollment_school_map = {}
    enrollment_year_map = {}
    enrollment_grade_map = {}
    enrollment_promotion_status = {}
    
    for year_id in range(1, 21):
        year_cal = 2006 + (year_id - 1)
        
        # 1. New Entrants entering in year_id
        new_entrants_idx = np.where(entry_years == year_id)[0]
        for idx in new_entrants_idx:
            sid = idx + 1
            active_students[sid] = {
                "school_id": int(initial_schools[idx]),
                "grade_level_id": int(entry_grades[idx]),
                "enrollment_status": "Enrolled",
                "prior_perf": float(abilities[idx]),
            }
            
        # 2. Process active students for year_id
        active_sids = list(active_students.keys())
        school_enrollment_counts = {s: 0 for s in all_school_ids}
        grade_enrollment_counts: Dict[Tuple[int, int, int], int] = {}
        student_year_rec_index = {}
        
        for sid in active_sids:
            st = active_students[sid]
            sch_id = st["school_id"]
            grd = st["grade_level_id"]
            enr_status = st["enrollment_status"]
            
            # Check capacity; if school full, reroute to alternative in same area
            max_cap = school_spec_map[sch_id]["capacity"]
            if school_enrollment_counts[sch_id] >= max_cap:
                alt_schools = [s for s in all_school_ids if s != sch_id and school_spec_map[s]["area_id"] == school_spec_map[sch_id]["area_id"]]
                if not alt_schools:
                    alt_schools = [s for s in all_school_ids if s != sch_id]
                sch_id = int(rng.choice(alt_schools))
                st["school_id"] = sch_id
                
            school_enrollment_counts[sch_id] += 1
            
            # Assign class balanced within grade
            grade_key = (sch_id, year_id, grd)
            grade_enrollment_counts[grade_key] = grade_enrollment_counts.get(grade_key, 0) + 1
            
            key = (sch_id, year_id, grd)
            avail_classes = classes_grouped.get(key)
            if avail_classes:
                cls_id = avail_classes[(grade_enrollment_counts[grade_key] - 1) % len(avail_classes)]
            else:
                cls_id = 1
                
            rec = {
                "enrollment_id": enrollment_id,
                "student_id": sid,
                "school_id": sch_id,
                "academic_year_id": year_id,
                "grade_level_id": grd,
                "class_id": cls_id,
                "enrollment_date": f"{year_cal}-09-01",
                "enrollment_status": enr_status,
                "promotion_status": "Pending", # Will be finalized in step 3
                "withdrawal_date": None,
            }
            enrollments_records.append(rec)
            student_year_rec_index[sid] = len(enrollments_records) - 1
            
            # Latent mappings
            s_idx = sid - 1
            enrollment_latent_ability[enrollment_id] = float(abilities[s_idx])
            enrollment_student_map[enrollment_id] = sid
            enrollment_school_map[enrollment_id] = sch_id
            enrollment_year_map[enrollment_id] = year_id
            enrollment_grade_map[enrollment_id] = grd
            
            enrollment_id += 1
            
        # 3. Simulate End of Year Longitudinal Progression (Promotion, Retention, Withdrawal, Graduation)
        next_active = {}
        for sid in active_sids:
            st = active_students[sid]
            grd = st["grade_level_id"]
            sch_id = st["school_id"]
            s_idx = sid - 1
            s_ability = abilities[s_idx]
            
            rec_idx = student_year_rec_index[sid]
            
            # Ability-conditioned transition probabilities
            p_rep = float(np.clip(0.04 - 0.08 * np.minimum(s_ability, 0.5), 0.005, 0.35))
            p_with = float(np.clip(0.03 - 0.06 * np.minimum(s_ability, 0.5), 0.005, 0.25))
            p_prom = float(1.0 - p_rep - p_with)
            
            outcome = rng.choice(["Promote", "Repeat", "Withdraw"], p=[p_prom, p_rep, p_with])
            eid = enrollments_records[rec_idx]["enrollment_id"]
            
            if outcome == "Withdraw":
                enrollments_records[rec_idx]["promotion_status"] = "Withdrawn"
                enrollments_records[rec_idx]["withdrawal_date"] = f"{year_cal+1}-05-30"
                enrollment_promotion_status[eid] = "Withdrawn"
                # Student exits system (not added to next_active)
                continue
            elif outcome == "Promote":
                if grd >= 12:
                    enrollments_records[rec_idx]["promotion_status"] = "Graduated"
                    enrollment_promotion_status[eid] = "Graduated"
                    # Student graduated (not added to next_active)
                    continue
                else:
                    enrollments_records[rec_idx]["promotion_status"] = "Promoted"
                    enrollment_promotion_status[eid] = "Promoted"
                    
                    if year_id < 20:
                        next_grade = grd + 1
                        next_school = sch_id
                        next_status = "Enrolled"
                        
                        # Inter-Year Transfer check (~3.5% base probability)
                        if rng.random() < 0.035:
                            to_school = select_transfer_destination(
                                from_school_id=sch_id,
                                student_ability=float(s_ability),
                                transfer_reason=str(rng.choice(["Relocation", "Academic_Improvement", "Parent_Preference", "Financial_Reasons"])),
                                school_spec_map=school_spec_map,
                                all_school_ids=all_school_ids,
                                current_occupancies=school_enrollment_counts,
                                rng=rng
                            )
                            chosen_reason = str(rng.choice(["Relocation", "Academic_Improvement", "Parent_Preference", "Financial_Reasons"]))
                            
                            transfers_records.append({
                                "transfer_id": transfer_id,
                                "student_id": sid,
                                "from_school_id": sch_id,
                                "to_school_id": to_school,
                                "academic_year_id": year_id,
                                "grade_level_id": next_grade,
                                "transfer_date": f"{year_cal+1}-08-15",
                                "transfer_timing": "Between_Years",
                                "transfer_reason": chosen_reason,
                            })
                            transfer_id += 1
                            next_school = to_school
                            next_status = "Transferred_In"
                            
                        next_active[sid] = {
                            "school_id": next_school,
                            "grade_level_id": next_grade,
                            "enrollment_status": next_status,
                            "prior_perf": float(s_ability),
                        }
            else: # Repeat
                enrollments_records[rec_idx]["promotion_status"] = "Repeated"
                enrollment_promotion_status[eid] = "Repeated"
                
                if year_id < 20:
                    next_active[sid] = {
                        "school_id": sch_id,
                        "grade_level_id": grd, # Grade does NOT advance!
                        "enrollment_status": "Enrolled",
                        "prior_perf": float(s_ability),
                    }
                    
        if year_id < 20:
            active_students = next_active
            
    df_enrollment = pd.DataFrame(enrollments_records)
    df_transfers = pd.DataFrame(transfers_records) if transfers_records else pd.DataFrame(columns=[
        "transfer_id", "student_id", "from_school_id", "to_school_id", "academic_year_id",
        "grade_level_id", "transfer_date", "transfer_timing", "transfer_reason"
    ])
    
    cohort_tracking = {
        "enrollment_latent_ability": enrollment_latent_ability,
        "enrollment_student_map": enrollment_student_map,
        "enrollment_school_map": enrollment_school_map,
        "enrollment_year_map": enrollment_year_map,
        "enrollment_grade_map": enrollment_grade_map,
        "enrollment_promotion_status": enrollment_promotion_status,
    }
    
    return df_enrollment, df_transfers, cohort_tracking
