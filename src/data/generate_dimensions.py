"""Dimension Tables Generator.
Generates administrative, geographic, structural, temporal, and curriculum dimensions:
- Dim_Governorates (6)
- Dim_Areas (9 balanced districts)
- Dim_Schools (20 fictional independent institutions)
- Dim_Academic_Years (20 consecutive cycles)
- Dim_Grade_Levels (12 grades)
- Dim_Subjects (10 curriculum disciplines)
- Bridge_Grade_Subjects (Curriculum mapping)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
from typing import Dict
from config.synthetic_generation_config import (
    SYNTHETIC_SCHOOLS_SPEC,
    SYNTHETIC_SUBJECTS_SPEC,
)
from config.project_config import EXACT_20_ACADEMIC_YEARS

def generate_governorates() -> pd.DataFrame:
    """Generate the 6 administrative governorates in Yemen."""
    gov_data = [
        {"governorate_id": 1, "governorate_name_ar": "صنعاء", "governorate_name_en": "Sana'a", "country_name": "Yemen"},
        {"governorate_id": 2, "governorate_name_ar": "عدن", "governorate_name_en": "Aden", "country_name": "Yemen"},
        {"governorate_id": 3, "governorate_name_ar": "تعز", "governorate_name_en": "Taiz", "country_name": "Yemen"},
        {"governorate_id": 4, "governorate_name_ar": "إب", "governorate_name_en": "Ibb", "country_name": "Yemen"},
        {"governorate_id": 5, "governorate_name_ar": "حضرموت", "governorate_name_en": "Hadhramaut", "country_name": "Yemen"},
        {"governorate_id": 6, "governorate_name_ar": "الحديدة", "governorate_name_en": "Hodeidah", "country_name": "Yemen"},
    ]
    return pd.DataFrame(gov_data)

def generate_areas(df_gov: pd.DataFrame) -> pd.DataFrame:
    """Generate the 9 balanced districts where each district contains at least 2 schools."""
    gov_map = {row["governorate_name_en"]: row["governorate_id"] for _, row in df_gov.iterrows()}
    
    areas_data = [
        {"area_id": 1, "area_name_ar": "مديرية مركز صنعاء", "area_name_en": "Sana'a Central District", "governorate_id": gov_map["Sana'a"], "area_type": "Urban"},
        {"area_id": 2, "area_name_ar": "مديرية شمال صنعاء", "area_name_en": "Sana'a North District", "governorate_id": gov_map["Sana'a"], "area_type": "Semi-Urban"},
        {"area_id": 3, "area_name_ar": "مديرية ساحل عدن", "area_name_en": "Aden Coastal District", "governorate_id": gov_map["Aden"], "area_type": "Urban"},
        {"area_id": 4, "area_name_ar": "مديرية حاضرة عدن", "area_name_en": "Aden Metro District", "governorate_id": gov_map["Aden"], "area_type": "Urban"},
        {"area_id": 5, "area_name_ar": "مديرية مدينة تعز", "area_name_en": "Taiz City District", "governorate_id": gov_map["Taiz"], "area_type": "Urban"},
        {"area_id": 6, "area_name_ar": "مديرية ريف تعز الجبلي", "area_name_en": "Taiz Highland District", "governorate_id": gov_map["Taiz"], "area_type": "Rural"},
        {"area_id": 7, "area_name_ar": "مديرية وسط إب", "area_name_en": "Ibb Central District", "governorate_id": gov_map["Ibb"], "area_type": "Semi-Urban"},
        {"area_id": 8, "area_name_ar": "مديرية وادي حضرموت", "area_name_en": "Hadhramaut Valley District", "governorate_id": gov_map["Hadhramaut"], "area_type": "Urban"},
        {"area_id": 9, "area_name_ar": "مديرية ساحل الحديدة", "area_name_en": "Hodeidah Coast District", "governorate_id": gov_map["Hodeidah"], "area_type": "Urban"},
    ]
    return pd.DataFrame(areas_data)

def generate_schools(df_gov: pd.DataFrame, df_areas: pd.DataFrame) -> pd.DataFrame:
    """Generate the 20 fictional independent schools with reconciled capacity."""
    gov_map = {row["governorate_name_en"]: row["governorate_id"] for _, row in df_gov.iterrows()}
    area_map = {row["area_name_en"]: row["area_id"] for _, row in df_areas.iterrows()}
    
    schools_list = []
    for s in SYNTHETIC_SCHOOLS_SPEC:
        schools_list.append({
            "school_id": s["school_id"],
            "school_code": s["school_code"],
            "school_name_ar": s["name_ar"],
            "school_name_en": s["name_en"],
            "governorate_id": gov_map[s["governorate"]],
            "area_id": area_map[s["area"]],
            "city_name": s["governorate"],
            "school_type": s["school_type"],
            "gender_category": s["gender_category"],
            "establishment_year": s["establishment_year"],
            "capacity": s["capacity"],
            "urban_rural": "Rural" if s["urban_rural"] == "Rural" else "Urban",
            "latitude": 15.35 + (s["school_id"] * 0.05),
            "longitude": 44.20 + (s["school_id"] * 0.04),
            "status": "Active",
        })
    return pd.DataFrame(schools_list)

def generate_academic_years() -> pd.DataFrame:
    """Generate exactly 20 academic years with explicit term 1 cutoff timestamps."""
    years_data = []
    for idx, year_code in enumerate(EXACT_20_ACADEMIC_YEARS, start=1):
        start_y, end_y = map(int, year_code.split("/"))
        era = "Baseline_Era" if start_y < 2013 else ("Transition_Era" if start_y < 2020 else "Modern_Era")
        is_curr = 1 if year_code == "2025/2026" else 0
        years_data.append({
            "year_id": idx,
            "academic_year_code": year_code,
            "start_year": start_y,
            "end_year": end_y,
            "start_date": f"{start_y}-09-01",
            "term1_end_date": f"{end_y}-01-15",
            "end_date": f"{end_y}-06-30",
            "is_current_year": is_curr,
            "education_era": era,
        })
    return pd.DataFrame(years_data)

def generate_grade_levels() -> pd.DataFrame:
    """Generate 12 primary and secondary grade levels."""
    grades = []
    for g in range(1, 13):
        if g <= 6:
            stage = "Primary"
        elif g <= 9:
            stage = "Lower_Secondary"
        else:
            stage = "Upper_Secondary"
        grades.append({
            "grade_level_id": g,
            "grade_code": f"G{g}",
            "grade_name_ar": f"الصف {g}",
            "grade_name_en": f"Grade {g}",
            "educational_stage": stage,
            "grade_order": g,
        })
    return pd.DataFrame(grades)

def generate_subjects() -> pd.DataFrame:
    """Generate the 10 curriculum disciplines."""
    subjects = []
    for idx, s in enumerate(SYNTHETIC_SUBJECTS_SPEC, start=1):
        subjects.append({
            "subject_id": idx,
            "subject_code": s["code"],
            "subject_name_ar": s["name_ar"],
            "subject_name_en": s["name_en"],
            "subject_category": s["category"],
            "max_score": 100.0,
            "pass_mark": 50.0,
            "difficulty_band": s["difficulty"],
        })
    return pd.DataFrame(subjects)

def generate_bridge_grade_subjects(df_grades: pd.DataFrame, df_subjects: pd.DataFrame) -> pd.DataFrame:
    """Map subjects to appropriate grade levels."""
    bridge_records = []
    bridge_id = 1
    subj_map = {row["subject_code"]: row["subject_id"] for _, row in df_subjects.iterrows()}
    
    for g in range(1, 13):
        # Foundational subjects for all grades
        base_codes = ["SUB-ARB", "SUB-ENG", "SUB-MTH", "SUB-ISL"]
        
        if g <= 6:
            # Primary: General Science, Social Studies
            codes = base_codes + ["SUB-SCI", "SUB-SOC"]
        elif g <= 9:
            # Lower Secondary: General Science, Social Studies, Computing
            codes = base_codes + ["SUB-SCI", "SUB-SOC", "SUB-CMP"]
        else:
            # Upper Secondary: Specific Sciences (Physics, Chem, Bio), Computing, Social
            codes = base_codes + ["SUB-PHY", "SUB-CHM", "SUB-BIO", "SUB-CMP", "SUB-SOC"]
            
        for c in codes:
            bridge_records.append({
                "bridge_id": bridge_id,
                "grade_level_id": g,
                "subject_id": subj_map[c],
                "credit_hours": 2.0 if c in ["SUB-MTH", "SUB-ARB"] else 1.0,
                "is_mandatory": 1,
            })
            bridge_id += 1
            
    return pd.DataFrame(bridge_records)

def generate_all_dimensions() -> Dict[str, pd.DataFrame]:
    """Generate and return all foundational dimensions."""
    df_gov = generate_governorates()
    df_areas = generate_areas(df_gov)
    df_schools = generate_schools(df_gov, df_areas)
    df_years = generate_academic_years()
    df_grades = generate_grade_levels()
    df_subjects = generate_subjects()
    df_bridge = generate_bridge_grade_subjects(df_grades, df_subjects)
    
    return {
        "Dim_Governorates": df_gov,
        "Dim_Areas": df_areas,
        "Dim_Schools": df_schools,
        "Dim_Academic_Years": df_years,
        "Dim_Grade_Levels": df_grades,
        "Dim_Subjects": df_subjects,
        "Bridge_Grade_Subjects": df_bridge,
    }
