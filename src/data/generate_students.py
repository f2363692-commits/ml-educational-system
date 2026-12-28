"""Students Dimension Generator.
Generates unique student identities, demographics, home location, and entry cohort.
Maintains internal latent cognitive ability and home support coefficients strictly in memory.
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any

def generate_students(
    num_unique_students: int,
    df_schools: pd.DataFrame,
    seed: int = 42001
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Generate unique student population and internal latent traits.
    
    Returns:
        df_students: Clean public Dim_Students table (strictly zero latent variables)
        latent_traits: Internal dict containing latent_ability and latent_home_support
    """
    rng = np.random.default_rng(seed)
    
    # 1. Demographics
    genders = rng.choice(["M", "F"], size=num_unique_students, p=[0.515, 0.485])
    
    # 2. Initial School Assignment (weighted proportionally by school capacity)
    school_ids = df_schools["school_id"].values
    capacities = df_schools["capacity"].values.astype(float)
    school_probs = capacities / capacities.sum()
    initial_schools = rng.choice(school_ids, size=num_unique_students, p=school_probs)
    
    # Lookup governorate and area from initial school
    school_info_map = df_schools.set_index("school_id")[["governorate_id", "area_id"]].to_dict("index")
    home_govs = np.array([school_info_map[s]["governorate_id"] for s in initial_schools])
    home_areas = np.array([school_info_map[s]["area_id"] for s in initial_schools])
    
    # 3. Entry Year Cohort Distribution across 20 years
    # Year 1 starts with a balanced foundation across all 12 grades (~22% of total students)
    # Remaining students enter gradually in Years 2 through 20 (~4.1% per year)
    y1_prob = 0.22
    later_years_prob = (1.0 - y1_prob) / 19.0
    year_probs = [y1_prob] + [later_years_prob] * 19
    entry_year_ids = rng.choice(np.arange(1, 21), size=num_unique_students, p=year_probs)
    
    # 4. Entry Grade Level
    # Year 1 entrants are distributed across grades 1 to 12
    # Later entrants enter at key educational milestones (55% Grade 1, 25% Grade 7, 20% Grade 10)
    entry_grades = np.empty(num_unique_students, dtype=int)
    is_y1 = (entry_year_ids == 1)
    
    # Year 1: uniform across grades 1-12
    entry_grades[is_y1] = rng.integers(1, 13, size=np.sum(is_y1))
    
    # Years 2-20: Stage entry (Grade 1 Primary, Grade 7 Middle, Grade 10 Secondary)
    later_count = np.sum(~is_y1)
    entry_grades[~is_y1] = rng.choice([1, 7, 10], size=later_count, p=[0.55, 0.25, 0.20])
    
    # 5. Birth Date based on entry grade and entry year
    # Entry calendar year: 2006 + (entry_year_id - 1)
    # Entry age: Grade + 5 + N(0, 0.5^2)
    entry_cal_years = 2006 + (entry_year_ids - 1)
    nominal_ages = entry_grades + 5.5 + rng.normal(0, 0.4, size=num_unique_students)
    nominal_ages = np.clip(nominal_ages, entry_grades + 5, entry_grades + 8)
    birth_years = np.round(entry_cal_years - nominal_ages).astype(int)
    birth_months = rng.integers(1, 13, size=num_unique_students)
    birth_days = rng.integers(1, 29, size=num_unique_students)
    
    birth_dates = [f"{by:04d}-{bm:02d}-{bd:02d}" for by, bm, bd in zip(birth_years, birth_months, birth_days)]
    
    # 6. Generator-Only Internal Latent Traits (STRICTLY IN-MEMORY)
    latent_ability = rng.normal(0.0, 1.0, size=num_unique_students)
    latent_home_support = rng.normal(0.0, 1.0, size=num_unique_students) + (0.25 * latent_ability)
    
    students_list = []
    for i in range(num_unique_students):
        sid = i + 1
        scode = f"STD-{sid:06d}"
        students_list.append({
            "student_id": sid,
            "student_code": scode,
            "gender": genders[i],
            "birth_date": birth_dates[i],
            "home_governorate_id": int(home_govs[i]),
            "home_area_id": int(home_areas[i]),
            "initial_enrollment_year_id": int(entry_year_ids[i]),
            "initial_school_id": int(initial_schools[i]),
            "status": "Active",
        })
        
    df_students = pd.DataFrame(students_list)
    latent_traits = {
        "latent_ability": latent_ability,
        "latent_home_support": latent_home_support,
        "entry_grade": entry_grades,
        "entry_year_id": entry_year_ids,
        "initial_school_id": initial_schools,
    }
    
    return df_students, latent_traits
