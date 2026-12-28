"""Teachers Dimension Generator.
Generates instructional staff with qualifications, experience, and specialization.
Maintains internal latent instructional effectiveness during generation without exporting it.
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict

def generate_teachers(
    num_teachers: int, 
    seed: int = 42003
) -> Tuple[pd.DataFrame, Dict[int, float]]:
    """Generate teacher population.
    Returns:
        df_teachers: Public table conforming to schema (Dim_Teachers)
        latent_teacher_effects: Internal dictionary {teacher_id: effect} (GENERATOR-ONLY)
    """
    rng = np.random.default_rng(seed)
    
    qual_choices = ["Bachelor", "Master", "Higher_Diploma", "PhD"]
    qual_probs = [0.74, 0.16, 0.07, 0.03]
    
    spec_choices = [
        "Arabic Language", "English Literature", "Pure Mathematics", 
        "Physics", "Chemistry", "Biology", "History & Social Studies", 
        "Islamic Jurisprudence", "Computer Engineering", "General Education"
    ]
    
    genders = rng.choice(["M", "F"], size=num_teachers, p=[0.52, 0.48])
    quals = rng.choice(qual_choices, size=num_teachers, p=qual_probs)
    specs = rng.choice(spec_choices, size=num_teachers)
    
    # Right-skewed years of experience
    raw_exp = rng.gamma(shape=2.2, scale=3.5, size=num_teachers)
    experience = np.clip(np.round(raw_exp).astype(int), 0, 42)
    
    # Realistic hire year (between 1980 and 2024 based on experience)
    hire_years = np.clip(2025 - experience, 1980, 2025)
    
    # Internal latent teacher effect: tau_j ~ N(0, 0.35^2) + small bonus for experience/qualification
    qual_bonus = np.array([0.0 if q == "Bachelor" else (0.10 if q == "Higher_Diploma" else (0.20 if q == "Master" else 0.30)) for q in quals])
    latent_effects = rng.normal(0.0, 0.25, size=num_teachers) + (experience * 0.008) + qual_bonus
    
    teachers_list = []
    latent_map = {}
    
    for i in range(num_teachers):
        tid = i + 1
        tcode = f"TCH-{tid:05d}"
        teachers_list.append({
            "teacher_id": tid,
            "teacher_code": tcode,
            "gender": genders[i],
            "qualification_level": quals[i],
            "specialization": specs[i],
            "years_experience": int(experience[i]),
            "hire_year": int(hire_years[i]),
            "employment_status": "Full-Time" if rng.random() > 0.08 else "Contract",
        })
        latent_map[tid] = float(latent_effects[i])
        
    df_teachers = pd.DataFrame(teachers_list)
    return df_teachers, latent_map
