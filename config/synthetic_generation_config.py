"""Synthetic Data Generation Configuration and Contract Specification.
Contains parameter definitions, random sub-seeds, geographic mappings,
cohort scaling estimates, and target specifications for Phase 4 generation.
Updated in Phase 3.1 with reconciled capacities, fictional names, and 9 balanced areas.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from pathlib import Path

@dataclass(frozen=True)
class GenerationSeeds:
    master_seed: int = 42
    student_seed: int = 42001
    school_seed: int = 42002
    teacher_seed: int = 42003
    enrollment_seed: int = 42004
    academic_seed: int = 42005
    attendance_seed: int = 42006
    homework_seed: int = 42007
    behavior_seed: int = 42008
    parent_seed: int = 42009
    finance_seed: int = 42010
    transfer_seed: int = 42011

@dataclass(frozen=True)
class PopulationScale:
    num_unique_students: int = 200_000
    num_schools: int = 20
    num_academic_years: int = 20
    
    # Reconciled Capacity & Scale Contract
    total_network_capacity: int = 76_500  # Sum of all 20 school capacities
    min_active_students_per_year: int = 48_000
    max_active_students_per_year: int = 65_000
    expected_total_enrollments_min: int = 1_050_000
    expected_total_enrollments_max: int = 1_280_000
    expected_student_duration_mean: float = 5.75  # years in system per unique student
    
    # Pilot Generation Gate Contract
    pilot_unique_students_min: int = 5_000
    pilot_unique_students_max: int = 10_000
    pilot_required_before_full: bool = True
    pilot_teachers_count: int = 400
    pilot_student_year_min: int = 52_500
    pilot_student_year_max: int = 64_000
    pilot_student_duration_min: float = 5.25
    pilot_student_duration_max: float = 6.25
    
    num_teachers_min: int = 2_800
    num_teachers_max: int = 3_800
    expected_transfers_min: int = 22_000
    expected_transfers_max: int = 42_000

@dataclass(frozen=True)
class TransferPolicy:
    transfer_timing: str = "BETWEEN_ACADEMIC_YEARS"
    allow_mid_year_transfers: bool = False
    annual_transfer_rate_mean: float = 0.035  # ~3.5% of active students transfer between years
    annual_transfer_rate_std: float = 0.008

@dataclass(frozen=True)
class TargetSpecification:
    regression_target: str = "Final_GPA_Score"
    regression_min: float = 0.0
    regression_max: float = 100.0
    expected_gpa_mean_range: Tuple[float, float] = (70.0, 78.0)
    expected_gpa_std_range: Tuple[float, float] = (10.0, 16.0)
    max_allowable_boundary_zero_rate: float = 0.001    # Max 0.1% exactly 0.0
    max_allowable_boundary_hundred_rate: float = 0.005 # Max 0.5% exactly 100.0
    
    classification_target: str = "At_Risk"
    selected_at_risk_definition: str = "COMPOSITE_MULTIDIMENSIONAL_OUTCOME"
    expected_at_risk_prevalence_min: float = 0.10
    expected_at_risk_prevalence_max: float = 0.18
    expected_at_risk_prevalence_target: float = 0.135  # ~13.5% design expectation

# ---------------------------------------------------------------------
# Proposed 20 Fictional Independent Schools & 9 Geographic Areas Mapping
# Every Area contains at least 2 schools (MIN schools_per_area >= 2)
# Every Governorate contains at least 2 schools (MIN schools_per_gov >= 2)
# Sum of capacities = 76,500
# ---------------------------------------------------------------------

SYNTHETIC_SCHOOLS_SPEC = [
    # -----------------------------------------------------------------
    # Governorate 1: Sana'a (5 Schools, 2 Areas)
    # -----------------------------------------------------------------
    # Area 1: Sana'a Central District (3 Schools)
    {
        "school_id": 1,
        "school_code": "SCH-01",
        "name_ar": "أكاديمية سماء المعرفة الأهلية",
        "name_en": "Samaa Al-Maarifa Fictional Academy",
        "governorate": "Sana'a",
        "area": "Sana'a Central District",
        "urban_rural": "Urban",
        "school_type": "Private",
        "gender_category": "Co-Educational",
        "establishment_year": 1998,
        "capacity": 4200,
        "primary_strength": "STEM",
        "baseline_quality_modifier": 0.35,
    },
    {
        "school_id": 2,
        "school_code": "SCH-02",
        "name_ar": "مجمع ينابيع العلوم التجريبي",
        "name_en": "Yanabee Al-Uloom Experimental Complex",
        "governorate": "Sana'a",
        "area": "Sana'a Central District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "All-Boys",
        "establishment_year": 1985,
        "capacity": 4800,
        "primary_strength": "Languages",
        "baseline_quality_modifier": 0.25,
    },
    {
        "school_id": 3,
        "school_code": "SCH-03",
        "name_ar": "ثانوية أفق المستقبل الحديثة",
        "name_en": "Ufoq Al-Mustaqbal Modern Secondary",
        "governorate": "Sana'a",
        "area": "Sana'a Central District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "All-Girls",
        "establishment_year": 1992,
        "capacity": 5200,
        "primary_strength": "Social_Sciences",
        "baseline_quality_modifier": 0.30,
    },
    # Area 2: Sana'a North District (2 Schools)
    {
        "school_id": 4,
        "school_code": "SCH-04",
        "name_ar": "صرح الأمل الافتراضي للتعليم",
        "name_en": "Sarh Al-Amal Educational Center",
        "governorate": "Sana'a",
        "area": "Sana'a North District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "Co-Educational",
        "establishment_year": 2004,
        "capacity": 3600,
        "primary_strength": "Technology",
        "baseline_quality_modifier": 0.15,
    },
    {
        "school_id": 5,
        "school_code": "SCH-05",
        "name_ar": "أكاديمية منارة الأجيال النموذجية",
        "name_en": "Manarat Al-Ajyal Model Academy",
        "governorate": "Sana'a",
        "area": "Sana'a North District",
        "urban_rural": "Urban",
        "school_type": "Private",
        "gender_category": "Co-Educational",
        "establishment_year": 2008,
        "capacity": 3200,
        "primary_strength": "Attendance_Culture",
        "baseline_quality_modifier": 0.20,
    },

    # -----------------------------------------------------------------
    # Governorate 2: Aden (4 Schools, 2 Areas)
    # -----------------------------------------------------------------
    # Area 3: Aden Coastal District (2 Schools)
    {
        "school_id": 6,
        "school_code": "SCH-06",
        "name_ar": "مجمع رواد الفكر التربوي",
        "name_en": "Rowad Al-Fikr Educational Complex",
        "governorate": "Aden",
        "area": "Aden Coastal District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "All-Boys",
        "establishment_year": 1978,
        "capacity": 4500,
        "primary_strength": "Social_Sciences",
        "baseline_quality_modifier": 0.20,
    },
    {
        "school_id": 7,
        "school_code": "SCH-07",
        "name_ar": "ثانوية قبس الضياء الحديثة",
        "name_en": "Qabas Al-Diyaa Modern Secondary",
        "governorate": "Aden",
        "area": "Aden Coastal District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "All-Girls",
        "establishment_year": 1984,
        "capacity": 4000,
        "primary_strength": "Languages",
        "baseline_quality_modifier": 0.30,
    },
    # Area 4: Aden Metro District (2 Schools)
    {
        "school_id": 8,
        "school_code": "SCH-08",
        "name_ar": "مدرسة نبراس المعالي المشتركة",
        "name_en": "Nebras Al-Maali Unified School",
        "governorate": "Aden",
        "area": "Aden Metro District",
        "urban_rural": "Urban",
        "school_type": "Private",
        "gender_category": "Co-Educational",
        "establishment_year": 2006,
        "capacity": 3800,
        "primary_strength": "STEM",
        "baseline_quality_modifier": 0.40,
    },
    {
        "school_id": 9,
        "school_code": "SCH-09",
        "name_ar": "أكاديمية جسور الإبداع العلمية",
        "name_en": "Jusoor Al-Ibdaa Science Academy",
        "governorate": "Aden",
        "area": "Aden Metro District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "Co-Educational",
        "establishment_year": 1999,
        "capacity": 3500,
        "primary_strength": "Remedial_Growth",
        "baseline_quality_modifier": -0.05,
    },

    # -----------------------------------------------------------------
    # Governorate 3: Taiz (4 Schools, 2 Areas)
    # -----------------------------------------------------------------
    # Area 5: Taiz City District (2 Schools)
    {
        "school_id": 10,
        "school_code": "SCH-10",
        "name_ar": "مجمع دار التفوق الأكاديمي",
        "name_en": "Dar Al-Tafawwoq Academic Complex",
        "governorate": "Taiz",
        "area": "Taiz City District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "All-Boys",
        "establishment_year": 1982,
        "capacity": 4600,
        "primary_strength": "STEM",
        "baseline_quality_modifier": 0.35,
    },
    {
        "school_id": 11,
        "school_code": "SCH-11",
        "name_ar": "ثانوية همم العزم الأهلية",
        "name_en": "Himam Al-Azm Private Secondary",
        "governorate": "Taiz",
        "area": "Taiz City District",
        "urban_rural": "Urban",
        "school_type": "Private",
        "gender_category": "All-Girls",
        "establishment_year": 1990,
        "capacity": 4200,
        "primary_strength": "Languages",
        "baseline_quality_modifier": 0.45,
    },
    # Area 6: Taiz Highland District (2 Schools)
    {
        "school_id": 12,
        "school_code": "SCH-12",
        "name_ar": "مدرسة بشائر الغد التنويرية",
        "name_en": "Bashaer Al-Ghad Enlightened School",
        "governorate": "Taiz",
        "area": "Taiz Highland District",
        "urban_rural": "Rural",
        "school_type": "Public",
        "gender_category": "Co-Educational",
        "establishment_year": 2002,
        "capacity": 3000,
        "primary_strength": "Attendance_Culture",
        "baseline_quality_modifier": 0.10,
    },
    {
        "school_id": 13,
        "school_code": "SCH-13",
        "name_ar": "أكاديمية وادي المعارف النموذجية",
        "name_en": "Wadi Al-Maaref Model Academy",
        "governorate": "Taiz",
        "area": "Taiz Highland District",
        "urban_rural": "Rural",
        "school_type": "Public",
        "gender_category": "Co-Educational",
        "establishment_year": 2005,
        "capacity": 2600,
        "primary_strength": "Remedial_Growth",
        "baseline_quality_modifier": -0.10,
    },

    # -----------------------------------------------------------------
    # Governorate 4: Ibb (3 Schools, 1 Area)
    # -----------------------------------------------------------------
    # Area 7: Ibb Central District (3 Schools)
    {
        "school_id": 14,
        "school_code": "SCH-14",
        "name_ar": "مجمع ريف التقدم التربوي",
        "name_en": "Reef Al-Taqaddum Educational Complex",
        "governorate": "Ibb",
        "area": "Ibb Central District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "All-Boys",
        "establishment_year": 1991,
        "capacity": 4400,
        "primary_strength": "STEM",
        "baseline_quality_modifier": 0.20,
    },
    {
        "school_id": 15,
        "school_code": "SCH-15",
        "name_ar": "ثانوية ساحل النخبة الحديثة",
        "name_en": "Sahel Al-Nokhba Modern Secondary",
        "governorate": "Ibb",
        "area": "Ibb Central District",
        "urban_rural": "Rural",
        "school_type": "Public",
        "gender_category": "All-Girls",
        "establishment_year": 1995,
        "capacity": 3800,
        "primary_strength": "Social_Sciences",
        "baseline_quality_modifier": 0.15,
    },
    {
        "school_id": 16,
        "school_code": "SCH-16",
        "name_ar": "مدرسة واحة المهارات المتقدمة",
        "name_en": "Wahat Al-Maharat Advanced School",
        "governorate": "Ibb",
        "area": "Ibb Central District",
        "urban_rural": "Rural",
        "school_type": "Public",
        "gender_category": "Co-Educational",
        "establishment_year": 2003,
        "capacity": 2800,
        "primary_strength": "Remedial_Growth",
        "baseline_quality_modifier": -0.15,
    },

    # -----------------------------------------------------------------
    # Governorate 5: Hadhramaut (2 Schools, 1 Area)
    # -----------------------------------------------------------------
    # Area 8: Hadhramaut Valley District (2 Schools)
    {
        "school_id": 17,
        "school_code": "SCH-17",
        "name_ar": "أكاديمية منبر الريادة العلمية",
        "name_en": "Minbar Al-Riyada Science Academy",
        "governorate": "Hadhramaut",
        "area": "Hadhramaut Valley District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "All-Boys",
        "establishment_year": 1997,
        "capacity": 4000,
        "primary_strength": "STEM",
        "baseline_quality_modifier": 0.45,
    },
    {
        "school_id": 18,
        "school_code": "SCH-18",
        "name_ar": "ثانوية منارة الفضيلة النموذجية",
        "name_en": "Manarat Al-Fadila Model Secondary",
        "governorate": "Hadhramaut",
        "area": "Hadhramaut Valley District",
        "urban_rural": "Urban",
        "school_type": "Private",
        "gender_category": "All-Girls",
        "establishment_year": 2007,
        "capacity": 3500,
        "primary_strength": "Languages",
        "baseline_quality_modifier": 0.35,
    },

    # -----------------------------------------------------------------
    # Governorate 6: Hodeidah (2 Schools, 1 Area)
    # -----------------------------------------------------------------
    # Area 9: Hodeidah Coast District (2 Schools)
    {
        "school_id": 19,
        "school_code": "SCH-19",
        "name_ar": "مجمع شمس الإشراق التربوي",
        "name_en": "Shams Al-Ishraq Educational Complex",
        "governorate": "Hodeidah",
        "area": "Hodeidah Coast District",
        "urban_rural": "Urban",
        "school_type": "Public",
        "gender_category": "Co-Educational",
        "establishment_year": 1986,
        "capacity": 4100,
        "primary_strength": "Remedial_Growth",
        "baseline_quality_modifier": -0.10,
    },
    {
        "school_id": 20,
        "school_code": "SCH-20",
        "name_ar": "مدرسة أوتاد التطوير التعليمية",
        "name_en": "Awtad Al-Tatweer Educational Institute",
        "governorate": "Hodeidah",
        "area": "Hodeidah Coast District",
        "urban_rural": "Rural",
        "school_type": "Public",
        "gender_category": "Co-Educational",
        "establishment_year": 2001,
        "capacity": 2700,
        "primary_strength": "Vocational_Applied",
        "baseline_quality_modifier": -0.25,
    },
]

# Subject Catalog Definition
SYNTHETIC_SUBJECTS_SPEC = [
    {"code": "SUB-ARB", "name_ar": "اللغة العربية", "name_en": "Arabic Language", "category": "Languages", "difficulty": "Intermediate"},
    {"code": "SUB-ENG", "name_ar": "اللغة الإنجليزية", "name_en": "English Language", "category": "Languages", "difficulty": "Advanced"},
    {"code": "SUB-MTH", "name_ar": "الرياضيات", "name_en": "Mathematics", "category": "STEM", "difficulty": "Advanced"},
    {"code": "SUB-SCI", "name_ar": "العلوم العامة", "name_en": "General Science", "category": "STEM", "difficulty": "Intermediate"},
    {"code": "SUB-PHY", "name_ar": "الفيزياء", "name_en": "Physics", "category": "STEM", "difficulty": "Advanced"},
    {"code": "SUB-CHM", "name_ar": "الكيمياء", "name_en": "Chemistry", "category": "STEM", "difficulty": "Advanced"},
    {"code": "SUB-BIO", "name_ar": "الأحياء", "name_en": "Biology", "category": "STEM", "difficulty": "Intermediate"},
    {"code": "SUB-SOC", "name_ar": "الدراسات الاجتماعية", "name_en": "Social Studies", "category": "Social_Sciences", "difficulty": "Foundational"},
    {"code": "SUB-ISL", "name_ar": "التربية الإسلامية", "name_en": "Islamic Studies", "category": "Religious_Studies", "difficulty": "Foundational"},
    {"code": "SUB-CMP", "name_ar": "الحاسوب وتكنولوجيا المعلومات", "name_en": "Computer Science & IT", "category": "STEM", "difficulty": "Intermediate"},
]

# Progression and Transition Probability Models
LONGITUDINAL_TRANSITION_PROBABILITIES = {
    "annual_promotion_rate": 0.87,    # Base probability of normal grade promotion
    "annual_repetition_rate": 0.08,   # Base probability of repeating the grade
    "annual_withdrawal_rate": 0.05,   # Base probability of dropping out / withdrawal
    "transfer_probability_among_promoted": 0.035, # ~3.5% transfer to another school
    "max_grade_order": 12,            # Grade 12 students graduate if promoted
}

# Controlled Missingness Plan
CONTROLLED_MISSINGNESS_PLAN = {
    "Fact_Attendance.late_days": {"rate": 0.025, "mechanism": "MCAR"},
    "Fact_Behavior.classroom_engagement_score": {"rate": 0.035, "mechanism": "MAR (higher in crowded classes)"},
    "Fact_Parent_Engagement.notification_response_rate": {"rate": 0.040, "mechanism": "MAR (rural/low app adoption)"},
    "Fact_Finance.payment_date": {"rate": 0.050, "mechanism": "MAR (unpaid balances have null date)"},
    "Fact_Teacher_Performance.training_hours_completed": {"rate": 0.020, "mechanism": "MCAR"},
}

seeds = GenerationSeeds()
scale = PopulationScale()
transfer_policy = TransferPolicy()
target_spec = TargetSpecification()
