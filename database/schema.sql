-- =====================================================================
-- INTELLIGENT EDUCATIONAL ANALYTICS & SCHOOL RECOMMENDATION SYSTEM
-- RELATIONAL DATABASE DDL SCHEMA (SQLite & SQL-Compliant)
-- Target: 200,000 Unique Students | 20 Independent Schools | 20 Academic Years
-- =====================================================================

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------
-- 1. GEOGRAPHIC & ADMINISTRATIVE DIMENSIONS
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Dim_Governorates (
    governorate_id INTEGER PRIMARY KEY,
    governorate_name_ar TEXT NOT NULL UNIQUE,
    governorate_name_en TEXT NOT NULL UNIQUE,
    country_name TEXT NOT NULL DEFAULT 'Yemen',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS Dim_Areas (
    area_id INTEGER PRIMARY KEY,
    area_name_ar TEXT NOT NULL,
    area_name_en TEXT NOT NULL,
    governorate_id INTEGER NOT NULL REFERENCES Dim_Governorates(governorate_id) ON DELETE RESTRICT,
    area_type TEXT CHECK(area_type IN ('Urban', 'Semi-Urban', 'Rural')) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(governorate_id, area_name_en)
);

CREATE TABLE IF NOT EXISTS Dim_Schools (
    school_id INTEGER PRIMARY KEY,
    school_code TEXT NOT NULL UNIQUE,
    school_name_ar TEXT NOT NULL UNIQUE,
    school_name_en TEXT NOT NULL UNIQUE,
    governorate_id INTEGER NOT NULL REFERENCES Dim_Governorates(governorate_id) ON DELETE RESTRICT,
    area_id INTEGER NOT NULL REFERENCES Dim_Areas(area_id) ON DELETE RESTRICT,
    city_name TEXT NOT NULL,
    school_type TEXT CHECK(school_type IN ('Public', 'Private')) NOT NULL,
    gender_category TEXT CHECK(gender_category IN ('All-Boys', 'All-Girls', 'Co-Educational')) NOT NULL,
    establishment_year INTEGER CHECK(establishment_year BETWEEN 1950 AND 2025) NOT NULL,
    capacity INTEGER CHECK(capacity BETWEEN 200 AND 15000) NOT NULL,
    urban_rural TEXT CHECK(urban_rural IN ('Urban', 'Rural')) NOT NULL,
    latitude REAL CHECK(latitude BETWEEN 11.0 AND 19.5),
    longitude REAL CHECK(longitude BETWEEN 41.5 AND 54.5),
    status TEXT CHECK(status IN ('Active', 'Suspended', 'Closed')) NOT NULL DEFAULT 'Active',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------------------
-- 2. ACADEMIC TIME, STRUCTURE & CURRICULUM DIMENSIONS
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Dim_Academic_Years (
    year_id INTEGER PRIMARY KEY,
    academic_year_code TEXT NOT NULL UNIQUE,
    start_year INTEGER NOT NULL UNIQUE,
    end_year INTEGER NOT NULL UNIQUE,
    start_date DATE NOT NULL,
    term1_end_date DATE NOT NULL,
    end_date DATE NOT NULL,
    is_current_year INTEGER CHECK(is_current_year IN (0, 1)) NOT NULL DEFAULT 0,
    education_era TEXT CHECK(education_era IN ('Baseline_Era', 'Transition_Era', 'Modern_Era')) NOT NULL,
    CHECK(end_year = start_year + 1),
    CHECK(start_date < term1_end_date AND term1_end_date < end_date)
);

CREATE TABLE IF NOT EXISTS Dim_Grade_Levels (
    grade_level_id INTEGER PRIMARY KEY,
    grade_code TEXT NOT NULL UNIQUE,
    grade_name_ar TEXT NOT NULL,
    grade_name_en TEXT NOT NULL,
    educational_stage TEXT CHECK(educational_stage IN ('Primary', 'Lower_Secondary', 'Upper_Secondary')) NOT NULL,
    grade_order INTEGER NOT NULL UNIQUE CHECK(grade_order BETWEEN 1 AND 12)
);

CREATE TABLE IF NOT EXISTS Dim_Subjects (
    subject_id INTEGER PRIMARY KEY,
    subject_code TEXT NOT NULL UNIQUE,
    subject_name_ar TEXT NOT NULL UNIQUE,
    subject_name_en TEXT NOT NULL UNIQUE,
    subject_category TEXT CHECK(subject_category IN ('Languages', 'STEM', 'Social_Sciences', 'Religious_Studies', 'Arts_Physical')) NOT NULL,
    max_score REAL NOT NULL DEFAULT 100.0 CHECK(max_score > 0),
    pass_mark REAL NOT NULL DEFAULT 50.0 CHECK(pass_mark > 0 AND pass_mark <= max_score),
    difficulty_band TEXT CHECK(difficulty_band IN ('Foundational', 'Intermediate', 'Advanced')) NOT NULL DEFAULT 'Intermediate'
);

CREATE TABLE IF NOT EXISTS Bridge_Grade_Subjects (
    bridge_id INTEGER PRIMARY KEY,
    grade_level_id INTEGER NOT NULL REFERENCES Dim_Grade_Levels(grade_level_id) ON DELETE CASCADE,
    subject_id INTEGER NOT NULL REFERENCES Dim_Subjects(subject_id) ON DELETE CASCADE,
    credit_hours REAL NOT NULL DEFAULT 1.0 CHECK(credit_hours > 0),
    is_mandatory INTEGER CHECK(is_mandatory IN (0, 1)) NOT NULL DEFAULT 1,
    UNIQUE(grade_level_id, subject_id)
);

CREATE TABLE IF NOT EXISTS Dim_Classes (
    class_id INTEGER PRIMARY KEY,
    class_code TEXT NOT NULL,
    school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE CASCADE,
    academic_year_id INTEGER NOT NULL REFERENCES Dim_Academic_Years(year_id) ON DELETE CASCADE,
    grade_level_id INTEGER NOT NULL REFERENCES Dim_Grade_Levels(grade_level_id) ON DELETE RESTRICT,
    section_name TEXT NOT NULL,
    room_number TEXT,
    capacity INTEGER NOT NULL CHECK(capacity BETWEEN 15 AND 60),
    class_type TEXT CHECK(class_type IN ('Standard', 'Advanced', 'Remedial', 'General')) NOT NULL DEFAULT 'Standard',
    UNIQUE(school_id, academic_year_id, grade_level_id, section_name)
);

-- ---------------------------------------------------------------------
-- 3. HUMAN CAPITAL DIMENSIONS (STUDENTS & TEACHERS)
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Dim_Students (
    student_id INTEGER PRIMARY KEY,
    student_code TEXT NOT NULL UNIQUE,
    gender TEXT CHECK(gender IN ('M', 'F')) NOT NULL,
    birth_date DATE NOT NULL,
    home_governorate_id INTEGER NOT NULL REFERENCES Dim_Governorates(governorate_id) ON DELETE RESTRICT,
    home_area_id INTEGER NOT NULL REFERENCES Dim_Areas(area_id) ON DELETE RESTRICT,
    initial_enrollment_year_id INTEGER NOT NULL REFERENCES Dim_Academic_Years(year_id) ON DELETE RESTRICT,
    initial_school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE RESTRICT,
    status TEXT CHECK(status IN ('Active', 'Graduated', 'Transferred', 'Withdrawn', 'Suspended')) NOT NULL DEFAULT 'Active',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS Dim_Teachers (
    teacher_id INTEGER PRIMARY KEY,
    teacher_code TEXT NOT NULL UNIQUE,
    gender TEXT CHECK(gender IN ('M', 'F')) NOT NULL,
    qualification_level TEXT CHECK(qualification_level IN ('Diploma', 'Bachelor', 'Higher_Diploma', 'Master', 'PhD')) NOT NULL,
    specialization TEXT NOT NULL,
    years_experience INTEGER CHECK(years_experience BETWEEN 0 AND 50) NOT NULL,
    hire_year INTEGER CHECK(hire_year BETWEEN 1970 AND 2026) NOT NULL,
    employment_status TEXT CHECK(employment_status IN ('Full-Time', 'Part-Time', 'Contract', 'On-Leave', 'Resigned')) NOT NULL DEFAULT 'Full-Time',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------------------
-- 4. STUDENT CORE ENROLLMENT FACT
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Fact_Student_Enrollment (
    enrollment_id INTEGER PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES Dim_Students(student_id) ON DELETE CASCADE,
    school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE RESTRICT,
    academic_year_id INTEGER NOT NULL REFERENCES Dim_Academic_Years(year_id) ON DELETE RESTRICT,
    grade_level_id INTEGER NOT NULL REFERENCES Dim_Grade_Levels(grade_level_id) ON DELETE RESTRICT,
    class_id INTEGER NOT NULL REFERENCES Dim_Classes(class_id) ON DELETE RESTRICT,
    enrollment_date DATE NOT NULL,
    enrollment_status TEXT CHECK(enrollment_status IN ('Enrolled', 'Transferred_In', 'Transferred_Out', 'Withdrawn', 'Completed')) NOT NULL DEFAULT 'Enrolled',
    promotion_status TEXT CHECK(promotion_status IN ('Pending', 'Promoted', 'Repeated', 'Graduated', 'Withdrawn')) NOT NULL DEFAULT 'Pending',
    withdrawal_date DATE,
    UNIQUE(student_id, academic_year_id)
);

-- ---------------------------------------------------------------------
-- 5. ACADEMIC PERFORMANCE FACTS (TERM 1 VS FUTURE TERM 2 / ANNUAL)
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Fact_Academic_Records (
    academic_record_id INTEGER PRIMARY KEY,
    enrollment_id INTEGER NOT NULL UNIQUE REFERENCES Fact_Student_Enrollment(enrollment_id) ON DELETE CASCADE,
    -- Term 1 Metrics (Available at End of Term 1 Cutoff)
    term1_gpa REAL CHECK(term1_gpa BETWEEN 0.0 AND 100.0),
    term1_credits_passed REAL CHECK(term1_credits_passed >= 0),
    term1_failed_subjects_count INTEGER CHECK(term1_failed_subjects_count >= 0),
    -- Future Outcomes (Term 2 / Annual - STRICTLY LEAKAGE IF USED IN FEATURES)
    term2_gpa REAL CHECK(term2_gpa BETWEEN 0.0 AND 100.0),
    term2_credits_passed REAL CHECK(term2_credits_passed >= 0),
    term2_failed_subjects_count INTEGER CHECK(term2_failed_subjects_count >= 0),
    final_gpa_score REAL CHECK(final_gpa_score BETWEEN 0.0 AND 100.0), -- MAIN REGRESSION TARGET
    annual_passed INTEGER CHECK(annual_passed IN (0, 1)),
    at_risk INTEGER CHECK(at_risk IN (0, 1)), -- MAIN CLASSIFICATION TARGET (DERIVED FUTURE GROUND TRUTH)
    academic_standing TEXT CHECK(academic_standing IN ('Excellent', 'Very_Good', 'Good', 'Pass', 'Fail', 'Repeater', 'Withdrawn')),
    annual_class_rank INTEGER CHECK(annual_class_rank > 0)
);

CREATE TABLE IF NOT EXISTS Fact_Subject_Assessments (
    assessment_id INTEGER PRIMARY KEY,
    enrollment_id INTEGER NOT NULL REFERENCES Fact_Student_Enrollment(enrollment_id) ON DELETE CASCADE,
    subject_id INTEGER NOT NULL REFERENCES Dim_Subjects(subject_id) ON DELETE RESTRICT,
    term INTEGER CHECK(term IN (1, 2)) NOT NULL,
    quiz_score REAL CHECK(quiz_score BETWEEN 0.0 AND 20.0),
    oral_score REAL CHECK(oral_score BETWEEN 0.0 AND 10.0),
    coursework_score REAL CHECK(coursework_score BETWEEN 0.0 AND 20.0),
    midterm_score REAL CHECK(midterm_score BETWEEN 0.0 AND 20.0),
    term_final_exam_score REAL CHECK(term_final_exam_score BETWEEN 0.0 AND 30.0),
    term_total_score REAL CHECK(term_total_score BETWEEN 0.0 AND 100.0) NOT NULL,
    is_term_passed INTEGER CHECK(is_term_passed IN (0, 1)) NOT NULL,
    assessment_date DATE NOT NULL,
    UNIQUE(enrollment_id, subject_id, term)
);

-- ---------------------------------------------------------------------
-- 6. BEHAVIORAL, ATTENDANCE & ENGAGEMENT FACTS (TERM-SEPARATED)
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Fact_Attendance (
    attendance_id INTEGER PRIMARY KEY,
    enrollment_id INTEGER NOT NULL REFERENCES Fact_Student_Enrollment(enrollment_id) ON DELETE CASCADE,
    term INTEGER CHECK(term IN (1, 2)) NOT NULL,
    school_days_count INTEGER NOT NULL CHECK(school_days_count BETWEEN 40 AND 120),
    present_days INTEGER NOT NULL CHECK(present_days >= 0),
    excused_absence_days INTEGER NOT NULL CHECK(excused_absence_days >= 0),
    unexcused_absence_days INTEGER NOT NULL CHECK(unexcused_absence_days >= 0),
    late_days INTEGER CHECK(late_days >= 0),
    attendance_rate REAL NOT NULL CHECK(attendance_rate BETWEEN 0.0 AND 100.0),
    chronic_absence_flag INTEGER CHECK(chronic_absence_flag IN (0, 1)) NOT NULL DEFAULT 0,
    CHECK(present_days + excused_absence_days + unexcused_absence_days = school_days_count),
    UNIQUE(enrollment_id, term)
);

CREATE TABLE IF NOT EXISTS Fact_Homework (
    homework_id INTEGER PRIMARY KEY,
    enrollment_id INTEGER NOT NULL REFERENCES Fact_Student_Enrollment(enrollment_id) ON DELETE CASCADE,
    subject_id INTEGER NOT NULL REFERENCES Dim_Subjects(subject_id) ON DELETE RESTRICT,
    term INTEGER CHECK(term IN (1, 2)) NOT NULL,
    assignments_assigned INTEGER NOT NULL CHECK(assignments_assigned >= 0),
    assignments_submitted INTEGER NOT NULL CHECK(assignments_submitted >= 0),
    late_submissions INTEGER NOT NULL CHECK(late_submissions >= 0),
    average_score REAL CHECK(average_score BETWEEN 0.0 AND 100.0),
    completion_rate REAL NOT NULL CHECK(completion_rate BETWEEN 0.0 AND 100.0),
    CHECK(assignments_submitted <= assignments_assigned),
    CHECK(late_submissions <= assignments_submitted),
    UNIQUE(enrollment_id, subject_id, term)
);

CREATE TABLE IF NOT EXISTS Fact_Behavior (
    behavior_id INTEGER PRIMARY KEY,
    enrollment_id INTEGER NOT NULL REFERENCES Fact_Student_Enrollment(enrollment_id) ON DELETE CASCADE,
    term INTEGER CHECK(term IN (1, 2)) NOT NULL,
    disciplinary_incidents INTEGER NOT NULL DEFAULT 0 CHECK(disciplinary_incidents >= 0),
    severe_incidents INTEGER NOT NULL DEFAULT 0 CHECK(severe_incidents >= 0),
    positive_behavior_events INTEGER NOT NULL DEFAULT 0 CHECK(positive_behavior_events >= 0),
    lateness_count INTEGER NOT NULL DEFAULT 0 CHECK(lateness_count >= 0),
    classroom_engagement_score REAL CHECK(classroom_engagement_score BETWEEN 0.0 AND 100.0),
    behavior_score REAL CHECK(behavior_score BETWEEN 0.0 AND 100.0) NOT NULL,
    CHECK(severe_incidents <= disciplinary_incidents),
    UNIQUE(enrollment_id, term)
);

CREATE TABLE IF NOT EXISTS Fact_Parent_Engagement (
    parent_engagement_id INTEGER PRIMARY KEY,
    enrollment_id INTEGER NOT NULL REFERENCES Fact_Student_Enrollment(enrollment_id) ON DELETE CASCADE,
    term INTEGER CHECK(term IN (1, 2)) NOT NULL,
    parent_login_count INTEGER NOT NULL DEFAULT 0 CHECK(parent_login_count >= 0),
    days_since_last_parent_login INTEGER CHECK(days_since_last_parent_login >= 0),
    meeting_attendance_count INTEGER NOT NULL DEFAULT 0 CHECK(meeting_attendance_count >= 0),
    meetings_scheduled_count INTEGER NOT NULL DEFAULT 0 CHECK(meetings_scheduled_count >= 0),
    notification_response_rate REAL CHECK(notification_response_rate BETWEEN 0.0 AND 100.0),
    parent_app_engagement_index REAL CHECK(parent_app_engagement_index BETWEEN 0.0 AND 100.0),
    school_contact_count INTEGER NOT NULL DEFAULT 0 CHECK(school_contact_count >= 0),
    CHECK(meeting_attendance_count <= meetings_scheduled_count),
    UNIQUE(enrollment_id, term)
);

CREATE TABLE IF NOT EXISTS Fact_Finance (
    finance_id INTEGER PRIMARY KEY,
    enrollment_id INTEGER NOT NULL REFERENCES Fact_Student_Enrollment(enrollment_id) ON DELETE CASCADE,
    term INTEGER CHECK(term IN (1, 2)) NOT NULL,
    tuition_due REAL NOT NULL CHECK(tuition_due >= 0.0),
    discount_amount REAL NOT NULL DEFAULT 0.0 CHECK(discount_amount >= 0.0),
    net_tuition_due REAL NOT NULL CHECK(net_tuition_due >= 0.0),
    paid_amount REAL NOT NULL DEFAULT 0.0 CHECK(paid_amount >= 0.0),
    balance_remaining REAL NOT NULL CHECK(balance_remaining >= 0.0),
    payment_status TEXT CHECK(payment_status IN ('Fully_Paid', 'Partially_Paid', 'Unpaid', 'Overdue')) NOT NULL,
    payment_date DATE,
    installments_count INTEGER NOT NULL DEFAULT 1 CHECK(installments_count BETWEEN 1 AND 12),
    financial_hardship_flag INTEGER CHECK(financial_hardship_flag IN (0, 1)) NOT NULL DEFAULT 0,
    CHECK(discount_amount <= tuition_due),
    UNIQUE(enrollment_id, term)
);

-- ---------------------------------------------------------------------
-- 7. TEACHER INSTRUCTIONAL ASSIGNMENT & PERFORMANCE FACTS
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Fact_Teacher_Assignments (
    assignment_id INTEGER PRIMARY KEY,
    teacher_id INTEGER NOT NULL REFERENCES Dim_Teachers(teacher_id) ON DELETE CASCADE,
    school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE CASCADE,
    academic_year_id INTEGER NOT NULL REFERENCES Dim_Academic_Years(year_id) ON DELETE CASCADE,
    subject_id INTEGER NOT NULL REFERENCES Dim_Subjects(subject_id) ON DELETE RESTRICT,
    class_id INTEGER NOT NULL REFERENCES Dim_Classes(class_id) ON DELETE CASCADE,
    is_primary_teacher INTEGER CHECK(is_primary_teacher IN (0, 1)) NOT NULL DEFAULT 1,
    weekly_periods INTEGER NOT NULL CHECK(weekly_periods BETWEEN 1 AND 35),
    UNIQUE(academic_year_id, class_id, subject_id, teacher_id)
);

CREATE TABLE IF NOT EXISTS Fact_Teacher_Performance (
    teacher_perf_id INTEGER PRIMARY KEY,
    teacher_id INTEGER NOT NULL REFERENCES Dim_Teachers(teacher_id) ON DELETE CASCADE,
    school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE CASCADE,
    academic_year_id INTEGER NOT NULL REFERENCES Dim_Academic_Years(year_id) ON DELETE CASCADE,
    classes_taught_count INTEGER NOT NULL CHECK(classes_taught_count > 0),
    students_taught_count INTEGER NOT NULL CHECK(students_taught_count > 0),
    teacher_attendance_rate REAL NOT NULL CHECK(teacher_attendance_rate BETWEEN 0.0 AND 100.0),
    training_hours_completed REAL CHECK(training_hours_completed >= 0.0),
    subject_term1_average REAL CHECK(subject_term1_average BETWEEN 0.0 AND 100.0),
    subject_annual_average REAL CHECK(subject_annual_average BETWEEN 0.0 AND 100.0),
    pass_rate REAL CHECK(pass_rate BETWEEN 0.0 AND 100.0),
    student_growth_mean REAL,
    teacher_effectiveness_score REAL CHECK(teacher_effectiveness_score BETWEEN 0.0 AND 100.0),
    teacher_turnover_indicator INTEGER CHECK(teacher_turnover_indicator IN (0, 1)) NOT NULL DEFAULT 0,
    UNIQUE(teacher_id, school_id, academic_year_id)
);

-- ---------------------------------------------------------------------
-- 8. STUDENT TRANSFERS FACT (LONGITUDINAL TRACKING)
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Fact_Student_Transfers (
    transfer_id INTEGER PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES Dim_Students(student_id) ON DELETE CASCADE,
    from_school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE RESTRICT,
    to_school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE RESTRICT,
    academic_year_id INTEGER NOT NULL REFERENCES Dim_Academic_Years(year_id) ON DELETE RESTRICT,
    grade_level_id INTEGER NOT NULL REFERENCES Dim_Grade_Levels(grade_level_id) ON DELETE RESTRICT,
    transfer_date DATE NOT NULL,
    transfer_timing TEXT CHECK(transfer_timing IN ('Between_Years', 'Term1_Start', 'Mid_Year')) NOT NULL,
    transfer_reason TEXT CHECK(transfer_reason IN ('Relocation', 'Academic_Improvement', 'Financial_Reasons', 'Disciplinary', 'Parent_Preference', 'School_Closing')) NOT NULL,
    CHECK(from_school_id != to_school_id),
    UNIQUE(student_id, academic_year_id, transfer_date)
);

-- ---------------------------------------------------------------------
-- 9. SCHOOL-YEAR MACRO METRICS & MULTI-LEVEL RANKING FACTS
-- ---------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS Fact_School_Year_Metrics (
    school_metric_id INTEGER PRIMARY KEY,
    school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE CASCADE,
    academic_year_id INTEGER NOT NULL REFERENCES Dim_Academic_Years(year_id) ON DELETE CASCADE,
    student_enrollment_count INTEGER NOT NULL CHECK(student_enrollment_count >= 0),
    teacher_count INTEGER NOT NULL CHECK(teacher_count >= 0),
    student_teacher_ratio REAL CHECK(student_teacher_ratio >= 0),
    average_term1_gpa REAL CHECK(average_term1_gpa BETWEEN 0.0 AND 100.0),
    average_final_gpa REAL CHECK(average_final_gpa BETWEEN 0.0 AND 100.0),
    pass_rate REAL CHECK(pass_rate BETWEEN 0.0 AND 100.0),
    excellence_rate REAL CHECK(excellence_rate BETWEEN 0.0 AND 100.0),
    at_risk_rate REAL CHECK(at_risk_rate BETWEEN 0.0 AND 100.0),
    repeat_rate REAL CHECK(repeat_rate BETWEEN 0.0 AND 100.0),
    withdrawal_rate REAL CHECK(withdrawal_rate BETWEEN 0.0 AND 100.0),
    attendance_rate REAL CHECK(attendance_rate BETWEEN 0.0 AND 100.0),
    homework_completion_rate REAL CHECK(homework_completion_rate BETWEEN 0.0 AND 100.0),
    school_academic_value_added REAL,
    school_performance_index REAL CHECK(school_performance_index BETWEEN 0.0 AND 100.0),
    school_performance_tier TEXT CHECK(school_performance_tier IN ('A+', 'A', 'B', 'C', 'D')),
    UNIQUE(school_id, academic_year_id)
);

CREATE TABLE IF NOT EXISTS Fact_School_Rankings (
    ranking_id INTEGER PRIMARY KEY,
    school_id INTEGER NOT NULL REFERENCES Dim_Schools(school_id) ON DELETE CASCADE,
    academic_year_id INTEGER NOT NULL REFERENCES Dim_Academic_Years(year_id) ON DELETE CASCADE,
    ranking_type TEXT CHECK(ranking_type IN ('Overall', 'Academic_Outcomes', 'Academic_Growth', 'Teacher_Effectiveness', 'Student_Success', 'Attendance', 'At_Risk_Reduction')) NOT NULL,
    national_rank INTEGER NOT NULL CHECK(national_rank BETWEEN 1 AND 20),
    governorate_rank INTEGER NOT NULL CHECK(governorate_rank >= 1),
    area_rank INTEGER NOT NULL CHECK(area_rank >= 1),
    score_value REAL NOT NULL,
    UNIQUE(school_id, academic_year_id, ranking_type)
);

-- =====================================================================
-- PERFORMANCE INDEXES
-- =====================================================================

CREATE INDEX IF NOT EXISTS idx_areas_gov ON Dim_Areas(governorate_id);
CREATE INDEX IF NOT EXISTS idx_schools_gov_area ON Dim_Schools(governorate_id, area_id);
CREATE INDEX IF NOT EXISTS idx_classes_lookup ON Dim_Classes(school_id, academic_year_id, grade_level_id);

CREATE INDEX IF NOT EXISTS idx_students_initial ON Dim_Students(initial_school_id, initial_enrollment_year_id);
CREATE INDEX IF NOT EXISTS idx_enrollment_student ON Fact_Student_Enrollment(student_id);
CREATE INDEX IF NOT EXISTS idx_enrollment_school_year ON Fact_Student_Enrollment(school_id, academic_year_id);
CREATE INDEX IF NOT EXISTS idx_enrollment_grade_class ON Fact_Student_Enrollment(grade_level_id, class_id);

CREATE INDEX IF NOT EXISTS idx_acad_records_enrollment ON Fact_Academic_Records(enrollment_id);
CREATE INDEX IF NOT EXISTS idx_assessments_enrollment_term ON Fact_Subject_Assessments(enrollment_id, term);
CREATE INDEX IF NOT EXISTS idx_assessments_subject ON Fact_Subject_Assessments(subject_id);

CREATE INDEX IF NOT EXISTS idx_attendance_enrollment_term ON Fact_Attendance(enrollment_id, term);
CREATE INDEX IF NOT EXISTS idx_homework_enrollment_term ON Fact_Homework(enrollment_id, term);
CREATE INDEX IF NOT EXISTS idx_behavior_enrollment_term ON Fact_Behavior(enrollment_id, term);
CREATE INDEX IF NOT EXISTS idx_parent_enrollment_term ON Fact_Parent_Engagement(enrollment_id, term);
CREATE INDEX IF NOT EXISTS idx_finance_enrollment_term ON Fact_Finance(enrollment_id, term);

CREATE INDEX IF NOT EXISTS idx_t_assign_year_school ON Fact_Teacher_Assignments(academic_year_id, school_id);
CREATE INDEX IF NOT EXISTS idx_t_assign_teacher ON Fact_Teacher_Assignments(teacher_id);
CREATE INDEX IF NOT EXISTS idx_t_perf_teacher_year ON Fact_Teacher_Performance(teacher_id, academic_year_id);

CREATE INDEX IF NOT EXISTS idx_transfers_student ON Fact_Student_Transfers(student_id);
CREATE INDEX IF NOT EXISTS idx_transfers_schools ON Fact_Student_Transfers(from_school_id, to_school_id);
CREATE INDEX IF NOT EXISTS idx_transfers_year ON Fact_Student_Transfers(academic_year_id);

CREATE INDEX IF NOT EXISTS idx_school_metrics_year ON Fact_School_Year_Metrics(academic_year_id);
CREATE INDEX IF NOT EXISTS idx_school_rankings_year_type ON Fact_School_Rankings(academic_year_id, ranking_type);
