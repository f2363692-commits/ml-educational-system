# Final Data Dictionary & Feature Specification

## Core Entities
- **Student Profile:** `student_id`, `gender`, `birth_date`, `socioeconomic_tier`, `governorate`, `special_needs_flag`.
- **Academic Enrollment:** `enrollment_id`, `school_id`, `grade_level`, `academic_year_id`, `academic_track`.
- **Term 1 Performance Metrics:** `term1_gpa`, `term1_exam_score_avg`, `term1_attendance_rate`, `study_hours_weekly`, `behavior_incidents_count`.
- **Engineered Domain Features:** `gpa_attendance_interaction`, `relative_school_standing`, `historical_performance_delta`, `subject_core_imbalance`.
- **Targets:**
  - `target_final_gpa_score` (Continuous: 0.00 - 4.00, or 0.0 - 100.0 scaled).
  - `target_at_risk` (Binary: 1 if student requires academic intervention / fails, 0 otherwise).
