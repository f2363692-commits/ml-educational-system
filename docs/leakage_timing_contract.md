# Temporal Prediction Cutoff & Data Leakage Prevention Contract
### Intelligent Educational Analytics & School Recommendation System

---

## 1. The Core Prediction Cutoff
In accordance with the project charter, the prediction cutoff timestamp is strictly frozen at:
$$\mathbf{Timestamp_{Cutoff}} = \text{End of Term 1 (Midnight before Term 2 begins)}$$

At this exact temporal boundary:
1. The **Regression Model** predicts the student's eventual cumulative end-of-year academic GPA: `Final_GPA_Score` (0.0–100.0).
2. The **Classification Model** predicts whether the student will end the academic year in the failure/repetition/withdrawal category: `At_Risk` (Binary 0 or 1).

---

## 2. Temporal Partitioning Matrix Across Schema Tables

| Table Name | Term 1 Attributes (Permitted for ML Features) | Term 2 / End-of-Year Attributes (STRICTLY FORBIDDEN as Input Features) | Leakage Prevention Strategy |
| :--- | :--- | :--- | :--- |
| **Dim_Students** | `gender`, `birth_date` (age at cutoff), `home_governorate_id`, `home_area_id`, `initial_enrollment_year_id` | Future graduation or withdrawal status updated after cutoff | Extract historical state as of Term 1. Exclude future status changes. |
| **Fact_Student_Enrollment** | `school_id`, `grade_level_id`, `class_id`, `enrollment_date`, `enrollment_status` (at Term 1) | `promotion_status` (Promoted/Repeated/Graduated), `withdrawal_date` after cutoff | `promotion_status` is determined strictly at year-end; masked out completely from feature store. |
| **Fact_Academic_Records** | `term1_gpa`, `term1_credits_passed`, `term1_failed_subjects_count` | `term2_gpa`, `term2_credits_passed`, `term2_failed_subjects_count`, `final_gpa_score`, `annual_passed`, `at_risk`, `academic_standing`, `annual_class_rank` | **Structural Separation:** Target variables (`final_gpa_score`, `at_risk`) reside in annual columns; feature extractor queries exclusively `term1_*` columns. |
| **Fact_Subject_Assessments** | All rows where `term = 1` (`quiz_score`, `oral_score`, `coursework_score`, `midterm_score`, `term_final_exam_score`, `term_total_score`, `is_term_passed`) | All rows where `term = 2` | **Filter Enforcement:** `WHERE term = 1`. Any query joining `term = 2` into feature matrices triggers automated pipeline test failure. |
| **Fact_Attendance** | Rows where `term = 1` (`school_days_count`, `present_days`, `excused_absence_days`, `unexcused_absence_days`, `late_days`, `attendance_rate`, `chronic_absence_flag`) | Rows where `term = 2` | **Filter Enforcement:** `WHERE term = 1`. |
| **Fact_Homework** | Rows where `term = 1` (`assignments_assigned`, `assignments_submitted`, `late_submissions`, `average_score`, `completion_rate`) | Rows where `term = 2` | **Filter Enforcement:** `WHERE term = 1`. |
| **Fact_Behavior** | Rows where `term = 1` (`disciplinary_incidents`, `severe_incidents`, `positive_behavior_events`, `lateness_count`, `classroom_engagement_score`, `behavior_score`) | Rows where `term = 2` | **Filter Enforcement:** `WHERE term = 1`. |
| **Fact_Parent_Engagement** | Rows where `term = 1` (`parent_login_count`, `days_since_last_parent_login`, `meeting_attendance_count`, `notification_response_rate`, `parent_app_engagement_index`) | Rows where `term = 2` | **Filter Enforcement:** `WHERE term = 1`. |
| **Fact_Finance** | Rows where `term = 1` (`tuition_due`, `discount_amount`, `paid_amount`, `balance_remaining`, `payment_status`, `financial_hardship_flag` as of Term 1) | Rows where `term = 2` and subsequent retroactive debt settlements | **Filter Enforcement:** `WHERE term = 1`. |
| **Fact_Teacher_Performance** | `teacher_attendance_rate` (Term 1), `training_hours_completed`, `subject_term1_average`, historical prior-year effectiveness | `subject_annual_average`, `pass_rate`, `student_growth_mean`, annual `teacher_effectiveness_score` | Only pre-cutoff teacher metrics or prior-year lag metrics are joined. |
| **Fact_Student_Transfers** | Historical transfers occurring prior to or during Term 1 of current year | Transfers occurring after Term 1 cutoff | Filter by `transfer_date <= term1_end_date`. |
| **Fact_School_Year_Metrics** | Historical metrics from previous academic years ($t-1, t-2$) | Current academic year metrics ($t$) containing end-of-year GPAs, pass rates, or annual value added | **Strict Lag Policy:** When joining school context to student records in year $t$, only metrics from year $t-1$ or earlier are permissible. |

---

## 3. Ground Truth Definitions (Strictly Future Outcomes)

### 1. Regression Main Target: `Final_GPA_Score`
- **Definition:** The official cumulative credit-weighted GPA calculated at the conclusion of Term 2.
- **Formula:** Continuous real number $Y \in [0.0, 100.0]$.
- **Leakage Constraint:** Must never appear as a feature, nor correlated with any engineered Term 1 feature that artificially embeds Term 2 exam marks.

### 2. Classification Main Target: `At_Risk`
- **Definition:** Binary ground truth $Z \in \{0, 1\}$ defined as:
  $$Z = 1 \iff (\text{Final\_GPA\_Score} < 50.0) \lor (\text{promotion\_status} \in \{\text{'Repeated'}, \text{'Withdrawn'}\}) \lor (\text{term2\_failed\_subjects\_count} \ge 3)$$
- **Leakage Constraint:** Must be completely absent from training feature set $X$.

---

## 4. Forbidden Synthetic Generator Variables
To ensure authentic data science integrity, any latent generator variables used internally during data synthesis:
- `latent_student_academic_ability` ($\theta_i$)
- `latent_parent_motivation_bias`
- `latent_school_quality_multiplier`
- `latent_teacher_mastery_coefficient`

**MUST NEVER** be persisted in relational tables or exposed to the machine learning feature store. All ML models must learn solely from observable operational measurements.
