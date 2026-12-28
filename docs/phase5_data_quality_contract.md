# Phase 5 — Raw Data Quality Contract & Invariant Specifications

**Project:** Intelligent Educational Analytics & School Recommendation System  
**Dataset:** Full Synthetic Production Dataset (200,000 Unique Students, 45,549,357 Total Rows)  
**Status:** Certified Read-Only Baseline  
**Phase:** Phase 5 — Raw Data Validation & Data Quality Audit  

---

## 1. Scope and Boundary Contract

1. **Frozen Production Baseline:**
   - The production dataset generated in Phase 4B is permanently frozen.
   - All 23 production artifacts (22 Parquet files + 1 SQLite database `educational_system.db`, file size: 4,173,197,312 bytes / 3,979.87 MB / 3.89 GiB) are immutable. Their SHA-256 digests in `data/raw/metadata/phase4b_completion_manifest.json` serve as the cryptographic source of truth.
   - Strictly distinguished:
     - A. Production SQLite & Parquet datasets: 100% unchanged and frozen.
     - B. Generator-defining source files (`src/data/`, `config/synthetic_generation_config.py`, `database/schema.sql`): 100% unchanged and frozen.
     - C. Phase 5 governance and validation artifacts (`config/raw_feature_quarantine.yaml`, `src/validation/`, `data/validation/`, `tests/test_phase5_raw_validation.py`): Created and maintained as authoritative Phase 5 audit artifacts.
   - No Phase 5 validation script, test, or process may modify, repair, or impute any value in `data/raw/` or `database/educational_system.db`.

2. **Boundary Restrictions:**
   - **Phase 5 Scope:** Read-only scientific, structural, and referential quality audit.
   - **Phase 6 Boundary:** No feature engineering, no feature store building, and no ML dataset assembly occurs in Phase 5.
   - **Phase 7 Boundary:** No train/val/test splits or predictive leakage evaluations occur in Phase 5. Target validation is strictly confined to statistical distribution and deterministic recomputation integrity.

---

## 2. Table Inventory and Grain Invariants

The production data model comprises **23 tables** (10 Dimensions, 13 Facts) representing 45,549,357 rows.

| Table Name | Category | Primary Key | Declared Natural Grain | Expected Row Count | Parquet Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Dim_Academic_Years` | Dimension | `year_id` | `year_id` (1-20) | 20 | `dim_academic_years.parquet` |
| `Dim_Governorates` | Dimension | `governorate_id` | `governorate_id` (1-6) | 6 | `dim_governorates.parquet` |
| `Dim_Areas` | Dimension | `area_id` | `area_id` (1-9) | 9 | `dim_areas.parquet` |
| `Dim_Schools` | Dimension | `school_id` | `school_id` (1-20) | 20 | `dim_schools.parquet` |
| `Dim_Grade_Levels` | Dimension | `grade_level_id` | `grade_level_id` (1-12) | 12 | `dim_grade_levels.parquet` |
| `Dim_Subjects` | Dimension | `subject_id` | `subject_id` (1-10) | 10 | `dim_subjects.parquet` |
| `Bridge_Grade_Subjects` | Dimension | `bridge_id` | `(grade_level_id, subject_id)` | 84 | `bridge_grade_subjects.parquet` |
| `Dim_Classes` | Dimension | `class_id` | `class_id` | 42,480 | `dim_classes.parquet` |
| `Dim_Students` | Dimension | `student_id` | `student_id` | 200,000 | `dim_students.parquet` |
| `Dim_Teachers` | Dimension | `teacher_id` | `teacher_id` | 3,000 | `dim_teachers.parquet` |
| `Fact_Student_Enrollment` | Fact | `enrollment_id` | `(student_id, academic_year_id)` | 1,161,519 | `fact_student_enrollment.parquet` |
| `Fact_Academic_Records` | Fact | `academic_record_id` | `enrollment_id` (Annual outcome) | 1,161,519 | `fact_academic_records.parquet` |
| `Fact_Attendance` | Fact | `attendance_id` | `(enrollment_id, term)` | 2,323,038 | `fact_attendance.parquet` |
| `Fact_Behavior` | Fact | `behavior_id` | `(enrollment_id, term)` | 2,323,038 | `fact_behavior.parquet` |
| `Fact_Parent_Engagement` | Fact | `parent_engagement_id` | `(enrollment_id, term)` | 2,323,038 | `fact_parent_engagement.parquet` |
| `Fact_Finance` | Fact | `finance_id` | `(enrollment_id, term)` | 2,323,038 | `fact_finance.parquet` |
| `Fact_Subject_Assessments` | Fact | `assessment_id` | `(enrollment_id, term, subject_id)` | 16,692,026 | `fact_subject_assessments.parquet` |
| `Fact_Homework` | Fact | `homework_id` | `(enrollment_id, term, subject_id)` | 16,692,026 | `fact_homework.parquet` |
| `Fact_Teacher_Assignments` | Fact | `assignment_id` | `(teacher_id, class_id, academic_year_id)` | 212,400 | `fact_teacher_assignments.parquet` |
| `Fact_Teacher_Performance` | Fact | `teacher_perf_id` | `(teacher_id, academic_year_id)` | 60,000 | `fact_teacher_performance.parquet` |
| `Fact_Student_Transfers` | Fact | `transfer_id` | `(student_id, academic_year_id, transfer_date)` | 31,674 | `fact_student_transfers.parquet` |
| `Fact_School_Year_Metrics` | Fact | `school_metric_id` | `(school_id, academic_year_id)` | 400 | `fact_school_year_metrics.parquet` |
| `Fact_School_Rankings` | Fact | `ranking_id` | `(school_id, academic_year_id)` | 0 | *None (Reserved Phase 16)* |

**Invariants:**
- Every primary key is strictly non-null and 100% unique.
- Observed grain duplicates across all facts = 0.
- `Fact_School_Rankings` must remain 0 rows until Phase 16.

---

## 3. Controlled Missingness Contract

Phase 5 strictly prohibits arbitrary missingness. Only seven approved columns in the entire 45.5M-row database contain NULLs, categorized strictly under the approved missingness taxonomy:

| Table | Column | Null Count | Null % | Missingness Mechanism | Justification & Rule |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Fact_Attendance` | `late_days` | 58,168 | 2.504% | MCAR | Realistic sensor/record logging absence. Acceptable range: 1.5% - 3.5%. |
| `Fact_Behavior` | `classroom_engagement_score` | 81,050 | 3.489% | MAR | Teacher subjective evaluation omitted. Acceptable range: 2.5% - 4.5%. |
| `Fact_Parent_Engagement` | `notification_response_rate` | 93,211 | 4.012% | MAR | App notification unmonitored/omitted. Acceptable range: 3.0% - 5.0%. |
| `Fact_Teacher_Performance` | `training_hours_completed` | 1,176 | 1.960% | MCAR | Professional development self-reporting gap. Acceptable range: 1.0% - 3.0%. |
| `Fact_Finance` | `payment_date` (Structural) | 235 | 0.010% | Structural Null | Fee installment not paid (`paid_amount == 0.0`). Date does not exist. |
| `Fact_Finance` | `payment_date` (True Missing) | 46,840 | 2.016% | MCAR | Payment completed (`paid_amount > 0.0`) but receipt date unlogged. |
| `Fact_Student_Enrollment` | `withdrawal_date` | 1,116,647 | 96.137% | Structural Null | Populated ONLY for `promotion_status == 'Withdrawn'`. NULL for active students. |
| `Fact_Academic_Records` | `annual_class_rank` | 1,161,519 | 100.0% | Structural Null | Reserved analytical column for Phase 16 ranking. Intentionally 100% NULL. |

**Invariants:**
- Any unexpected NULL in primary keys, foreign keys, or targets (`Final_GPA_Score`, `At_Risk`) triggers a **CRITICAL FAIL**.
- Zero imputation is performed in Phase 5.

---

## 4. Quarantined Feature & Boundary Enforcement Contract

To guarantee scientific integrity and prevent target leakage or forward-looking bias, the following columns are quarantined in `config/raw_feature_quarantine.yaml` and **MUST NOT** be used as predictors in student ML models:

1. `Fact_School_Year_Metrics.school_academic_value_added` (Quarantined: Aggregate metric derived post-hoc).
2. `Fact_School_Year_Metrics.school_performance_index` (Quarantined: Composite index computed from annual outcomes).
3. `Fact_School_Year_Metrics.school_performance_tier` (Quarantined: Classification label assigned from performance index).
4. `Fact_Teacher_Performance.teacher_effectiveness_score` (Quarantined: Latent synthetic composite).
5. `Fact_Teacher_Performance.student_growth_mean` (Quarantined: Post-hoc outcome aggregation).
6. `Fact_Academic_Records.annual_class_rank` (Quarantined: Reserved for Phase 16 rank modeling).
7. `Fact_School_Rankings.*` (Quarantined: Unpopulated table reserved for Phase 16).

---

## 5. Referential and Relational Integrity Invariants

- **Foreign Key Validity:** All 21 core foreign key relationships must have **0 orphan records**.
- **Child-Parent Consistency:** Every record in `Fact_Academic_Records`, `Fact_Attendance`, `Fact_Behavior`, `Fact_Parent_Engagement`, `Fact_Finance`, `Fact_Subject_Assessments`, and `Fact_Homework` must join cleanly to an existing, valid `enrollment_id` in `Fact_Student_Enrollment`.
- **Transfers:** Every transfer record must reference valid existing student, source school, destination school, and academic year IDs with `source_school_id != destination_school_id`.

---

## 6. Domain, Range, and Plausibility Invariants

| Attribute | Expected Invariant Bounds / Categories | Status |
| :--- | :--- | :--- |
| `Final_GPA_Score` | Continuous, $0.0 \le \text{GPA} \le 100.0$ | Bounded, no piling at 0/100 |
| `subject_score` | Continuous, $0.0 \le \text{Score} \le 100.0$ | Bounded, no piling at 0/100 |
| `homework_score` | Continuous, $0.0 \le \text{Score} \le 100.0$ | Bounded |
| `attendance_rate` | Percentage, $0.0 \le \text{Rate} \le 1.0$ (or 0-100%) | Plausible bounds |
| `behavior_incident_count` | Integer $\ge 0$ | Plausible bounds ($\le 20$) |
| `paid_amount`, `fee_amount`| Numeric $\ge 0.0$ | Non-negative monetary values |
| `grade_level_id` | Integer $\in [1, 12]$ | Exactly 1 to 12. No Grade 13. |
| `term_id` | Integer $\in [1, 2, 3]$ (or 1, 2 depending on grade) | Strictly valid term IDs |
| `school_type` | `{'Public', 'Private'}` | Exactly 15 Public, 5 Private |
| `school_capacity` | Integer $\in [2600, 5200]$ | Total network capacity = 76,500 |
| `promotion_status` | `{'Promoted', 'Repeated', 'Graduated', 'Withdrawn'}` | 4 approved categories |
| `At_Risk` | Binary $\in \{0, 1\}$ | Deterministic multi-condition target |

---

## 7. Temporal Progression & Longitudinal Consistency Contract

1. **Chronological Progression:**
   - Academic years span exactly 20 consecutive sessions: `2006/2007` (ID 1) to `2025/2026` (ID 20).
   - Students cannot skip academic years backwards.
   - Grade advancement follows strictly: $\text{Grade}_{t+1} = \text{Grade}_t + 1$ (if Promoted), $\text{Grade}_{t+1} = \text{Grade}_t$ (if Repeated).
   - Once a student reaches `Withdrawn` or `Graduated`, their enrollment sequence terminates permanently in the system.

2. **Censoring Invariants:**
   - **Left-Censored:** Students who entered the educational system prior to Year 1 (2006/2007) and are observed starting at Grade > 1 in 2006/2007 (43,995 students, 22.00%).
   - **Right-Censored:** Students active in Year 20 (2025/2026) who have not yet reached Grade 12 completion (53,643 students, 26.82%).
   - Both forms of censoring are natural properties of a 20-year finite observation window and are certified as **valid expected behavior**, not data corruption.

---

## 8. School Capacity Invariants

- Network capacity: Exactly 76,500 seats across 20 schools.
- For all 400 `(school_id, academic_year_id)` combinations:
  $$\text{Total Active Enrollment} \le \text{School Capacity}$$
- Capacity violation count must strictly equal **0**.
- Overall utilization distribution is expected within educational planning norms: median $\approx 0.75 - 0.85$, P95 $\le 0.95$, max $< 1.00$.

---

## 9. Target Definition & Recomputation Contract

1. **Regression Target (`Final_GPA_Score`):**
   - Non-null for all 1,161,519 annual records.
   - Mean between 70.0 and 78.0, standard deviation between 10.0 and 16.0.
   - No mass points at 0.0 or 100.0.

2. **Classification Target (`At_Risk`):**
   - Strictly binary $\{0, 1\}$.
   - Target prevalence: $10.0\% - 15.0\%$ (Observed: 12.09%, 140,471 enrollments).
   - Deterministic 5-condition rule:
     - Condition 1: `Final_GPA_Score < 55.0`
     - Condition 2: `promotion_status == 'Repeated'`
     - Condition 3: `promotion_status == 'Withdrawn'`
     - Condition 4: `term2_failed_subjects_count >= 3`
     - Condition 5: `chronic_absence_flag == 1 AND Final_GPA_Score < 65.0`
   - Recomputation mismatch against certified ground truth = **0**.
   - Zero false negatives on directly observable conditions.

---

## 10. Downstream Column Role Classification for Phase 6

All columns across all 23 tables are assigned an authoritative role for Phase 6 Feature Store ingestion:

- **`IDENTIFIER`:** Surrogate keys, natural business keys, entity IDs (`student_id`, `teacher_id`, `school_id`, `class_id`, etc.).
- **`JOIN_KEY`:** Relational keys linking dimensions to fact records (`enrollment_id`, `academic_year_id`, `grade_level_id`, `term_id`, `subject_id`).
- **`POTENTIAL_FEATURE`:** Historical academic, attendance, behavioral, financial, and institutional measurements eligible for feature transformation.
- **`TARGET`:** Supervised learning targets (`Final_GPA_Score`, `At_Risk`).
- **`QUARANTINED`:** Forbidden from student ML models due to lookahead bias or post-hoc generation.
- **`NON_MODEL_METADATA`:** System timestamps, audit dates, names, descriptive labels.
