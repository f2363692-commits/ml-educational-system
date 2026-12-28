# Table Grain Registry
### Intelligent Educational Analytics & School Recommendation System

This registry defines the primary key, business key, operational grain, volume scaling factors, and temporal lifecycle for every entity in the relational schema.

---

## 1. Dimension Tables Grain Registry

| Table Name | Primary Key | Natural / Business Key | Logical Grain Definition | Cardinality / Expected Volume |
| :--- | :--- | :--- | :--- | :--- |
| **Dim_Governorates** | `governorate_id` | `governorate_name_en` | 1 row = 1 Administrative Governorate | 6–10 governorates |
| **Dim_Areas** | `area_id` | `(governorate_id, area_name_en)` | 1 row = 1 District / Area within a Governorate | 15–30 areas |
| **Dim_Schools** | `school_id` | `school_code` | 1 row = 1 Independent Educational Institution | **Exactly 20 Schools** |
| **Dim_Academic_Years**| `year_id` | `academic_year_code` | 1 row = 1 Complete Academic Year | **Exactly 20 Years** (2006/2007–2025/2026) |
| **Dim_Grade_Levels** | `grade_level_id` | `grade_code` | 1 row = 1 Formal Educational Grade (G1 to G12) | 12 grade levels |
| **Dim_Subjects** | `subject_id` | `subject_code` | 1 row = 1 Academic Subject | 10–16 curriculum subjects |
| **Bridge_Grade_Subjects**| `bridge_id` | `(grade_level_id, subject_id)` | 1 row = 1 Subject-Grade Curriculum Assignment | ~80–120 associations |
| **Dim_Classes** | `class_id` | `(school_id, academic_year_id, grade_level_id, section_name)` | 1 row = 1 Specific Cohort/Classroom in an Academic Year | ~10,000–25,000 class-year instances |
| **Dim_Students** | `student_id` | `student_code` | 1 row = 1 Unique Student Identity | **Exactly 200,000 Unique Students** |
| **Dim_Teachers** | `teacher_id` | `teacher_code` | 1 row = 1 Unique Instructional Staff Member | ~2,500–5,000 teachers |

---

## 2. Fact Tables Grain Registry

| Fact Table Name | Primary Key | Natural / Business Unique Key | Logical Grain Definition | Temporal Attribute | Estimated Row Multiplier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fact_Student_Enrollment** | `enrollment_id` | `(student_id, academic_year_id)` | **1 row = 1 Student in 1 School in 1 Academic Year in 1 Class** (Core backbone of Master Feature Store) | `academic_year_id`, `enrollment_date` | ~1,200,000 to 1,600,000 student-years across 20 years |
| **Fact_Academic_Records** | `academic_record_id` | `enrollment_id` | **1 row = 1 Student-Year Annual Summary** (Contains Term 1 GPA alongside final outcome targets) | `enrollment_id` (Term 1 vs End of Year) | 1:1 with Fact_Student_Enrollment (~1.4M rows) |
| **Fact_Subject_Assessments** | `assessment_id` | `(enrollment_id, subject_id, term)` | **1 row = 1 Student Assessment in 1 Subject in 1 Term in 1 Academic Year** | `term` (1 or 2), `assessment_date` | ~8 to 10 subjects × 2 terms × Enrollments (~20M rows) |
| **Fact_Attendance** | `attendance_id` | `(enrollment_id, term)` | **1 row = 1 Student Attendance Summary per Term** (Scalable aggregated grain avoiding daily logs) | `term` (1 or 2) | 2 rows per enrollment (~2.8M rows) |
| **Fact_Homework** | `homework_id` | `(enrollment_id, subject_id, term)` | **1 row = 1 Student Homework Performance per Subject per Term** | `term` (1 or 2) | ~8 subjects × 2 terms × Enrollments (~20M rows) |
| **Fact_Behavior** | `behavior_id` | `(enrollment_id, term)` | **1 row = 1 Student Behavioral & Engagement Log per Term** | `term` (1 or 2) | 2 rows per enrollment (~2.8M rows) |
| **Fact_Parent_Engagement** | `parent_engagement_id`| `(enrollment_id, term)` | **1 row = 1 Student-Parent Interaction & Engagement Log per Term** | `term` (1 or 2) | 2 rows per enrollment (~2.8M rows) |
| **Fact_Finance** | `finance_id` | `(enrollment_id, term)` | **1 row = 1 Student Billing & Payment Installment Summary per Term** | `term` (1 or 2), `payment_date` | 2 rows per enrollment (~2.8M rows) |
| **Fact_Teacher_Assignments** | `assignment_id` | `(academic_year_id, class_id, subject_id, teacher_id)` | **1 row = 1 Teacher assigned to teach 1 Subject to 1 Class in 1 Year** | `academic_year_id` | ~100,000 to 200,000 assignment instances |
| **Fact_Teacher_Performance** | `teacher_perf_id` | `(teacher_id, school_id, academic_year_id)` | **1 row = 1 Teacher Annual Instructional & Growth Performance Summary** | `academic_year_id` (Term 1 avg vs Annual) | ~50,000 teacher-year rows |
| **Fact_Student_Transfers** | `transfer_id` | `(student_id, academic_year_id, transfer_date)` | **1 row = 1 Administrative Student Transfer Event between two Independent Schools** | `transfer_date`, `academic_year_id` | ~15,000 to 40,000 transfer events |
| **Fact_School_Year_Metrics** | `school_metric_id` | `(school_id, academic_year_id)` | **1 row = 1 School Academic & Operational Summary in 1 Academic Year** | `academic_year_id` | **Exactly 400 rows** (20 schools × 20 years) |
| **Fact_School_Rankings** | `ranking_id` | `(school_id, academic_year_id, ranking_type)` | **1 row = 1 Multi-Level Ranking Evaluation for 1 School in 1 Year across a specific Ranking Dimension** | `academic_year_id`, `ranking_type` | Exactly 2,800 rows (400 school-years × 7 ranking types) |

---

## 3. Grain Aggregation Rules for Master Feature Store
The Master Feature Store (`ml_master_feature_store.parquet`) is constructed strictly at the grain of:
$$\mathbf{Grain} = \text{One Student in One Academic Year} \equiv \text{Fact\_Student\_Enrollment}$$

All child facts are aggregated up to this primary key (`enrollment_id`) using cutoff-filtered aggregation windows (only Term 1 facts).
