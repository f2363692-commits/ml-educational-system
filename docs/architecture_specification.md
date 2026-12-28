# SYSTEM ARCHITECTURE SPECIFICATION
## Intelligent Educational Analytics & School Recommendation System

---

### 1. RELATIONAL DATA MODEL DESIGN
The database architecture comprises 16 normalized relational entities designed for complete referential integrity, analytical indexing, and efficient feature generation.

#### 1.1 Dimension Tables (8 Entities)
1. **`Dim_Governorates`**: `governorate_id`, `governorate_name_ar`, `governorate_name_en`, `region_type`.
2. **`Dim_Areas`**: `area_id`, `governorate_id`, `area_name_ar`, `area_name_en`, `urban_rural_classification`.
3. **`Dim_Schools`**: `school_id`, `school_name_ar`, `school_name_en`, `area_id`, `governorate_id`, `establishment_year`, `school_type`, `capacity_students`.
4. **`Dim_Academic_Years`**: `year_id`, `academic_year_code` (2006/2007 - 2025/2026), `start_year`, `end_year`, `era_classification`.
5. **`Dim_Students`**: `student_id`, `national_id_hash`, `gender`, `birth_date`, `initial_entry_year_id`, `initial_school_id`.
6. **`Dim_Teachers`**: `teacher_id`, `school_id`, `qualification`, `experience_years`, `specialization_subject_id`, `hire_year`.
7. **`Dim_Subjects`**: `subject_id`, `subject_name_ar`, `subject_name_en`, `category` (علمي/أدبي/عام), `max_score`.
8. **`Dim_Classes`**: `class_id`, `school_id`, `grade_level` (1-12), `section_code` (A, B, C, D), `capacity`.

#### 1.2 Fact Tables (8 Entities)
1. **`Fact_Student_Enrollment`**: Grain = 1 row per student per academic year. Records school, grade, section, and longitudinal status (Active, Promoted, Retained, Transferred, Withdrawn, Graduated).
2. **`Fact_Academic_Records`**: Grain = 1 row per student per term per academic year. Aggregated semester marks, quiz averages, midterm examinations, and final examination results.
3. **`Fact_Subject_Assessments`**: Grain = 1 row per student per subject per term. Micro-level subject performance breakdown (oral, homework, monthly, written, final).
4. **`Fact_Attendance`**: Grain = 1 row per student per term. Total instructional days, present days, excused absences, unexcused absences, and post-recess punctuality violations.
5. **`Fact_Homework`**: Grain = 1 row per student per term. Assignments assigned, submitted, late submissions, and average submission grades.
6. **`Fact_Behavior`**: Grain = 1 row per student per term. Conduct score (0-100), behavioral incident count, and classroom focus rating.
7. **`Fact_Parent_Engagement`**: Grain = 1 row per student per term. App portal logins, meeting attendance, and response time to academic notifications.
8. **`Fact_Finance`**: Grain = 1 row per student per term. Tuition owed, tuition paid, overdue installments count, and financial stress indicator.
9. **`Fact_Teacher_Assignments`**: Grain = 1 row per teacher per class per subject per academic year.
10. **`Fact_Teacher_Performance`**: Annual aggregated teacher metrics: attendance rate, student value-added, and retention.
11. **`Fact_Student_Transfers`**: Tracking student mobility across independent schools with before/after comparative metrics.
12. **`Fact_School_Year_Metrics`**: Annual institutional performance metrics, capacity utilization, and composite indices.

---

### 2. MASTER FEATURE STORE ARCHITECTURE
```
Raw Tables (Relational DB / CSVs)
            │
            ▼
   ETL Pipeline (Vectorized Joins & Filtering)
            │
            ├── Term 1 Cutoff Mask (Zero Leakage)
            │
            ▼
ml_master_feature_store.parquet (Grain: 1 Row = 1 Student-Year)
            │
            ├── Split: Temporal Cut (Train: 2006-2021, Val: 2022-2023, Test: 2024-2025)
            │
            ├──▶ regression_dataset.parquet (Target = Final_GPA_Score)
            └──▶ classification_dataset.parquet (Target = At_Risk)
```

---

### 3. SCHOOL INTELLIGENCE & VALUE-ADDED METHODOLOGY
Raw GPA averages reward schools that enroll previously high-achieving students. To ensure scientific fairness, our system implements:

$$\text{Expected GPA}_{i,t} = \beta_0 + \beta_1 \text{Prior GPA}_{i,t-1} + \beta_2 \text{Prior Attendance}_{i,t-1} + \mathbf{X}_{demographics} \boldsymbol{\gamma}$$

$$\text{Value Added}_{s,t} = \frac{1}{N_{s,t}} \sum_{i \in s} \left( \text{Observed GPA}_{i,t} - \text{Expected GPA}_{i,t} \right)$$

This metric isolates the true institutional contribution of the school to student growth.

---

### 4. SCHOOL RECOMMENDATION ENGINE
The recommendation module matches a student profile against the 20 independent schools using a Multi-Criteria Decision Analysis (MCDA) framework:
1. **Academic Fit Score:** Match between student's subject-specific weaknesses and school's subject value-added.
2. **Behavioral & Support Fit:** Match between student's past risk profile and school's historical at-risk recovery rate.
3. **Geographical Accessibility:** Penalizing distance or inter-governorate moves unless explicitly requested.
4. **Capacity Constraint:** Excluding schools operating at $\ge 100\%$ capacity.

---

### 5. MODEL SERVING & DEPLOYMENT ARCHITECTURE
* **FastAPI Backend:** Lightweight RESTful API serving prediction endpoints (`/predict/gpa`, `/predict/risk`), explainability endpoints (`/explain/gpa`, `/explain/risk`), and recommendation endpoints (`/recommend/schools`).
* **Streamlit Web Application:** Interactive dashboard designed with 12 distinct functional views, supporting What-If simulations, school comparisons, and individual student diagnosis.
* **Model Packaging:** Complete Scikit-Learn `Pipeline` serialized using `joblib`, capturing both preprocessing steps and estimators inside an immutable artifact.
