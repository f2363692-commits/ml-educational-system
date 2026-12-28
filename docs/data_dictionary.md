# Comprehensive Relational Data Dictionary
### Intelligent Educational Analytics & School Recommendation System

This Data Dictionary provides technical metadata for every table and column across the educational relational schema.

---

## 1. Metadata Schema Definition
For every column, the following 11 dimensions are specified:
1. **Table:** Entity name in schema
2. **Column:** Attribute name
3. **Description:** Functional business and statistical definition
4. **Type:** Data type (INTEGER, REAL, TEXT, DATE, TIMESTAMP)
5. **Range / Domain:** Allowable values or mathematical boundaries
6. **Grain:** Entity level represented
7. **Availability Timing:** When the data point becomes known (Registration, Static, Term 1, Term 2, Annual End)
8. **PII Status:** Non-PII, Synthetic Pseudo-PII, or Anonymized Identifier
9. **ML Eligibility:** Eligible Feature, ML Target, Banned Feature, or Identifier
10. **Leakage Risk:** None, High (if accessed before cutoff), Critical (Target proxy)
11. **Derived / Source:** Source Observation vs Calculated/Derived Analytical Metric

---

## 2. Dimension Tables Dictionary

### Dim_Governorates
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `governorate_id` | Primary Key for governorate | INTEGER | 1 to 22 | Governorate | Static | Non-PII | Identifier / Categorical | None | Source |
| `governorate_name_ar` | Arabic name of governorate | TEXT | Yemeni Governorates | Governorate | Static | Non-PII | Banned (Text) | None | Source |
| `governorate_name_en` | English name of governorate | TEXT | Sana'a, Aden, Taiz, etc. | Governorate | Static | Non-PII | Eligible Feature (Encoded) | None | Source |
| `country_name` | Country name | TEXT | 'Yemen' | Governorate | Static | Non-PII | Banned (Constant) | None | Source |

### Dim_Areas
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `area_id` | Primary Key for district/area | INTEGER | $\ge 1$ | Area | Static | Non-PII | Identifier | None | Source |
| `area_name_en` | District name in English | TEXT | District names | Area | Static | Non-PII | Eligible (Encoded) | None | Source |
| `governorate_id` | Foreign key to Dim_Governorates | INTEGER | Valid governorate_id | Area | Static | Non-PII | Eligible (Encoded) | None | Source |
| `area_type` | Urban/Rural demographic typology | TEXT | Urban, Semi-Urban, Rural | Area | Static | Non-PII | Eligible Feature | None | Source |

### Dim_Schools
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `school_id` | Primary Key for independent school | INTEGER | 1 to 20 | School | Static | Non-PII | Identifier (LOSO Group) | None | Source |
| `school_code` | Unique institutional identifier | TEXT | 'SCH-01' to 'SCH-20' | School | Static | Non-PII | Identifier | None | Source |
| `school_name_en` | Independent school title | TEXT | Unique School Names | School | Static | Non-PII | Display Only | None | Source |
| `governorate_id` | Location governorate | INTEGER | FK to Dim_Governorates | School | Static | Non-PII | Eligible (Encoded) | None | Source |
| `area_id` | Location district | INTEGER | FK to Dim_Areas | School | Static | Non-PII | Eligible (Encoded) | None | Source |
| `school_type` | Governance sector | TEXT | 'Public', 'Private' | School | Static | Non-PII | Eligible Feature | None | Source |
| `gender_category` | Student body gender segregation | TEXT | All-Boys, All-Girls, Co-Ed | School | Static | Non-PII | Eligible Feature | None | Source |
| `establishment_year` | Founding year of school | INTEGER | 1950 to 2025 | School | Static | Non-PII | Eligible (School Age) | None | Source |
| `capacity` | Physical student capacity limit | INTEGER | 200 to 15,000 | School | Static | Non-PII | Eligible Feature | None | Source |
| `urban_rural` | School environment classification | TEXT | 'Urban', 'Rural' | School | Static | Non-PII | Eligible Feature | None | Source |
| `latitude` / `longitude`| Geographical GPS coordinates | REAL | Yemen bounding box | School | Static | Non-PII | Recommendation Fit | None | Source |
| `status` | Operational status | TEXT | Active, Suspended, Closed | School | Static | Non-PII | Filter | None | Source |

### Dim_Academic_Years
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `year_id` | Primary Key for academic cycle | INTEGER | 1 to 20 | Academic Year | Static | Non-PII | Identifier / Split Key | None | Source |
| `academic_year_code` | Formatted cycle string | TEXT | '2006/2007'–'2025/2026' | Academic Year | Static | Non-PII | Temporal Split Key | None | Source |
| `start_year` / `end_year` | Calendar integer bounds | INTEGER | 2006 to 2026 | Academic Year | Static | Non-PII | Trend / Cycle Index | None | Source |
| `term1_end_date` | Official Term 1 cutoff date | DATE | Valid academic calendar | Academic Year | Static | Non-PII | Prediction Cutoff Rule | None | Source |
| `education_era` | Historical phase in education system | TEXT | Baseline, Transition, Modern | Academic Year | Static | Non-PII | Stratification Feature | None | Source |

### Dim_Grade_Levels
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `grade_level_id` | Primary Key for grade | INTEGER | 1 to 12 | Grade Level | Static | Non-PII | Eligible Feature | None | Source |
| `grade_code` | Academic grade code | TEXT | 'G1' to 'G12' | Grade Level | Static | Non-PII | Eligible (Ordinal) | None | Source |
| `educational_stage`| Stage of schooling | TEXT | Primary, Lower/Upper Sec | Grade Level | Static | Non-PII | Eligible Feature | None | Source |
| `grade_order` | Numerical progression sequence | INTEGER | 1 to 12 | Grade Level | Static | Non-PII | Eligible (Ordinal) | None | Source |

### Dim_Students
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `student_id` | Primary Key for unique student | INTEGER | 1 to 200,000 | Student | Registration | Anonymized ID | Group Key / ID Only | None | Source |
| `student_code` | External institutional student ID | TEXT | 'STD-000001' to 'STD-200000' | Student | Registration | Anonymized ID | Banned Feature | None | Source |
| `gender` | Student gender | TEXT | 'M', 'F' | Student | Registration | Non-PII Demographic| Eligible / Fairness Check| None | Source |
| `birth_date` | Date of birth | DATE | Realistic age for grade | Student | Registration | Quasi-PII | Eligible (Derived Age) | None | Source |
| `home_governorate_id`| Home residence governorate | INTEGER | FK to Dim_Governorates | Student | Registration | Non-PII | Eligible Feature | None | Source |
| `home_area_id` | Home residence district | INTEGER | FK to Dim_Areas | Student | Registration | Non-PII | Eligible Feature | None | Source |
| `initial_school_id` | School where student first entered | INTEGER | FK to Dim_Schools | Student | Registration | Non-PII | Eligible Feature | None | Source |
| `status` | Cumulative standing | TEXT | Active, Graduated, etc. | Student | Annual End | Non-PII | Banned (Post-Cutoff) | High | Derived |

### Dim_Teachers
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `teacher_id` | Primary Key for teacher | INTEGER | 1 to ~5,000 | Teacher | Static | Anonymized ID | Group Key / ID Only | None | Source |
| `qualification_level`| Highest degree attained | TEXT | Diploma, Bachelor, Master, PhD| Teacher | Static | Non-PII | Eligible Feature | None | Source |
| `specialization` | Academic subject mastery area | TEXT | STEM, Languages, etc. | Teacher | Static | Non-PII | Eligible Feature | None | Source |
| `years_experience` | Verified instructional experience | INTEGER | 0 to 50 years | Teacher | Annual Start | Non-PII | Eligible Feature | None | Source |

### Dim_Subjects
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `subject_id` | Primary Key for subject | INTEGER | 1 to ~16 | Subject | Static | Non-PII | Identifier | None | Source |
| `subject_category` | Curriculum discipline | TEXT | STEM, Languages, etc. | Subject | Static | Non-PII | Eligible Feature | None | Source |
| `max_score` | Standard theoretical ceiling | REAL | 100.0 | Subject | Static | Non-PII | Normalization Base | None | Source |
| `difficulty_band` | Baseline cognitive difficulty band | TEXT | Foundational, Interm, Adv | Subject | Static | Non-PII | Eligible Feature | None | Source |

---

## 3. Fact Tables Dictionary

### Fact_Student_Enrollment
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `enrollment_id` | Primary Key for student-year row | INTEGER | $\ge 1$ | Student-Year | Annual Start | Non-PII | Feature Store Primary Key | None | Source |
| `student_id` | Foreign Key to Dim_Students | INTEGER | 1 to 200,000 | Student-Year | Annual Start | Non-PII | Identifier | None | Source |
| `school_id` | Foreign Key to Dim_Schools | INTEGER | 1 to 20 | Student-Year | Annual Start | Non-PII | Eligible Feature / Group | None | Source |
| `academic_year_id` | Foreign Key to Dim_Academic_Years | INTEGER | 1 to 20 | Student-Year | Annual Start | Non-PII | Temporal Split Key | None | Source |
| `grade_level_id` | Grade enrolled in this year | INTEGER | 1 to 12 | Student-Year | Annual Start | Non-PII | Eligible Feature | None | Source |
| `class_id` | Specific class cohort section | INTEGER | FK to Dim_Classes | Student-Year | Annual Start | Non-PII | Eligible Feature / Cluster | None | Source |
| `enrollment_status`| Status at start of academic year | TEXT | Enrolled, Transferred_In | Student-Year | Term 1 Start | Non-PII | Eligible Feature | None | Source |
| `promotion_status` | Year-end outcome (Promoted/Repeated)| TEXT | Pending, Promoted, Repeated | Student-Year | Annual End | Non-PII | **BANNED (Future Outcome)**| Critical | Derived |

### Fact_Academic_Records
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `academic_record_id`| Primary Key | INTEGER | $\ge 1$ | Student-Year | Annual End | Non-PII | Identifier | None | Source |
| `enrollment_id` | Foreign Key to Enrollment | INTEGER | 1:1 Enrollment | Student-Year | Term 1 / Annual | Non-PII | Join Key | None | Source |
| `term1_gpa` | Cumulative GPA across Term 1 subjects | REAL | 0.0 to 100.0 | Student-Year | **Term 1 Cutoff**| Non-PII | **ELIGIBLE (Primary Predictor)**| None | Derived |
| `term1_failed_subjects`| Count of failed subjects in Term 1 | INTEGER | 0 to 12 | Student-Year | **Term 1 Cutoff**| Non-PII | **ELIGIBLE FEATURE** | None | Derived |
| `term2_gpa` | Cumulative GPA across Term 2 | REAL | 0.0 to 100.0 | Student-Year | **Term 2 (Future)** | Non-PII | **BANNED (Target Leakage)** | Critical | Derived |
| `final_gpa_score` | Final Official Cumulative Annual GPA | REAL | 0.0 to 100.0 | Student-Year | **Annual End** | Non-PII | **MAIN REGRESSION TARGET** | Critical | Derived |
| `at_risk` | Academic failure or repetition flag | INTEGER | 0 (Safe), 1 (At Risk) | Student-Year | **Annual End** | Non-PII | **MAIN CLASSIFICATION TARGET**| Critical | Derived |
| `annual_class_rank` | Final position in classroom | INTEGER | 1 to Class Size | Student-Year | **Annual End** | Non-PII | **BANNED (Target Leakage)** | Critical | Derived |

### Fact_Subject_Assessments
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `assessment_id` | Primary Key for assessment row | INTEGER | $\ge 1$ | Student-Subject-Term | Term End | Non-PII | Identifier | None | Source |
| `term` | Term identifier | INTEGER | 1 or 2 | Student-Subject-Term | Term End | Non-PII | **Partition Filter Key** | High if = 2 | Source |
| `term_total_score` | Total assessment score in subject | REAL | 0.0 to 100.0 | Student-Subject-Term | Term End | Non-PII | Eligible if Term=1 | Critical if Term=2| Derived |
| `is_term_passed` | Passing indicator for subject | INTEGER | 0, 1 | Student-Subject-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Derived |

### Fact_Attendance
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `attendance_id` | Primary Key | INTEGER | $\ge 1$ | Student-Term | Term End | Non-PII | Identifier | None | Source |
| `term` | Term identifier | INTEGER | 1 or 2 | Student-Term | Term End | Non-PII | Partition Filter Key | High if = 2 | Source |
| `present_days` | Number of attended days | INTEGER | 0 to 120 | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Source |
| `unexcused_absence_days`| Truant / unexcused absence | INTEGER | 0 to 120 | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Source |
| `attendance_rate` | Attendance percentage | REAL | 0.0 to 100.0 | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Derived |
| `chronic_absence_flag` | At risk of chronic absenteeism | INTEGER | 0, 1 | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Derived |

### Fact_Homework
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `homework_id` | Primary Key | INTEGER | $\ge 1$ | Student-Subject-Term | Term End | Non-PII | Identifier | None | Source |
| `term` | Term identifier | INTEGER | 1 or 2 | Student-Subject-Term | Term End | Non-PII | Partition Filter Key | High if = 2 | Source |
| `completion_rate` | Submitted / assigned ratio | REAL | 0.0 to 100.0 | Student-Subject-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Derived |
| `average_score` | Average score on homework | REAL | 0.0 to 100.0 | Student-Subject-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Derived |

### Fact_Behavior
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `behavior_id` | Primary Key | INTEGER | $\ge 1$ | Student-Term | Term End | Non-PII | Identifier | None | Source |
| `term` | Term identifier | INTEGER | 1 or 2 | Student-Term | Term End | Non-PII | Partition Filter Key | High if = 2 | Source |
| `disciplinary_incidents`| Count of behavioral violations | INTEGER | $\ge 0$ | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Source |
| `behavior_score` | Composite behavioral index | REAL | 0.0 to 100.0 | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Derived |

### Fact_Parent_Engagement
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `parent_engagement_id`| Primary Key | INTEGER | $\ge 1$ | Student-Term | Term End | Non-PII | Identifier | None | Source |
| `term` | Term identifier | INTEGER | 1 or 2 | Student-Term | Term End | Non-PII | Partition Filter Key | High if = 2 | Source |
| `parent_login_count` | Parent portal login events | INTEGER | $\ge 0$ | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Source |
| `notification_response_rate`| Response percentage to alerts | REAL | 0.0 to 100.0 | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Derived |

### Fact_Finance
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `finance_id` | Primary Key | INTEGER | $\ge 1$ | Student-Term | Term End | Non-PII | Identifier | None | Source |
| `term` | Term identifier | INTEGER | 1 or 2 | Student-Term | Term End | Non-PII | Partition Filter Key | High if = 2 | Source |
| `balance_remaining` | Unpaid balance as of term | REAL | $\ge 0.0$ | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Derived |
| `payment_status` | Status of fee settlement | TEXT | Fully_Paid, Unpaid, etc. | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Source |
| `financial_hardship_flag`| Hardship indicator | INTEGER | 0, 1 | Student-Term | Term End | Non-PII | Eligible if Term=1 | High if Term=2 | Source |

### Fact_Teacher_Assignments & Performance
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `teacher_id` | Assigned teacher | INTEGER | FK to Dim_Teachers | Assignment | Annual Start | Non-PII | Classroom Context | None | Source |
| `subject_term1_average`| Term 1 student average under teacher| REAL | 0.0 to 100.0 | Teacher-Year | Term 1 Cutoff | Non-PII | Eligible (Teacher Context)| None | Derived |
| `teacher_effectiveness_score`| Annual derived effectiveness index | REAL | 0.0 to 100.0 | Teacher-Year | Annual End | Non-PII | Eligible ONLY from Year $t-1$ | High if current year | Derived |

### Fact_Student_Transfers
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `transfer_id` | Primary Key | INTEGER | $\ge 1$ | Transfer Event | Event Date | Non-PII | Identifier | None | Source |
| `student_id` | Transferred student | INTEGER | FK to Dim_Students | Transfer Event | Event Date | Non-PII | Join Key | None | Source |
| `from_school_id` / `to_school_id`| Source and destination schools | INTEGER | $from \ne to$ | Transfer Event | Event Date | Non-PII | Transfer Analysis | None | Source |
| `transfer_reason` | Reason for transfer | TEXT | Relocation, Academic, etc.| Transfer Event | Event Date | Non-PII | Eligible if before cutoff| High if after cutoff | Source |

### Fact_School_Year_Metrics & Rankings
| Column | Description | Type | Range / Domain | Grain | Availability | PII Status | ML Eligibility | Leakage Risk | Derived/Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `school_id` | Evaluated school | INTEGER | 1 to 20 | School-Year | Annual End | Non-PII | Grouping Key | None | Source |
| `school_academic_value_added`| Estimated school value added | REAL | Empirical distribution | School-Year | Annual End | Non-PII | Eligible ONLY from Year $t-1$ | High if current year | Derived |
| `school_performance_index`| Multi-criteria composite index | REAL | 0.0 to 100.0 | School-Year | Annual End | Non-PII | Eligible ONLY from Year $t-1$ | High if current year | Derived |
| `national_rank` | Network rank among 20 schools | INTEGER | 1 to 20 | School-Year-Rank| Annual End | Non-PII | Benchmark Target | High if current year | Derived |
| `governorate_rank` / `area_rank`| Local geographic ranks | INTEGER | $\ge 1$ | School-Year-Rank| Annual End | Non-PII | Benchmark Target | High if current year | Derived |
