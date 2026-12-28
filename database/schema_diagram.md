# Relational Database Schema ER Diagram
### Intelligent Educational Analytics & School Recommendation System

This entity-relationship diagram illustrates the complete normalized data model supporting 200,000 unique students, 20 independent schools, 20 academic years, instructional workflows, behavioral dimensions, school intelligence metrics, and predictive modeling partitions.

```mermaid
erDiagram
    Dim_Governorates ||--o{ Dim_Areas : "contains"
    Dim_Governorates ||--o{ Dim_Schools : "locates"
    Dim_Governorates ||--o{ Dim_Students : "residence of"

    Dim_Areas ||--o{ Dim_Schools : "contains"
    Dim_Areas ||--o{ Dim_Students : "residence of"

    Dim_Academic_Years ||--o{ Dim_Classes : "conducts"
    Dim_Academic_Years ||--o{ Fact_Student_Enrollment : "enrolled in"
    Dim_Academic_Years ||--o{ Fact_Teacher_Assignments : "scheduled in"
    Dim_Academic_Years ||--o{ Fact_Teacher_Performance : "evaluated in"
    Dim_Academic_Years ||--o{ Fact_Student_Transfers : "transferred in"
    Dim_Academic_Years ||--o{ Fact_School_Year_Metrics : "measured in"
    Dim_Academic_Years ||--o{ Fact_School_Rankings : "ranked in"

    Dim_Schools ||--o{ Dim_Classes : "operates"
    Dim_Schools ||--o{ Fact_Student_Enrollment : "registers"
    Dim_Schools ||--o{ Fact_Teacher_Assignments : "employs for"
    Dim_Schools ||--o{ Fact_Teacher_Performance : "records"
    Dim_Schools ||--o{ Fact_Student_Transfers : "origin / destination"
    Dim_Schools ||--o{ Fact_School_Year_Metrics : "aggregates"
    Dim_Schools ||--o{ Fact_School_Rankings : "ranks"

    Dim_Grade_Levels ||--o{ Dim_Classes : "categorizes"
    Dim_Grade_Levels ||--o{ Bridge_Grade_Subjects : "requires"
    Dim_Grade_Levels ||--o{ Fact_Student_Enrollment : "assigned to"

    Dim_Subjects ||--o{ Bridge_Grade_Subjects : "associated with"
    Dim_Subjects ||--o{ Fact_Subject_Assessments : "tested on"
    Dim_Subjects ||--o{ Fact_Homework : "assigned for"
    Dim_Subjects ||--o{ Fact_Teacher_Assignments : "taught by"

    Dim_Classes ||--o{ Fact_Student_Enrollment : "attends"
    Dim_Classes ||--o{ Fact_Teacher_Assignments : "instructed by"

    Dim_Students ||--o{ Fact_Student_Enrollment : "progresses through"
    Dim_Students ||--o{ Fact_Student_Transfers : "relocates via"

    Dim_Teachers ||--o{ Fact_Teacher_Assignments : "delivers"
    Dim_Teachers ||--o{ Fact_Teacher_Performance : "achieves"

    Fact_Student_Enrollment ||--|| Fact_Academic_Records : "summarizes (Annual & Term 1)"
    Fact_Student_Enrollment ||--o{ Fact_Subject_Assessments : "details (Term 1 & Term 2)"
    Fact_Student_Enrollment ||--o{ Fact_Attendance : "logs (Term 1 & Term 2)"
    Fact_Student_Enrollment ||--o{ Fact_Homework : "submits (Term 1 & Term 2)"
    Fact_Student_Enrollment ||--o{ Fact_Behavior : "records (Term 1 & Term 2)"
    Fact_Student_Enrollment ||--o{ Fact_Parent_Engagement : "tracks (Term 1 & Term 2)"
    Fact_Student_Enrollment ||--o{ Fact_Finance : "bills (Term 1 & Term 2)"

    Fact_School_Year_Metrics ||--o{ Fact_School_Rankings : "drives"
```

---

## Logical Groupings & Architectural Tiers

### 1. Administrative & Geographic Foundation (Hierarchy)
- **Dim_Governorates:** Top-level administrative divisions in Yemen (e.g., Sana'a, Aden, Taiz, Ibb, Hadhramaut, Hodeidah).
- **Dim_Areas:** District-level classification tagged with urban, semi-urban, or rural typology.
- **Dim_Schools:** 20 completely independent educational entities with distinct facilities, baseline resources, and geographical coordinates.

### 2. Temporal & Academic Structure
- **Dim_Academic_Years:** 20 verified academic cycles (`2006/2007` to `2025/2026`) with explicit `term1_end_date` timestamps enforcing the ML prediction cutoff.
- **Dim_Grade_Levels & Bridge_Grade_Subjects:** Primary (G1–G6), Lower Secondary (G7–G9), and Upper Secondary (G10–G12) curriculum framework.
- **Dim_Classes:** Cohort grouping per school, year, grade, and section.

### 3. Core Grain & Master Feature Store Backbone
- **Fact_Student_Enrollment:** The foundational backbone where **1 row = 1 student in 1 school in 1 academic year in 1 class**.
- **Fact_Academic_Records:** Summarizes Term 1 performance alongside end-of-year future outcomes (`final_gpa_score`, `at_risk`).

### 4. Instructional & Longitudinal Intelligence
- **Fact_Teacher_Assignments & Fact_Teacher_Performance:** Connects pedagogical resources directly to classroom outcomes.
- **Fact_Student_Transfers:** Tracks student movements between independent schools to measure post-transfer academic adjustments.
- **Fact_School_Year_Metrics & Fact_School_Rankings:** School-level value-added metrics, composite indices, and multi-dimensional rankings (Overall, Academic Growth, Teacher Effectiveness, At-Risk Reduction).
