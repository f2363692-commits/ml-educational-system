# Synthetic Generation Dependency Graph & Execution Sequence
### Intelligent Educational Analytics & School Recommendation System

This document visualizes the exact topological execution order required in Phase 4 to maintain strict relational foreign-key integrity and valid longitudinal cohorts without orphan records.

---

## 1. Topological Generation DAG (Directed Acyclic Graph)

```mermaid
flowchart TD
    subgraph Step1_Geography_Curriculum [Phase 4A: Master Structural Foundations]
        G1[Dim_Governorates] --> G2[Dim_Areas]
        G2 --> G3[Dim_Schools]
        T1[Dim_Academic_Years]
        C1[Dim_Grade_Levels]
        C2[Dim_Subjects]
        C1 --> C3[Bridge_Grade_Subjects]
        C2 --> C3
    end

    subgraph Step2_Staff_and_Facilities [Phase 4B: Faculty & Cohort Infrastructure]
        G3 --> CLS[Dim_Classes]
        T1 --> CLS
        C1 --> CLS
        G3 --> TCH[Dim_Teachers]
    end

    subgraph Step3_Student_Base [Phase 4C: Longitudinal Student Cohorts]
        G1 --> STD[Dim_Students]
        G2 --> STD
        T1 --> STD
        G3 --> STD
    end

    subgraph Step4_Longitudinal_Enrollment [Phase 4D: Sequential Year-by-Year Simulation]
        STD --> ENR[Fact_Student_Enrollment]
        G3 --> ENR
        T1 --> ENR
        C1 --> ENR
        CLS --> ENR
    end

    subgraph Step5_Term1_Operations [Phase 4E: Observable Term 1 Life]
        ENR --> SUB1[Fact_Subject_Assessments Term 1]
        ENR --> ATT1[Fact_Attendance Term 1]
        ENR --> HWK1[Fact_Homework Term 1]
        ENR --> BEH1[Fact_Behavior Term 1]
        ENR --> PAR1[Fact_Parent_Engagement Term 1]
        ENR --> FIN1[Fact_Finance Term 1]
        TCH --> TASN[Fact_Teacher_Assignments]
        CLS --> TASN
        C2 --> TASN
    end

    subgraph Step6_Cutoff_Boundary [*** PREDICTION CUTOFF FREEZE: MIDNIGHT END OF TERM 1 ***]
        SUB1 -.-> CUTOFF((Feature Extraction Boundary))
        ATT1 -.-> CUTOFF
        HWK1 -.-> CUTOFF
        BEH1 -.-> CUTOFF
        PAR1 -.-> CUTOFF
        FIN1 -.-> CUTOFF
    end

    subgraph Step7_Term2_and_Outcomes [Phase 4F: Future Term 2 & Annual Truth]
        SUB1 --> SUB2[Fact_Subject_Assessments Term 2]
        ATT1 --> ATT2[Fact_Attendance Term 2]
        HWK1 --> HWK2[Fact_Homework Term 2]
        BEH1 --> BEH2[Fact_Behavior Term 2]
        FIN1 --> FIN2[Fact_Finance Term 2]
        SUB2 --> ACR[Fact_Academic_Records Annual Outcomes]
        ENR --> ACR
        ACR --> TRF[Fact_Student_Transfers Between Years]
    end

    subgraph Step8_Macro_Analytics [Phase 4G: Derived Instructional & School Intelligence]
        ACR --> TPF[Fact_Teacher_Performance Annual]
        TASN --> TPF
        ACR --> SCM[Fact_School_Year_Metrics Macro]
        TPF --> SCM
        SCM --> SCR[Fact_School_Rankings Derived Multi-Level]
    end

    style CUTOFF fill:#ff9999,stroke:#cc0000,stroke-width:2px;
```

---

## 2. Detailed 23-Step Sequential Execution Pipeline

1. **`Dim_Governorates`:** Seed 6 administrative entities (Sana'a, Aden, Taiz, Ibb, Hadhramaut, Hodeidah).
2. **`Dim_Areas`:** Seed 20 districts mapped to their parent governorates.
3. **`Dim_Schools`:** Seed 20 independent schools with geographic, demographic, and capacity attributes.
4. **`Dim_Academic_Years`:** Seed exactly 20 cycles (`2006/2007` to `2025/2026`) with explicit `term1_end_date`.
5. **`Dim_Grade_Levels`:** Seed grades 1 through 12.
6. **`Dim_Subjects`:** Seed 10 curriculum subjects with difficulty bands.
7. **`Bridge_Grade_Subjects`:** Map appropriate subjects and credit hours to each grade level.
8. **`Dim_Teachers`:** Instantiate $\approx 3,150$ teacher identities with qualifications, experience, and baseline pedagogical skill.
9. **`Dim_Classes`:** Pre-allocate class sections per school, year, and grade level based on school capacity.
10. **`Dim_Students`:** Generate 200,000 unique student identities distributed across initial entry years.
11. **`Fact_Student_Enrollment` (Year $t$):** For active students, assign school, grade, and class section.
12. **`Fact_Teacher_Assignments` (Year $t$):** Assign teachers to class sections and subjects.
13. **`Fact_Subject_Assessments` (Term 1):** Compute Term 1 quizzes, coursework, midterms, and exam marks.
14. **`Fact_Attendance` (Term 1):** Compute Term 1 school days, present days, and excused/unexcused absences.
15. **`Fact_Homework` (Term 1):** Compute Term 1 assignment submissions and scores per subject.
16. **`Fact_Behavior` (Term 1):** Compute Term 1 disciplinary and positive engagement points.
17. **`Fact_Parent_Engagement` (Term 1):** Compute Term 1 parent portal activity and meeting attendance.
18. **`Fact_Finance` (Term 1):** Compute Term 1 billing, discounts, payments, and balances.
19. **`Fact_Subject_Assessments` & Life Facts (Term 2):** Simulate Term 2 progression, growth momentum, and spring exams.
20. **`Fact_Academic_Records` (Annual):** Aggregate credit-weighted `Final_GPA_Score` and assign `At_Risk` ground truth.
21. **`Fact_Student_Transfers` (Inter-Year):** For promoted students wishing to relocate, generate transfer records effective for Year $t+1$.
22. **`Fact_Teacher_Performance`:** Aggregate student academic growth and pass rates per teacher-year.
23. **`Fact_School_Year_Metrics` & `Fact_School_Rankings`:** Aggregate macro school metrics, calculate value-added, composite performance index, and multi-dimensional rankings.
