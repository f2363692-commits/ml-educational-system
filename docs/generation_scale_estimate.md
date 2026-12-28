# Generation Scale Estimate & Computational Resource Budget
### Intelligent Educational Analytics & School Recommendation System
*(Updated in Phase 3.1: Reconciled Capacity, Realistic Scale, and Pilot Gate)*

> [!IMPORTANT]
> **DISCLAIMER:** The disk storage, memory, and runtime metrics below are **PLANNING ESTIMATES — TO BE EMPIRICALLY BENCHMARKED AND VERIFIED BY PHASE 4 PILOT GENERATION**. They are not unverified operational guarantees.

---

## 1. Longitudinal Cohort Dynamics & Reconciled Scaling Model

- **Total Unique Students:** Exactly **200,000**.
- **System Lifespan:** Exactly **20 Academic Years** (`2006/2007` through `2025/2026`).
- **Active Institutional Network:** **20 Independent Schools** with individual capacities ranging between $2,600$ and $5,200$ students.
- **Total Network Physical Capacity:** **76,500 seats**.
- **Concurrent Active Students per Academic Year:** Approximately **48,000 to 65,000 active students** across the 20 schools simultaneously (Capacity utilization: $63\% - 85\%$, maintaining healthy operational spare capacity).
- **Average Longitudinal Tenure per Student:** A student spends an average of $\approx 5.75$ years enrolled in the system.
- **Expected Total Student-Year Enrollment Rows:** **1,100,000 to 1,280,000 rows** (Mean estimate: $\approx 1,180,000$).

---

## 2. Table-by-Table Expected Volumetric Estimates

| Entity / Relational Table | Grain Definition | Full System Estimate Range | Mean Estimate (Full 200k) | Pilot Generation Estimate (5k–10k Students) |
| :--- | :--- | :--- | :--- | :--- |
| **Dim_Governorates** | 1 row = 1 Governorate | Fixed (6) | **6** | **6** |
| **Dim_Areas** | 1 row = 1 District ($\ge 2$ schools/area) | Fixed (9) | **9** | **9** |
| **Dim_Schools** | 1 row = 1 Independent School | Fixed (20) | **20** | **20** |
| **Dim_Academic_Years** | 1 row = 1 Academic Cycle | Fixed (20) | **20** | **20** |
| **Dim_Grade_Levels** | 1 row = 1 Grade (G1–G12) | Fixed (12) | **12** | **12** |
| **Dim_Subjects** | 1 row = 1 Subject Catalog entry | Fixed (10) | **10** | **10** |
| **Bridge_Grade_Subjects** | 1 row = 1 Grade-Subject link | Fixed (96) | **96** | **96** |
| **Dim_Teachers** | 1 row = 1 Unique Teacher | $2,800 - 3,800$ | **3,250** | $600 - 900$ |
| **Dim_Classes** | 1 row = 1 Class Section per Year | $20,000 - 26,000$ | **23,400** | $12,000 - 18,000$ |
| **Dim_Students** | 1 row = 1 Unique Student | **200,000** | **200,000** | **5,000 – 10,000** |
| **Fact_Student_Enrollment** | 1 row = 1 Student-School-Year | $1,100,000 - 1,280,000$ | **1,180,000** | **28,000 – 58,000** |
| **Fact_Academic_Records** | 1 row = 1 Student-Year Summary | $1,100,000 - 1,280,000$ | **1,180,000** | **28,000 – 58,000** |
| **Fact_Attendance** | 1 row = 1 Student per Term | $2,200,000 - 2,560,000$ | **2,360,000** | **56,000 – 116,000** |
| **Fact_Homework** | 1 row = 1 Student-Subject-Term | $16,000,000 - 19,500,000$ | **17,700,000** | **420,000 – 870,000** |
| **Fact_Behavior** | 1 row = 1 Student per Term | $2,200,000 - 2,560,000$ | **2,360,000** | **56,000 – 116,000** |
| **Fact_Parent_Engagement** | 1 row = 1 Student per Term | $2,200,000 - 2,560,000$ | **2,360,000** | **56,000 – 116,000** |
| **Fact_Finance** | 1 row = 1 Student per Term | $2,200,000 - 2,560,000$ | **2,360,000** | **56,000 – 116,000** |
| **Fact_Subject_Assessments** | 1 row = 1 Student-Subject-Term | $16,000,000 - 19,500,000$ | **17,700,000** | **420,000 – 870,000** |
| **Fact_Teacher_Assignments**| 1 row = 1 Teacher-Class-Subject | $130,000 - 180,000$ | **155,000** | $60,000 - 90,000$ |
| **Fact_Teacher_Performance**| 1 row = 1 Teacher-School-Year | $46,000 - 60,000$ | **54,000** | $10,000 - 15,000$ |
| **Fact_Student_Transfers** | 1 row = 1 Inter-Year Transfer | $28,000 - 42,000$ | **35,000** | **850 – 1,900** |
| **Fact_School_Year_Metrics**| 1 row = 1 School-Year Macro | Exactly 400 | **400** | **400** |
| **Fact_School_Rankings** | 1 row = 1 School-Year-Rank Type | Exactly 2,800 | **2,800** | **2,800** |

---

## 3. Storage Footprint & Memory Strategy Estimates

### Projected Disk Storage (Planning Estimates — to be verified via Pilot):
- `Fact_Subject_Assessments.parquet`: $\approx 180 \text{ MB} - 220 \text{ MB}$
- `Fact_Homework.parquet`: $\approx 160 \text{ MB} - 195 \text{ MB}$
- `Fact_Attendance.parquet`: $\approx 22 \text{ MB} - 28 \text{ MB}$
- `Fact_Student_Enrollment.parquet`: $\approx 18 \text{ MB} - 24 \text{ MB}$
- `Fact_Academic_Records.parquet`: $\approx 22 \text{ MB} - 28 \text{ MB}$
- `ml_master_feature_store.parquet`: $\approx 65 \text{ MB} - 85 \text{ MB}$
- `educational_system.db` (SQLite): $\approx 100 \text{ MB} - 280 \text{ MB}$
- **Total Projected Storage:** $\approx 600 \text{ MB} - 880 \text{ MB}$

### Execution Memory Strategy:
- **Temporal Slicing:** Generation runs year-by-year in 20 annual vectorized batches ($\approx 58,000$ active students per batch).
- **Projected Peak RAM:** Estimated $\approx 1.2 \text{ GB} - 1.6 \text{ GB}$ (to be empirically monitored during Pilot).
- **Memory Cleanup:** Explicit garbage collection `gc.collect()` executed after each annual batch is serialized to disk.
