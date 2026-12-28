# Master Synthetic Educational Data Generation Specification
### Intelligent Educational Analytics & School Recommendation System
*(Updated in Phase 3.1: Consistent Capacity, Fictional Schools, 9 Balanced Areas, and Pilot Gate)*

---

## 1. Executive Charter & Core Contracts

### 1.1 The Population Contract
- **Unique Student Population:** Exactly **200,000 unique students** across the complete system lifespan.
- **Institutional Scale:** Exactly **20 independent schools** across 6 administrative governorates and 9 geographic districts in Yemen. (These schools are completely independent educational entities, NOT branches of a single brand).
- **Temporal Span:** Exactly **20 academic years** (`2006/2007` through `2025/2026`).
- **Student-Year Scale:** Longitudinal cohorts yield an average tenure of $\approx 5.75$ years per student, resulting in approximately **1,100,000 to 1,280,000 total Student-Year enrollment rows**.

### 1.2 Reconciled Capacity & Active Student Scale
- **Total Network Capacity:** **76,500 seats** across all 20 independent schools (individual school capacities range between $2,600$ and $5,200$).
- **Annual Active Students Range:** Between **48,000 and 65,000 active students per year** (average $\approx 58,000$).
- **Capacity Utilization:** Ranges between **$63\%$ and $85\%$**, ensuring realistic spare capacity is maintained and that annual enrollment **NEVER exceeds total network capacity or individual school capacity**.

### 1.3 The Inter-Year Transfer Contract (Version 1)
- **Policy Decision:** Student school transfers occur **EXCLUSIVELY BETWEEN ACADEMIC YEARS** (during summer recess).
- **Relational Integrity Rationale:** `Fact_Student_Enrollment` has the grain of `(student_id, academic_year_id)` with a strict `UNIQUE` constraint. Mid-year school swapping would violate this clean grain and create split-year evaluation noise. Inter-year transfers provide clean panel data for Before/After transfer impact analysis:
  $$\Delta \text{GPA} = \text{GPA}_{\text{Year } t+1 (\text{School } B)} - \text{GPA}_{\text{Year } t (\text{School } A)}$$

---

## 2. Geographic & School Network Specification (Fictionalized & Balanced)

### 2.1 Geographic Hierarchy
$$\text{Republic of Yemen} \longrightarrow \text{Governorate (6)} \longrightarrow \text{Area / District (9)} \longrightarrow \text{Independent Schools (20)}$$

### 2.2 Balanced Area Distribution (All Areas $\ge 2$ Schools)
To ensure **Area_Rank** is statistically meaningful and avoids single-school trivial rankings, the 20 schools are distributed across 9 districts such that **EVERY AREA CONTAINS AT LEAST 2 SCHOOLS ($\min \ge 2$)**, and **EVERY GOVERNORATE CONTAINS MULTIPLE SCHOOLS ($\min \ge 2$)**:

1. **Sana'a Governorate (5 Schools, 2 Areas):**
   - *Sana'a Central District (3 Schools):* SCH-01, SCH-02, SCH-03
   - *Sana'a North District (2 Schools):* SCH-04, SCH-05
2. **Aden Governorate (4 Schools, 2 Areas):**
   - *Aden Coastal District (2 Schools):* SCH-06, SCH-07
   - *Aden Metro District (2 Schools):* SCH-08, SCH-09
3. **Taiz Governorate (4 Schools, 2 Areas):**
   - *Taiz City District (2 Schools):* SCH-10, SCH-11
   - *Taiz Highland District (2 Schools):* SCH-12, SCH-13
4. **Ibb Governorate (3 Schools, 1 Area):**
   - *Ibb Central District (3 Schools):* SCH-14, SCH-15, SCH-16
5. **Hadhramaut Governorate (2 Schools, 1 Area):**
   - *Hadhramaut Valley District (2 Schools):* SCH-17, SCH-18
6. **Hodeidah Governorate (2 Schools, 1 Area):**
   - *Hodeidah Coast District (2 Schools):* SCH-19, SCH-20

### 2.3 Fictional School Portfolio (Heterogeneous Profiles)
All 20 school names are **unmistakably fictional/synthetic** to prevent any confusion with real educational institutions:
- **SCH-01:** Samaa Al-Maarifa Fictional Academy (Private, Co-Ed, Cap: 4,200, STEM)
- **SCH-02:** Yanabee Al-Uloom Experimental Complex (Public, Boys, Cap: 4,800, Languages)
- **SCH-03:** Ufoq Al-Mustaqbal Modern Secondary (Public, Girls, Cap: 5,200, Social Sciences)
- **SCH-04:** Sarh Al-Amal Educational Center (Public, Co-Ed, Cap: 3,600, Technology)
- **SCH-05:** Manarat Al-Ajyal Model Academy (Private, Co-Ed, Cap: 3,200, Attendance Culture)
- **SCH-06:** Rowad Al-Fikr Educational Complex (Public, Boys, Cap: 4,500, Social Sciences)
- **SCH-07:** Qabas Al-Diyaa Modern Secondary (Public, Girls, Cap: 4,000, Languages)
- **SCH-08:** Nebras Al-Maali Unified School (Private, Co-Ed, Cap: 3,800, STEM)
- **SCH-09:** Jusoor Al-Ibdaa Science Academy (Public, Co-Ed, Cap: 3,500, Remedial Growth)
- **SCH-10:** Dar Al-Tafawwoq Academic Complex (Public, Boys, Cap: 4,600, STEM)
- **SCH-11:** Himam Al-Azm Private Secondary (Private, Girls, Cap: 4,200, Languages)
- **SCH-12:** Bashaer Al-Ghad Enlightened School (Public, Co-Ed, Cap: 3,000, Attendance Culture)
- **SCH-13:** Wadi Al-Maaref Model Academy (Public, Co-Ed, Cap: 2,600, Remedial Growth)
- **SCH-14:** Reef Al-Taqaddum Educational Complex (Public, Boys, Cap: 4,400, STEM)
- **SCH-15:** Sahel Al-Nokhba Modern Secondary (Public, Girls, Cap: 3,800, Social Sciences)
- **SCH-16:** Wahat Al-Maharat Advanced School (Public, Co-Ed, Cap: 2,800, Remedial Growth)
- **SCH-17:** Minbar Al-Riyada Science Academy (Public, Boys, Cap: 4,000, STEM)
- **SCH-18:** Manarat Al-Fadila Model Secondary (Private, Girls, Cap: 3,500, Languages)
- **SCH-19:** Shams Al-Ishraq Educational Complex (Public, Co-Ed, Cap: 4,100, Remedial Growth)
- **SCH-20:** Awtad Al-Tatweer Educational Institute (Public, Co-Ed, Cap: 2,700, Vocational/Applied)

---

## 3. Two-Stage Generation Architecture: The Phase 4 Pilot Gate

Phase 4 generation will NOT immediately generate all 200,000 students. It is governed by a **Mandatory Pilot Gate**:

```text
========================================================================================
PHASE 4 EXECUTION WORKFLOW
========================================================================================
[STAGE 1: PILOT GENERATION]
 - Sample Size: 5,000 - 10,000 Unique Students across all 20 Schools and 20 Years
 - Verify Schema Integrity, Foreign Keys, CHECK constraints
 - Verify Final GPA distribution and boundary piling (count at 0.0 and 100.0)
 - Verify At_Risk prevalence (Acceptable Range: 10% - 18%)
 - Verify School capacity constraints (active students <= capacity)
 - Benchmark actual Generation Time, Peak RAM, and Parquet disk sizes
   |
   V
[PILOT GATE AUDIT: PASS / FAIL]
   |
   +---> If PASS: Proceed to Stage 2 using exact identical generator logic
   +---> If FAIL: Correct generative formula/parameters and re-test
   |
   V
[STAGE 2: FULL PRODUCTION SCALE GENERATION]
 - Generate full 200,000 Unique Students (~1.2M Student-Years)
========================================================================================
```

---

## 4. Target Distributions: Design Expectations vs Artificial Manipulation

Values such as `Final_GPA_Score mean ≈ 74.2` and `At_Risk prevalence ≈ 13.5%` are **statistical design expectations**, NOT rigid deterministic quotas:
- **Acceptable At_Risk Prevalence Range:** **$10.0\% - 18.0\%$**
- **Final GPA Distribution:** Smooth distribution without artificial mass spikes.
  - **Boundary Piling Check:** Percentage of students scoring exactly $0.0$ must be $< 0.1\%$; percentage scoring exactly $100.0$ must be $< 0.5\%$.
- Under no circumstances will records be post-hoc manipulated or forced merely to hit a specific arbitrary integer.

---

## 5. Computational Resource Budget (Planning Estimates)

> [!NOTE]
> All storage and memory figures below are **PLANNING ESTIMATES — TO BE EMPIRICALLY VERIFIED BY PILOT GENERATION BENCHMARKING**.

- **Estimated Master Feature Store Size:** $\approx 65 \text{ MB} - 95 \text{ MB}$ (Parquet Snappy)
- **Estimated Full System Parquet Storage:** $\approx 600 \text{ MB} - 890 \text{ MB}$
- **Estimated Peak Working RAM:** $\approx 1.2 \text{ GB} - 1.6 \text{ GB}$ (Year-by-year chunked processing)
- **Estimated Pilot Runtime:** $\approx 45 - 90 \text{ seconds}$
