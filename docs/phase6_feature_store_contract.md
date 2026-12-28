# Phase 6 — Master Feature Store & Prediction Contract

**Project:** Intelligent Educational Analytics & School Recommendation System  
**Phase:** Phase 6 — ETL & Master Feature Store Construction  
**Authoritative Raw Baseline:** `data/raw/metadata/phase5_1_corrected_manifest.json`  
**Prediction Timing Cutoff:** Midnight of the concluding day of Term 1 (`term1_end_date`)  
**Status:** Certified Feature Store Contract V1  

---

## 1. Natural Grain & Entity Invariants

1. **Authoritative Table Grain:**
   - The master feature store models student educational progression at the annual enrollment grain:
     $$\text{Grain} = \text{student\_id} \times \text{academic\_year\_id} \equiv \text{enrollment\_id}$$
   - **Exact Expected Row Count:** Strictly **1,161,519**.
2. **Key Uniqueness:**
   - Primary identifier `enrollment_id` is 100% unique (zero duplicates).
   - Natural business grain `(student_id, academic_year_id)` is 100% unique (zero duplicate student-years).
3. **Aggregation Invariant:**
   - All lower-grain facts (e.g., subject assessments, homework assignments, teacher schedules) are deterministically aggregated to enrollment or class grain prior to joining.
   - Zero one-to-many joins or row multiplication permitted.

---

## 2. Prediction Cutoff & Timing Contract

```text
========================================================================================
PREDICTION CUTOFF: END OF TERM 1 (MIDNIGHT BEFORE TERM 2)
========================================================================================
[ALLOWED PREDICTORS - OBSERVED BY CUTOFF]
 - Static Student Demographics (Gender, Exact Age at Year Start, Location)
 - Term 1 Observable Academics (Term 1 GPA, Assessment Means/Stds, Component Scores)
 - Term 1 Observable Homework (Score Mean/Std, Completion Rate, Late Submission Ratio)
 - Term 1 Observable Attendance (Attendance Rate, Absence Breakdown, Chronic Flags)
 - Term 1 Observable Behavior (Score, Classroom Engagement, Disciplinary Incidents)
 - Term 1 Observable Parent Engagement (Portal Logins, Meetings Attended, Response Rate)
 - Term 1 Observable Finance (Tuition Due, Net Due, Payments Made by Cutoff, Hardship)
 - Student Historical Lags (Strictly prior years: source_year == target_year - 1)
 - Student Cumulative History (All years strictly prior: source_year < target_year)
 - School Context & Lagged Outcomes (School Characteristics, Prior-Year V2 At-Risk Rate)
 - Class-Level Teacher Context (Annual allocations established at school year start)
 - Transfer History (Between-years transfers established prior to Term 1)

----------------------------------------------------------------------------------------
[STRICTLY FORBIDDEN FROM PREDICTOR MATRICES - LEAKAGE]
 - Target Columns: Final_GPA_Score, At_Risk
 - All Term 2 Measurements (GPA, Assessments, Homework, Attendance, Behavior, Finance)
 - term2_failed_subjects_count
 - Final promotion_status ('Promoted', 'Repeated', 'Graduated', 'Withdrawn')
 - withdrawal_date (occurring after Term 1 cutoff)
 - annual_class_rank, school_rank
 - Quarantined Metrics:
     * Fact_School_Year_Metrics.school_academic_value_added
     * Fact_School_Year_Metrics.school_performance_index
     * Fact_School_Year_Metrics.school_performance_tier
     * Fact_Teacher_Performance.teacher_effectiveness_score
     * Fact_Teacher_Performance.student_growth_mean
     * Fact_School_Rankings.*
========================================================================================
```

---

## 3. Strict Target Contracts (Labels Only)

The feature store binds the two certified supervised targets as non-predictive outcome labels:

1. **Continuous Regression Target:**
   - Column: `target_final_gpa_score`
   - Source: Persisted `Fact_Academic_Records.final_gpa_score`
   - Domain: Continuous real $[0.0, 100.0]$ ($\mu = 74.94, \sigma = 10.43$, 0 nulls)
   - Role: `ROLE = TARGET`
2. **Binary Classification Target:**
   - Column: `target_at_risk`
   - Source: Canonical V2 `Fact_Academic_Records.at_risk`
   - Domain: Binary $\{0, 1\}$ ($N = 140,051$, prevalence = 12.0576%, 0 nulls)
   - Role: `ROLE = TARGET`

### Strict Cross-Target Isolation (Guardrail 2)
To guarantee zero cross-contamination during supervised modeling:
- **Regression Dataset View (`regression_dataset.parquet`):**
  - Contains candidate predictors, split keys, and `target_final_gpa_score`.
  - Strictly **excludes** `target_at_risk` and any derived transformation of the classification label.
- **Classification Dataset View (`classification_dataset.parquet`):**
  - Contains candidate predictors, split keys, and `target_at_risk`.
  - Strictly **excludes** `target_final_gpa_score` and any derived transformation of the regression target.

---

## 4. Retained Split Keys & Non-Predictive Metadata (Guardrail 3)

The following columns are retained in the master feature store and modeling datasets for traceability, Phase 8 temporal splitting, and subgroup validation, but are strictly barred from candidate predictor sets:
- `enrollment_id` (`ROLE = IDENTIFIER`, `candidate_for_* = False`)
- `student_id` (`ROLE = IDENTIFIER`, `candidate_for_* = False`)
- `academic_year_id` (`ROLE = JOIN_KEY`, `candidate_for_* = False`)
- `school_id` (`ROLE = JOIN_KEY`, `candidate_for_* = False`)
- `class_id` (`ROLE = JOIN_KEY`, `candidate_for_* = False`)

`grade_level_id` is retained as a valid, known-at-cutoff categorical predictor.

---

## 5. Exact Longitudinal Lag Semantics (Guardrail 4)

1. **Exact $t-1$ Lag Invariant:**
   - For any target record in academic year $t$:
     $$\text{prior\_year\_*} \iff \text{source\_year} == t - 1$$
   - If year $t-1$ was not observed for that student (e.g., student entered in year $t$, or experienced an enrollment gap), `prior_year_*` is strictly **NaN**. Blind substitution of earlier observed years is prohibited.
2. **Gap-Tolerant Metrics:**
   - `previous_observed_final_gpa`: Value from the most recent observed year prior to $t$.
   - `years_since_previous_observation`: $t - \text{source\_year}$.
3. **Cumulative Metrics:**
   - `cumulative_historical_gpa_mean`: Expanding average of all observed GPAs where $\text{source\_year} < t$.
   - `prior_enrollment_count`: Number of annual records observed strictly before year $t$.
   - `prior_repeat_count`: Cumulative grade repetitions experienced strictly before year $t$.
   - For first-year observed students ($t=1$ or initial enrollment), cumulative counts are 0 and historical averages are NaN.

---

## 6. Authoritative School Context & Canonical At-Risk Rollup (Guardrail 1)

1. **Recomputed Canonical Prior-Year Metrics:**
   - Prior-year school metrics are derived directly from base tables (`Fact_Academic_Records`, `Fact_Student_Enrollment`, `Fact_Attendance`, `Fact_Teacher_Assignments`) using strictly canonical V2 target outcomes.
   - In particular, `school_prior_year_at_risk_rate` is computed from canonical `at_risk` records in year $t-1$, eliminating reliance on pre-correction synthetic summaries.
2. **Exact Dynamic School Age:**
   - Derived as $\text{school\_age} = \text{academic\_year\_start\_year} - \text{establishment\_year}$.
3. **Quarantine Enforcement:**
   - `school_academic_value_added`, `school_performance_index`, and `school_performance_tier` remain strictly quarantined and omitted from predictor sets.

---

## 7. Attendance Flag Semantics & Equivalence (Guardrail 6)

1. **Raw 25% Chronic Absence Flag:**
   - Retained as `term1_chronic_absence_flag_25pct` reflecting the raw threshold of $\text{attendance\_rate} < 75.0$ (absence $> 25\%$, 27,089 positive cases).
2. **Deterministic 30% Absence Flag:**
   - Engineered as `term1_absence_gt30_flag` from $\frac{\text{excused} + \text{unexcused}}{\text{school\_days}} > 0.30$.
   - Empirically proven to be 100% mathematically equivalent to $\text{term1\_attendance\_rate} < 70.0$ (18,234 positive cases, 0 mismatches).
   - Serves as a cutoff-safe Term 1 early warning predictor.

---

## 8. Missingness & Feature Governance Contract (Guardrail 7 & 8)

1. **Missingness Preservation:**
   - Phase 6 enforces **zero imputation**. Legitimate missingness (MCAR late days, MAR engagement scores, structural payment date nulls, and first-year historical lag NaNs) is preserved as raw `NaN`.
   - Scaling, normalization, one-hot encoding, and synthetic sampling (SMOTE) are strictly deferred to Phase 9.
2. **Fairness & Sensitive Attributes:**
   - Sensitive attributes (`gender`, `home_governorate_id`, `home_area_id`, `term1_financial_hardship_flag`, `term1_discount_pct`) are flagged with `fairness_review_required = True` in `feature_catalog.csv`.
   - They are retained for Phase 13 algorithmic fairness and subgroup parity audits.

---

## 9. Output Deliverables & Cryptographic Artifacts

1. `data/processed/feature_store/ml_master_feature_store.parquet`: Master dataset (1,161,519 rows $\times$ all columns).
2. `data/processed/modeling/regression_dataset.parquet`: Dedicated regression view with target `target_final_gpa_score`.
3. `data/processed/modeling/classification_dataset.parquet`: Dedicated classification view with target `target_at_risk`.
4. `data/processed/feature_store/feature_catalog.csv`: Full column-level metadata, data types, and roles.
5. `data/processed/feature_store/feature_timing_registry.csv`: Timing cutoff and availability declarations.
6. `data/processed/feature_store/feature_store_manifest.json`: Cryptographic SHA-256 digests and operational metrics.
