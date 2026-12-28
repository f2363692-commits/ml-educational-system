# Phase 7 — Formal Target Leakage & Feature Timing Audit Report

**Project:** Intelligent Educational Analytics & School Recommendation System  
**Phase:** Phase 7 — Target Leakage & Timing Audit  
**Authoritative Raw Baseline:** [`data/raw/metadata/phase5_1_corrected_manifest.json`](../data/raw/metadata/phase5_1_corrected_manifest.json)  
**Authoritative Feature Store:** [`data/processed/feature_store/ml_master_feature_store.parquet`](../data/processed/feature_store/ml_master_feature_store.parquet)  
**Prediction Horizon / Cutoff:** Midnight concluding Term 1 (`term1_end_date`)  
**Status:** **CERTIFIED AND CLOSED — READY FOR PHASE 8**

---

## 1. Executive Summary

A formal, rigorous target leakage and feature timing audit was executed across all 120 features contained in the production Master Feature Store. The audit evaluated feature availability, causal order, longitudinal provenance, cross-target contamination, and quarantined metrics under the documented End-of-Term-1 prediction contract.

**Key Audit Conclusions:**
- **No identified leakage under the documented End-of-Term-1 timing and provenance contract.**
- **Regression Predictor Set:** Exactly **105 candidate features approved**, 15 features rejected (13 non-predictive identifiers/metadata keys + 2 targets). `target_at_risk` and any contemporaneous At_Risk derivations are **strictly absent (0 occurrences)**.
- **Classification Predictor Set:** Exactly **105 candidate features approved**, 15 features rejected (13 non-predictive identifiers/metadata keys + 2 targets). `target_final_gpa_score` and any contemporaneous GPA derivations are **strictly absent (0 occurrences)**.
- **Target Independence:** Ground-truth targets appear only in their designated modeling views with role `TARGET`.
- **Historical Provenance:** Exactly 100% of student prior-year features satisfy $\text{source\_year} == \text{target\_year} - 1$ (0 future-year violations). Cumulative features strictly satisfy $\text{source\_year} < \text{target\_year}$.
- **Timing Validity:** All 60 `TERM1_FEATURE` variables reflect events concluding on or before `term1_end_date`. Term 1 financial payments strictly satisfy $\text{payment\_date} \le \text{term1\_end\_date}$ (0 post-cutoff violations).
- **Quarantined Fields:** Quarantined synthetic variables (`school_academic_value_added`, `teacher_effectiveness_score`, etc.) have **0 occurrences**.
- **Automated Verification:** 20/20 dedicated tests passing in `tests/test_phase7_leakage_audit.py` and 120/120 total repository tests passing.

---

## 2. Prediction Cutoff & Leakage Governance Framework

### A. The Prediction Cutoff Invariant
The operational system deploys mid-year early warning interventions. The authoritative cutoff is:
$$\text{Prediction Cutoff} = \text{Dim\_Academic\_Years.term1\_end\_date}\quad (20\text{XX}+1-01-15)$$

- **Allowed Predictors:** Only facts, states, and longitudinal histories known to the school administration at or before this exact moment.
- **Forbidden Predictors (Leakage):** Any measurement occurring during Term 2, end-of-year exams, final promotion decisions, post-cutoff withdrawals, or derived summaries that incorporate end-of-year student outcomes.

### B. Formal Leakage Taxonomy
Each feature store column was classified into one mutually exclusive Phase 7 status and categorized:
- **`APPROVED`**: Cutoff-safe predictor with verified availability and historical provenance.
- **`REJECTED_IDENTIFIER`**: Non-predictive surrogate key, administrative entity code, or longitudinal join key.
- **`REJECTED_LEAKAGE`**: Contemporaneous target, target component, post-cutoff outcome, or cross-target contamination.
- **`REJECTED_QUARANTINED`**: Quarantined synthetic metric barred by data governance.
- **`REJECTED_TIMING_UNPROVEN`**: Unverifiable cutoff availability (0 features in production).
- **`REVIEW_ONLY`**: Governance status for sensitive/proxy features evaluated in Phase 13.

---

## 3. Regression Target Leakage Audit (`target_final_gpa_score`)

The regression target represents the cumulative final academic performance score ($[0, 100]$):
$$\text{Final\_GPA\_Score} = 0.5 \times \text{Term1\_GPA} + 0.5 \times \text{Term2\_GPA}$$

### Audit Findings:
1. **Target Copy:** `target_final_gpa_score` is strictly excluded from candidate predictors (`REJECTED_LEAKAGE`, category `TARGET_COPY`).
2. **Term 2 Components:** Term 2 GPA, Term 2 subject assessments, and Term 2 credits passed are **100% absent** from candidate predictors.
3. **End-of-Year Outcomes:** Annual promotion status (`Promoted`, `Repeated`, `Withdrawn`, `Graduated`), withdrawal dates, and final class/school ranks are **100% absent**.
4. **Historical GPA:** Prior-year final GPA (`prior_year_final_gpa`), cumulative GPA (`cumulative_historical_gpa_mean`), and previous observed GPA (`previous_observed_final_gpa`) were proven to derive strictly from academic years prior to the current prediction year ($\text{source\_year} < \text{target\_year}$).
5. **Cross-Target Contamination:** `target_at_risk` is completely absent from `regression_dataset.parquet`.

---

## 4. Classification Target Leakage Audit (`target_at_risk`)

Canonical `At_Risk` V2 is an end-of-year binary classification indicator ($Y \in \{0, 1\}$) triggered if any of five conditions are met:
- **C1:** $\text{Final\_GPA\_Score} < 55.0$
- **C2:** $\text{Promotion\_Status} == \text{'Repeated'}$
- **C3:** $\text{Promotion\_Status} == \text{'Withdrawn'}$
- **C4:** $\text{Term2\_Failed\_Subjects\_Count} \ge 3$
- **C5:** $\text{Term2\_Total\_Absence\_Rate} > 0.30 \text{ AND } \text{Final\_GPA\_Score} < 65.0$

### Audit Findings:
1. **Target Copy:** `target_at_risk` is strictly excluded from candidate predictors (`REJECTED_LEAKAGE`, category `TARGET_COPY`).
2. **Component C1 / C5:** Final GPA score is strictly absent from `classification_dataset.parquet` (`REJECTED_LEAKAGE`, category `TARGET_COMPONENT`).
3. **Component C2 / C3:** Current-year promotion/repeat/withdrawal outcomes are strictly absent.
4. **Component C4:** Current-year Term 2 failed subjects count is strictly absent. Note that `term1_failed_subjects_count` is observable at cutoff and is legitimate.
5. **Component C5:** Current-year Term 2 attendance is strictly absent. Note that `term1_absence_gt30_flag` reflects Term 1 attendance only and is legitimate.
6. **Cross-Target Contamination:** `target_final_gpa_score` is completely absent from `classification_dataset.parquet`.

---

## 5. Timing Proof & Cutoff Verification

Every feature with role `TERM1_FEATURE` was audited against source table generation logic:
- **Academics (`Fact_Academic_Records`, `Fact_Subject_Assessments`):** Filtered strictly on `term == 1`. Includes quizzes, coursework, midterm exams, and oral exams conducted before January 15.
- **Attendance (`Fact_Attendance`):** Filtered strictly on `term == 1`. Unexcused/excused absences and chronic absence flags represent Term 1 operational tallies.
- **Homework (`Fact_Homework`):** Filtered strictly on `term == 1`. Tracks Term 1 assignment submissions, late turn-ins, and completion rates.
- **Behavior (`Fact_Behavior`):** Filtered strictly on `term == 1`. Summarizes behavioral conduct scores, merits, and disciplinary incident severity logged during Term 1.
- **Parent Engagement (`Fact_Parent_Engagement`):** Filtered strictly on `term == 1`. Covers parent portal logins, conferences attended, and communication response rates during Term 1.
- **Finance (`Fact_Finance`):** Filtered strictly on `term == 1`. All 1,137,879 populated payment dates fall on or before `20XX-10-15`, strictly preceding the January 15 cutoff (**0 post-cutoff payment dates**).
- **Teacher Context (`Fact_Teacher_Assignments`):** Reflects annual staffing allocations determined at school year inception. Zero post-cutoff teacher performance evaluations or student growth scores entered.

---

## 6. Longitudinal Provenance Audit

| Feature Subset | Audit Invariant | Population Checked | Violations Found | Verification Detail |
|---|---|---|---|---|
| **Student Lag ($t-1$)** | $\text{source\_year} == \text{target\_year} - 1$ | 961,519 non-null rows | **0** | Window join strictly enforces $t-1$ lag. |
| **First-Year Enrollments ($t=1$)** | All prior-year features == NaN | 43,995 rows | **0** | Zero synthetic imputation or leakage. |
| **Previous Observed GPA** | $\text{source\_year} < \text{target\_year}$ | 961,519 non-null rows | **0** | Verified $\text{years\_since} \ge 1$. |
| **Cumulative Historical GPA** | $\text{source\_year} < \text{target\_year}$ | 1,117,524 non-null rows | **0** | Year 1 enrollments are 100% NaN. |
| **School Lag ($t-1$)** | $\text{source\_year} == \text{target\_year} - 1$ | 1,117,524 non-null rows | **0** | Recomputed from canonical base tables. |
| **School Year 1 ($t=1$)** | All school prior-year metrics == NaN | 43,995 rows | **0** | Year 1 school metrics are 100% NaN. |
| **Student Transfers** | $\text{transfer\_date} < \text{cutoff}$ | 31,674 transfer events | **0** | Summer/between-year transfers only. |

---

## 7. Entity Identifiers & Quarantined Fields

### A. Identifier & Non-Predictive Metadata Keys
The following 13 columns were rejected from candidate predictors and categorized as `REJECTED_IDENTIFIER`:
`enrollment_id`, `student_id`, `school_id`, `academic_year_id`, `class_id`, `initial_school_id`, `initial_enrollment_year_id`, `home_governorate_id`, `home_area_id`, `governorate_id`, `area_id`, `prior_year_source_year`, `school_prior_year_source_year`.
- *Note:* `grade_level_id` is an approved candidate predictor as it represents an observable, known educational state at cutoff.

### B. Quarantined Synthetic Metrics
The following barred fields from `config/raw_feature_quarantine.yaml` were audited:
- `school_academic_value_added`: **0 occurrences**
- `school_performance_index`: **0 occurrences**
- `school_performance_tier`: **0 occurrences**
- `teacher_effectiveness_score`: **0 occurrences**
- `student_growth_mean`: **0 occurrences**
- `annual_class_rank`: **0 occurrences**
- `Fact_School_Rankings.*`: **0 occurrences**

---

## 8. Empirical Association Diagnostics

Univariate linear associations (Pearson $r$ for regression, point-biserial for classification) were calculated across all 1,161,519 records:
- **Maximum Association with `Final_GPA_Score`:** `term1_gpa` ($r = 0.9296$). This strong association is expected because Final GPA is defined by educational policy as the arithmetic mean of Term 1 and Term 2 GPA. However, $1 - r^2 \approx 13.6\%$ of the variance is unexplained, representing genuine Term 2 performance variation.
- **Maximum Association with `At_Risk`:** `term1_failed_subjects_count` ($r = 0.3857$) and `term1_gpa` ($r = -0.3966$).
- **Deterministic Leakage Check ($|r| > 0.95$):** Exactly **0 candidate features** exhibit $|r| > 0.95$ with either target.
- **Flagged Suspicious Associations:** `term1_gpa` and `term1_subject_score_mean` were flagged with `suspicious_association = True` in the registry due to high collinearity ($r > 0.90$), but approved following causal and timing provenance verification.

---

## 9. Feature Governance & Fairness Review Registry

In alignment with Guardrail 8, **10 candidate features** were designated with `fairness_review_required = True` and categorized under `PROXY_REVIEW`:
1. `gender` (Demographic protected class)
2. `home_governorate_id` (Geographic proxy)
3. `home_area_id` (Geographic proxy)
4. `governorate_id` (School location proxy)
5. `area_id` (School location proxy)
6. `is_attending_home_area` (Commuting disparity proxy)
7. `is_attending_home_governorate` (Commuting disparity proxy)
8. `term1_financial_hardship_flag` (Socioeconomic indicator)
9. `term1_discount_pct` (Tuition subsidy indicator)
10. `term1_net_tuition_due` (Household economic burden proxy)

*Governance Note:* These features are approved for modeling input but are flagged for dedicated bias, parity, and disparate impact evaluations during Phase 13.

---

## 10. Audit Artifact Inventory

All Phase 7 audit artifacts have been generated in [`data/processed/leakage_audit/`](../data/processed/leakage_audit/):

| Artifact | Type | Rows | Size | Description |
|---|---|---|---|---|
| **`regression_approved_features.txt`** | Text | 105 | 2.73 KB | Exact list of approved regression predictors (1 per line). |
| **`classification_approved_features.txt`** | Text | 105 | 2.73 KB | Exact list of approved classification predictors (1 per line). |
| **`regression_rejected_features.csv`** | CSV | 15 | 3.30 KB | Rejection reasons, categories, and evidence for regression. |
| **`classification_rejected_features.csv`** | CSV | 15 | 3.31 KB | Rejection reasons, categories, and evidence for classification. |
| **`feature_leakage_registry.csv`** | CSV | 120 | 39.19 KB | Comprehensive audit registry across all 120 feature store columns. |
| **`feature_timing_audit.csv`** | CSV | 120 | 13.94 KB | Detailed timing verification matrix with source provenance. |
| **`src/validation/leakage_audit.py`** | Python | - | 10.45 KB | Reusable leakage audit and verification script. |
| **`tests/test_phase7_leakage_audit.py`** | Pytest | 20 tests | 8.86 KB | 20 automated audit assertions. |

---

## 11. Exit Gate Verification

- **Phase 6 Artifacts Unchanged:** Verified against `feature_store_manifest.json` (all 5 SHA-256 digests match).
- **Raw Production Data Unchanged:** Verified against `phase5_1_corrected_manifest.json` (all 22 Parquet digests and DB digest match).
- **Automated Test Results:**
  - `tests/test_phase7_leakage_audit.py`: **20/20 PASSED** in 4.23s
  - `tests/`: **120/120 PASSED** in full repository regression suite.
- **Decision:** No identified leakage under the documented End-of-Term-1 timing and provenance contract. **Ready for Phase 8.**
