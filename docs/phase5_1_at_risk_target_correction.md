# Phase 5.1 — Canonical At_Risk Target Contract & Repair Documentation

**Project:** Intelligent Educational Analytics & School Recommendation System  
**Dataset:** Full Synthetic Production Dataset (200,000 Unique Students, 45,549,357 Total Rows)  
**Execution Date:** 2026-09-22  
**Status:** Certified Authoritative Baseline for Phase 6+  

---

## 1. Executive Summary & Problem Diagnosis

During the Phase 5 Raw Data Quality Audit, an exhaustive, deterministic recomputation of the supervised classification target (`Fact_Academic_Records.at_risk`) against persisted observable fields revealed a critical data-contract defect:
- While the target exhibited expected macro prevalence ($\approx 12.09\%$, 140,471 records), row-by-row deterministic recomputation yielded **9,376 label mismatches** when re-derived from persisted records in `Fact_Academic_Records`, `Fact_Student_Enrollment`, and `Fact_Attendance`.
- Most critically, **15 borderline records** had `at_risk == 1` where `final_gpa_score == 55.00`, `promotion_status == 'Promoted'`, `term2_failed_subjects_count < 3`, and `attendance_rate > 70.0%`. These records were fundamentally unreconstructible from any persisted data.

### Root Cause Analysis
1. **Unpersisted In-Memory Truancy Shock:**
   In the historical Phase 4B generator (`src/data/generate_academics.py`), Condition 5 evaluated an in-memory synthetic variable:
   ```python
   att_rate_t2 = np.clip(np.random.normal(att_mean, 8.0, n_students), 40.0, 100.0)
   cond5 = (att_rate_t2 < 70.0) & (final_gpa < 65.0)
   ```
   This array was generated purely inside `generate_academic_records()` and discarded. When attendance records were subsequently generated in `src/data/generate_attendance.py`, an independent attendance simulation occurred. Consequently, the stored `at_risk` flag was tied to ghost attendance data that was never written to `Fact_Attendance`.
2. **Pre-Rounding Floating Point Target Assignment:**
   Conditions 1 and 5 were evaluated against the unrounded floating-point variable `final_gpa` before `np.round(final_gpa, 2)` was applied and stored as `final_gpa_score`. Students with `54.995 <= final_gpa < 55.000` received `at_risk = 1` from Condition 1, but their persisted GPA was rounded up to `55.00`, creating false negatives where a student with passing persisted GPA was flagged as failing.

---

## 2. The Canonical Target Contract V2

To establish complete scientific defensibility, reproducibility, and auditability, the canonical `At_Risk` target contract is formally defined strictly over **persisted observable end-of-year outcomes** in SQLite and Parquet:

$$\text{At\_Risk} = C_1 \lor C_2 \lor C_3 \lor C_4 \lor C_5$$

Where:
- **$C_1$ (Academic Failure):** Persisted `final_gpa_score < 55.0`
- **$C_2$ (Grade Retention):** Persisted `promotion_status == 'Repeated'`
- **$C_3$ (Institutional Dropout):** Persisted `promotion_status == 'Withdrawn'`
- **$C_4$ (Prerequisite Subject Failure):** Persisted `term2_failed_subjects_count >= 3`
- **$C_5$ (Chronic Truancy Academic Crisis):** Persisted Term-2 total absence rate $> 0.30$ ($> 30\%$, exactly equivalent to persisted Term-2 `attendance_rate < 70.0`) **AND** persisted `final_gpa_score < 65.0`.

### Mathematical Equivalence of Absence Formulations
Empirical testing across all 1,161,519 Term-2 records in `Fact_Attendance` verified:
$$\mathbb{I}\left(\frac{\text{excused\_absence\_days} + \text{unexcused\_absence\_days}}{\text{school\_days\_count}} > 0.30\right) \equiv \mathbb{I}(\text{attendance\_rate} < 70.0)$$
Both formulations yield **exactly 19,429** records with **0 mismatches**. Furthermore, `chronic_absence_flag` in `Fact_Attendance` was originally configured at `attendance_rate < 75.0` (absence $> 25\%$), and is superseded by the canonical $> 30\%$ requirement of $C_5$.

---

## 3. Dry-Run & Migration Statistics ($N = 1,161,519$)

### Individual Condition Counts:
- **$C_1$ (`final_gpa_score < 55.0`):** 36,540
- **$C_2$ (`promotion_status == 'Repeated'`):** 59,131
- **$C_3$ (`promotion_status == 'Withdrawn'`):** 44,872
- **$C_4$ (`term2_failed_subjects_count >= 3`):** 32,973
- **$C_5$ (Term 2 Absence $> 30\% \land \text{GPA} < 65.0$):** 4,428

### Label Shift & Net Prevalence:
- **Pre-Repair Stored `at_risk == 1`:** 140,471 (12.0937%)
- **Post-Repair Canonical `at_risk == 1`:** 140,051 (12.0576%)
- **Net Delta:** $-420$ records
- **Label Transitions:**
  - $0 \to 1$: 2,186 students (previously missed by unpersisted truancy mismatch)
  - $1 \to 0$: 2,606 students (falsely flagged by ghost truancy, plus all 15 GPA=55.00 boundary orphans)
  - Total Changed Labels: 4,792 (0.4126% of enrollments)
- **Deterministic Recomputation:**
  - Mismatches: **0**
  - False Positives: **0**
  - False Negatives: **0**

---

## 4. Execution Architecture & Guardrail Verification

### Guardrail 1: Full Binary Pre-Repair Preservation
Exact binary copies of the production database and Parquet file were preserved prior to modification:
- `data/corrections/phase5_1_at_risk/pre_repair/educational_system_phase4b.db`
  - SHA-256: `8e3b1775b24d82a700dc309e260e8112943baa345aebee392efff08eae8bab12`
  - Matches `phase4b_completion_manifest.json` bit-for-bit.
- `data/corrections/phase5_1_at_risk/pre_repair/fact_academic_records_phase4b.parquet`
  - SHA-256: `2594ccd0f67909dbe8be590ac8623f54064a5bc29d56083f9de490c3df541b6a`
  - Matches `phase4b_completion_manifest.json` bit-for-bit.
- `data/corrections/phase5_1_at_risk/original_at_risk_labels.parquet`
  - Contains all 1,161,519 original labels and keys for historical auditability.

### Guardrail 2: Staged / Atomic Migration
1. Corrected copies were staged in temporary files:
   - `database/educational_system_phase5_1.tmp.db`
   - `data/corrections/phase5_1_at_risk/fact_academic_records_phase5_1.tmp.parquet`
2. Full validation was executed against the `.tmp.` files prior to replacement:
   - SQLite `PRAGMA integrity_check` $\to$ `ok`
   - SQLite `PRAGMA foreign_key_check` $\to$ `0` violations
   - Row count: 1,161,519 (exact match)
   - All 12 non-target columns in `Fact_Academic_Records` identical to backup (0 differences)
3. Controlled atomic file swap was executed after 100% test pass.

### Guardrail 3: Version-Aware Hash Baseline
- `data/raw/metadata/phase4b_completion_manifest.json` is preserved untouched as the historical Phase 4B baseline.
- `data/raw/metadata/phase5_1_corrected_manifest.json` was created and established as the **authoritative production baseline for Phase 6+**.
- All 21 unaffected Parquet files retain **exactly** their Phase 4B SHA-256 digests.
- Test suites (`tests/test_phase5_raw_validation.py`, `tests/test_full_generation.py`) were updated to validate production artifacts against the authoritative V2 manifest while auditing archived artifacts against the historical manifest.

### Guardrail 4: Phase Semantics & Feature Boundary Documentation
- Official project sequence:
  - **Phase 6:** ETL Pipeline & Feature Store Construction
  - **Phase 7:** Target Leakage Audit & Prediction Cutoff Certification
  - **Phase 8:** Temporal Train / Validation / Test Splitting
  - **Phase 9:** Preprocessing & Feature Engineering
  - **Phase 10:** Regression Modeling (`Final_GPA_Score`)
  - **Phase 11:** Classification Modeling (`At_Risk`)
- **Leakage Boundary Rule:**
  - `At_Risk` is **end-of-year ground truth**.
  - All model inputs must respect the **End-of-Term-1 Cutoff**.
  - Strictly forbidden predictors include: `At_Risk`, `final_gpa_score`, Term 2 grades, Term 2 attendance, Term 2 failed subjects, final `promotion_status`, withdrawal dates after Term 1, and annual rankings.
  - Model training does **NOT** start in Phase 6 or Phase 7.

---

## 5. Generator V2 Implementation

- Historical generator snapshot `data/raw/metadata/generator_snapshot_phase4b/` remains 100% frozen and untouched.
- Working generator architecture updated:
  1. `src/data/generate_academics.py`: Removed in-memory ghost truancy shock. Academic records are initially generated, and `derive_at_risk_from_persisted_outcomes(conn)` is provided as a deterministic post-generation step.
  2. `src/data/run_generation.py`: Added explicit execution of `derive_at_risk_from_persisted_outcomes(conn)` immediately after `Fact_Attendance` is committed to SQLite.
  3. Automated integration test `test_v2_generator_integration` verified that fresh small-scale generation produces `stored At_Risk == recomputed canonical conditions` with **0 mismatches**.

---

## 6. Authoritative Production Hashes (Phase 5.1 Baseline)

| Artifact | Size (Bytes) | SHA-256 Digest | Status |
| :--- | :--- | :--- | :--- |
| `database/educational_system.db` | 4,173,197,312 | `e475537bcb8392eb89259159dbf5946c166e9efbd6bb80db70771436123d7b5f` | **Authoritative V2 Target** |
| `data/raw/facts/fact_academic_records.parquet` | 18,227,626 | `404573e00cbf9bda77de2060426755ae159965ff2f8ce3ca7912a32a3015628a` | **Authoritative V2 Target** |
| *(Remaining 21 Parquet Files)* | Various | Unchanged from Phase 4B | **Verified Identical** |

Phase 5.1 is complete, verified, and closed. The production dataset is fully certified for Phase 6.
