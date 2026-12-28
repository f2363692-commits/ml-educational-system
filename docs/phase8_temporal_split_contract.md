# Phase 8: Authoritative Temporal Train / Validation / Test Split Contract

**Project**: Intelligent Educational Analytics & School Recommendation System  
**Phase Status**: CERTIFIED AND CLOSED  
**Date**: September 2026  
**Contract Version**: 1.0.0  

---

## 1. Executive Summary & Split Composition

Phase 8 establishes the authoritative, immutable temporal partition of the 1,161,519 student-year enrollment records for both Regression and Classification modeling datasets. Splitting is executed purely along the temporal dimension using semantically validated academic years from `Dim_Academic_Years`.

| Split Partition | Academic Years | Calendar Start Years | Row Count | Percentage | Unique Students | Active Schools |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TRAIN** | 2006/2007 through 2021/2022 (16 years) | 2006 – 2021 | 914,534 | 78.74% | 167,167 | 20 / 20 |
| **VALIDATION** | 2022/2023 and 2023/2024 (2 years) | 2022 – 2023 | 123,610 | 10.64% | 69,922 | 20 / 20 |
| **TEST** (Holdout) | 2024/2025 and 2025/2026 (2 years) | 2024 – 2025 | 123,375 | 10.62% | 69,899 | 20 / 20 |
| **TOTAL** | **20 Academic Years** | **2006 – 2025** | **1,161,519** | **100.00%** | **200,000** | **20 / 20** |

All 1,161,519 enrollments are assigned exactly once with **0 unassigned rows**, **0 duplicate assignments**, and **0 enrollment overlap** across splits.

---

## 2. Why Primary Random Splitting is Inappropriate

Random splitting (e.g., standard 80/20 train/test split or k-fold cross-validation) is fundamentally flawed for educational early-warning systems:
1. **Temporal Information Leakage**: Random partitioning shuffles records across time, allowing models to train on data from future academic years (e.g., 2025/26) to predict outcomes in past academic years (e.g., 2012/13).
2. **Autocorrelation Exploitation**: Macro trends, grading policies, school leadership changes, and curriculum shifts in year $t$ would be present in both training and test sets, artificially inflating performance metrics.
3. **Deployment Discordance**: Machine learning systems in educational production never predict the past from the future. An early warning system trained on historical data must predict the performance of future cohorts.

---

## 3. Why Temporal Evaluation Matches Real-World Deployment

In operational reality, an early warning model is deployed at a fixed calendar date (End of Term 1) of an upcoming academic year to identify students needing intervention before the year concludes. Temporal splitting reproduces this deployment mechanism:
- The historical repository (2006/07–2021/22) serves as model development and training data.
- Recent completed years (2022/23–2023/24) act as validation data for hyperparameter tuning and model selection.
- Prospective years (2024/25–2025/26) act as the final untouched holdout evaluating prospective predictive power under real temporal drift.

> **Epistemological Boundary**: Temporal splitting replicates the chronological progression of deployment, but it does **not** prove universal generalization across arbitrary future domains, abrupt macro disruptions, or unseen school districts.

---

## 4. Sequential / Rolling-Origin Evaluation Contract

The evaluation contract is **Sequential / Rolling-Origin**:
- For an enrollment record in academic year $t$, prediction occurs at the **End of Term 1** of year $t$.
- Historical features (e.g., prior GPA, historical absence rates, prior school metrics) may legitimately use finalized information from academic years $< t$.
- For example, a prediction made in Term 1 of 2025/2026 legitimately accesses finalized historical performance from 2024/2025 because the 2024/2025 academic year has completely finalized months before Term 1 of 2025/2026 commences.
- **Strict Prohibition**: No feature may incorporate any data from year $> t$ or from Term 2 of year $t$.

---

## 5. Student Overlap Across Temporal Partitions

Because students naturally progress through multiple grades across sequential academic years (e.g., Grade 9 through Grade 12), individual students appear across multiple temporal partitions:

- **Train Unique Students**: 167,167
- **Validation Unique Students**: 69,922
- **Test Unique Students**: 69,899
- **Train ∩ Validation Overlap**: 53,489 students
- **Train ∩ Test Overlap**: 38,157 students
- **Validation ∩ Test Overlap**: 53,499 students

### Why Student Overlap is NOT Data Leakage:
1. **Grain Integrity**: Each row represents a unique `(student_id, academic_year_id)` enrollment.
2. **Identifier Exclusion**: `student_id` is an excluded administrative key and is never used as a predictive feature.
3. **Cutoff Safety**: All dynamic features are strictly bounded at the End of Term 1 of the given academic year $t$.
4. **Natural Progression**: In production, schools routinely predict outcomes for students who were also enrolled in previous years. Retaining student progression reflects authentic operational dynamics.

---

## 6. Test Holdout Policy & Governance

The Test partition (2024/2025 and 2025/2026, 123,375 rows) is formally designated as the **Frozen Final Holdout**:
- **Status**: `FROZEN_UNTOUCHED_UNTIL_FINAL_MODEL_EVALUATION`
- **Hash Governance**: Recorded in `data/processed/splits/test_holdout_manifest.json`.
- **Phase 9 Boundary**: Phase 9 may inspect column schemas and data types of Test data to ensure compatibility, but must **NEVER** fit preprocessors, imputers, scalers, or encoders on Test.
- **Phase 10/11 Boundary**: All model selection, algorithm comparisons, hyperparameter tuning, and classification threshold selection must be conducted strictly on Train and Validation partitions.
- **Execution Rule**: Test split parquet files will be evaluated exactly once at final model audit.

---

## 7. Target Integrity and Class Imbalance Preservation

In strict accordance with Phase 8 policy, no sampling, synthetic rebalancing (SMOTE), undersampling, or threshold adjustments were performed:

### Regression Target (`target_final_gpa_score`):
- **Missing Values**: 0 across all splits
- **Permissible Range**: [0.0, 100.0]
- **Train Distribution**: Mean = 74.89, Std = 10.45, Min = 18.56, Median = 75.11, Max = 99.65
- **Validation Distribution**: Mean = 75.14, Std = 10.38, Min = 23.94, Median = 75.34, Max = 99.65

### Classification Target (`target_at_risk`):
- **Missing Values**: 0 across all splits
- **Allowed Values**: {0, 1}
- **Train**: 111,079 positives / 803,455 negatives (Prevalence = 12.1460%)
- **Validation**: 14,438 positives / 109,172 negatives (Prevalence = 11.6803%)

---

## 8. Cross-Target Isolation & Predictor Freezes

Strict target and metadata isolation is maintained:
- **Regression Splits**: Contain 105 approved regression predictors + 4 metadata keys (`enrollment_id`, `student_id`, `academic_year_id`, `school_id`) + `target_final_gpa_score`. Contains **NO** `target_at_risk`.
- **Classification Splits**: Contain 105 approved classification predictors + 4 metadata keys + `target_at_risk`. Contains **NO** `target_final_gpa_score`.
- **Predictor Lists**: Frozen at exactly 105 candidate features per task, matching the certified Phase 7 lists (`regression_approved_features.txt` and `classification_approved_features.txt`).

---

## 9. Upstream Invariance & Downstream Transitions

- **Phase 5.1 & Phase 6 Artifacts**: Unmodified. Hashes verified against `feature_store_manifest.json`.
- **Phase 9 (Preprocessing)**: Preprocessing transformers (imputation, scaling, one-hot encoding) must be fit **strictly on the Train split** (`train.parquet`) and applied out-of-sample to Validation and Test splits.
- **Phase 13 (Leave-One-School-Out Robustness)**: School-level spatial generalization will be evaluated as a secondary robustness analysis in Phase 13. All 20 schools are present across Train, Validation, and Test partitions in this primary temporal split.
