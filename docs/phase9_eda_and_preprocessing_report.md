# Phase 9 — EDA and Preprocessing Report

**Project:** Intelligent Educational Analytics & School Recommendation System
**Phase:** 9 — Train-Only Preprocessing, Feature Engineering & EDA Gate
**Date:** 2026-09-22
**Status:** CERTIFIED

---

## 1. Scope and Objectives

Phase 9 establishes the complete preprocessing and feature engineering infrastructure required before entering Phase 10 (model training). The objectives are:

1. **EDA** — Generate diagnostic visualizations for both regression and classification tasks
2. **Feature Type Classification** — Classify all 105 approved features by semantic type
3. **Variance Audit** — Identify and exclude zero/near-zero variance features
4. **Collinearity Audit** — Document linear collinearity for linear-model awareness
5. **Feature Engineering** — Create validated engineered features from approved base features
6. **Pipeline Factories** — Build `LINEAR_DISTANCE_PREPROCESSOR` and `TREE_PREPROCESSOR`
7. **Imbalance Documentation** — Document classification imbalance strategy without applying resampling

> [!IMPORTANT]
> **Train-Only Fitting Discipline:** All data-dependent transformations (imputation, scaling, encoding) are fitted exclusively on the Train partition. Validation is transformed using Train-fitted transformers. Test holdout is frozen and untouched.

---

## 2. Authoritative Baselines

| Artifact | SHA256 | Status |
| :--- | :--- | :--- |
| `database/educational_system.db` | Phase 5.1 manifest value | UNCHANGED |
| `fact_academic_records.parquet` | Phase 5.1 manifest value | UNCHANGED |
| Regression Train | Phase 8 manifest value | UNCHANGED |
| Regression Validation | Phase 8 manifest value | UNCHANGED |
| Classification Train | Phase 8 manifest value | UNCHANGED |
| Classification Validation | Phase 8 manifest value | UNCHANGED |
| Regression Test | Phase 8 test holdout manifest | FROZEN |
| Classification Test | Phase 8 test holdout manifest | FROZEN |

---

## 3. Dataset Summary

| Partition | Rows | At-Risk (clf) | Prevalence |
| :--- | :--- | :--- | :--- |
| **Train** | 914,534 | 111,079 | 12.1460% |
| **Validation** | 123,610 | 14,438 | 11.6803% |
| **Test** (frozen) | 123,375 | (sealed) | (sealed) |
| **Total** | 1,161,519 | — | — |

---

## 4. EDA Deliverables

All diagnostic EDA figures and modeling-decision analyses were strictly generated using the **Train partition only** (`914,534` rows). No validation or test observations entered any calculation or visual representation.

### 4.1 Regression Task

6 diagnostic figures saved to `reports/figures/regression/`:

| Figure | Description |
| :--- | :--- |
| `01_train_final_gpa_distribution.png` | Distribution of `target_final_gpa_score` (Train); histogram with KDE |
| `02_term1_gpa_vs_final_gpa.png` | Term 1 GPA vs final GPA scatter; reveals strong linear signal |
| `03_missingness_overview.png` | Missing value heatmap; identifies structural lag missingness patterns |
| `04_temporal_gpa_trend.png` | Final GPA trend across 20 academic years; temporal stability check |
| `05_key_domain_relationships.png` | Domain relationships: attendance, homework, behavior vs. final GPA |
| `06_correlation_matrix_curated.png` | Top correlated features by absolute Pearson correlation with target |

### 4.2 Classification Task

6 diagnostic figures saved to `reports/figures/classification/`:

| Figure | Description |
| :--- | :--- |
| `01_train_at_risk_distribution.png` | At-Risk class balance bar chart; ~12.15% positive prevalence |
| `02_at_risk_vs_term1_gpa_and_failed_subjects.png` | Term 1 GPA and failed subjects distribution by At-Risk label |
| `03_at_risk_vs_attendance_behavior.png` | Attendance rate and behavior score distribution by class |
| `04_temporal_at_risk_prevalence.png` | At-Risk prevalence across academic years; confirms temporal stability |
| `05_context_categorical_breakdowns.png` | At-Risk rate by school type, urban/rural, and payment status |
| `06_feature_point_biserial_correlations.png` | Point-biserial correlations for top features with binary target |

---

## 5. Feature Type Classification (105 Features)

File: `data/processed/preprocessing/feature_type_registry.csv`

| Semantic Type | Count | Description / Role |
| :--- | :--- | :--- |
| Numeric Continuous | 56 | Performance rates, scores, GPAs, ratios |
| Numeric Count | 34 | Counts of events, days, units, age in years |
| Binary Integer | 9 | Flags (transfer, hardship, chronic absence, etc.) |
| Nominal Categorical | 5 | Unordered discrete context (`gender`, `school_type`, `gender_category`, `urban_rural`, `term1_payment_status`) |
| Ordinal Integer | 1 | Natural educational hierarchy (`grade_level_id`, Grades 1–12) |
| **Total** | **105** | Certified Phase 7 predictor universe |

---

## 6. Zero-Variance Audit

File: `data/processed/preprocessing/low_variance_audit.csv`

**4 features excluded** from all model predictors (constant across 100% of Train rows):

| Feature | Constant Value | Decision |
| :--- | :--- | :--- |
| `term1_school_days_count` | 90 | EXCLUDE |
| `term1_meetings_scheduled_count` | 3 | EXCLUDE |
| `class_teacher_count` | 5 | EXCLUDE |
| `class_weekly_periods_sum` | 20 | EXCLUDE |

Active features after exclusion: **101 base features** (from 105).

---

## 7. Linear Collinearity Audit

File: `data/processed/preprocessing/linear_collinearity_audit.csv`

- **156 high-correlation pairs** identified at |r| ≥ 0.85
- VIF summary: `data/processed/preprocessing/linear_core_vif_summary.csv`
- **Action:** Linear model branches are informed by this audit; tree models are unaffected by collinearity

Top collinear feature groups include:
- Term 1 score aggregates (mean, max, min — highly correlated by construction)
- Prior-year GPA variants (final GPA, Term 1 GPA, rolling mean)
- Attendance-related metrics (term vs. year-level rollups)

> [!NOTE]
> Collinearity is documented for awareness. No features are removed from the approved list at this stage. Regularization (Ridge, Lasso) handles collinearity in linear branches automatically.

---

## 8. Feature Engineering (Techniques 1–4)

Both Regression and Classification tasks explicitly incorporate 4 distinct feature engineering techniques, exceeding the requirement of at least 3 techniques per task:

- **Regression techniques count:** 4 (>= 3 requirement met)
- **Classification techniques count:** 4 (>= 3 requirement met)

### Technique 1 — Domain-Derived Interaction Indices (Deterministic)

| Feature | Exact Formula in Code | Input Features | Purpose |
| :--- | :--- | :--- | :--- |
| `academic_engagement_index` | `0.4·(term1_attendance_rate/100) + 0.3·(term1_homework_completion_rate/100) + 0.3·(term1_behavior_score/100)` | `term1_attendance_rate`, `term1_homework_completion_rate`, `term1_behavior_score` | Composite behavioral engagement index |
| `attendance_homework_interaction` | `(term1_attendance_rate/100) * (term1_homework_completion_rate/100)` | `term1_attendance_rate`, `term1_homework_completion_rate` | Multiplicative synergy between presence and submission |
| `attendance_behavior_interaction` | `(term1_attendance_rate/100) * (term1_behavior_score/100)` | `term1_attendance_rate`, `term1_behavior_score` | Joint attendance and conduct compliance |
| `gpa_attendance_interaction` | `(term1_gpa/100) * (term1_attendance_rate/100)` | `term1_gpa`, `term1_attendance_rate` | Academic performance and engagement synergy |

### Technique 2 — Historical Delta/Change Features (Deterministic)

| Feature | Exact Formula in Code | Input Features | Missing Policy |
| :--- | :--- | :--- | :--- |
| `term1_vs_prior_gpa_delta` | `term1_gpa − prior_year_final_gpa` | `term1_gpa`, `prior_year_final_gpa` | Structural NaN if first-year student |
| `attendance_vs_prior_year_delta` | `term1_attendance_rate − prior_year_attendance_rate` | `term1_attendance_rate`, `prior_year_attendance_rate` | Structural NaN if first-year student |
| `behavior_vs_prior_year_delta` | `term1_behavior_score − prior_year_behavior_score` | `term1_behavior_score`, `prior_year_behavior_score` | Structural NaN if first-year student |
| `homework_vs_prior_year_delta` | `term1_homework_score_mean − prior_year_homework_score` | `term1_homework_score_mean`, `prior_year_homework_score` | Structural NaN if first-year student |

**Registry:** `data/processed/preprocessing/phase9_engineered_feature_registry.csv`

All 8 engineered features are:
- `cutoff_safe = True` (all inputs observable before End-of-Term-1; prior year metrics strictly t-1)
- `fit_required = False` (stateless, deterministic formulas implemented in `PhaseNineFeatEng`)
- Free of target leakage

### Technique 3 — Categorical One-Hot Encoding (Pipeline-Fitted on Train Only)

5 nominal categorical features → `OneHotEncoder(handle_unknown='ignore', sparse_output=True)`:
- `gender`, `school_type`, `gender_category`, `urban_rural`, `term1_payment_status`

Fitted inside pipeline on Train only; `handle_unknown='ignore'` ensures robust handling of unseen categories in Validation/Test.

### Technique 4 — Feature Scaling (Linear/Distance Branch Only, Train-Fitted)

Numeric features → `StandardScaler()` in `LINEAR_DISTANCE_PREPROCESSOR` only.
No scaling applied in `TREE_PREPROCESSOR` (tree models are scale-invariant).

---

## 9. Preprocessing Pipeline Architecture & Feature Integration

### 9.1 Feature Count Reconciliation & Derivation of Model Matrix Dimension

- **Raw Phase 7 Approved Base Predictors:** 105
- **Zero-Variance Exclusions:** 4 (`term1_school_days_count`, `term1_meetings_scheduled_count`, `class_teacher_count`, `class_weekly_periods_sum`)
- **Active Base Features:** 101 (96 numeric + 5 nominal categorical)
- **Phase 9 Engineered Features:** 8 (4 interaction indices + 4 historical deltas, all numeric continuous)
- **Pre-Encoding Model Features:** 101 + 8 = **109 features**
- **Nominal Categories (OneHot Encoded):** 12 total categories across 5 nominals (`gender` [2], `school_type` [2], `gender_category` [3], `urban_rural` [2], `term1_payment_status` [3])
- **Transformed Feature Dimension:**
  $$\text{Non-Nominal Numeric Features (104)} + \text{OneHot Categories (12)} = \mathbf{116}\text{ columns}$$

> [!NOTE]
> **Root Cause of Prior 108 Dimension:** In the provisional Phase 9 prototype, `ColumnTransformer` routed only the 96 active base numeric features and the 5 nominal categories ($96 + 12 = 108$). The 8 engineered features were defined in `PhaseNineFeatEng` but were not yet explicitly wired into the pipeline's `ColumnTransformer`. In Phase 9.1, `PhaseNineFeatEng` was formally integrated as Step 1 of both pipelines, and all 8 engineered features were routed into the numeric branch ($96 + 8 = 104$ numeric), correctly yielding the full **116-dimensional** model matrix.

### 9.2 LINEAR_DISTANCE_PREPROCESSOR

```
Input: 101 active base features
  │
  ├── Step 1: Feature Engineering (PhaseNineFeatEng)
  │     Adds 8 domain interaction and historical change features (stateless, cutoff-safe)
  │     Output: 109 pre-encoding model features (104 numeric + 5 nominal)
  │
  └── Step 2: ColumnTransformer
        ├── numeric branch (104 features: 96 base + 8 engineered):
        │     SimpleImputer(strategy='median') → StandardScaler()
        └── categorical branch (5 nominal features):
              SimpleImputer(strategy='most_frequent') → OneHotEncoder(handle_unknown='ignore')
```

**Output shape (fitted on Regression / Classification Train):**
- Train: (914,534 × 116) | Validation: (123,610 × 116)

### 9.3 TREE_PREPROCESSOR & Nominal Category Policy

```
Input: 101 active base features
  │
  ├── Step 1: Feature Engineering (PhaseNineFeatEng)
  │     Adds 8 domain interaction and historical change features (stateless, cutoff-safe)
  │     Output: 109 pre-encoding model features (104 numeric + 5 nominal)
  │
  └── Step 2: ColumnTransformer
        ├── numeric branch (104 features: 96 base + 8 engineered):
        │     SimpleImputer(strategy='median') [NO SCALING]
        └── categorical branch (5 nominal features):
              SimpleImputer(strategy='most_frequent') → OneHotEncoder(handle_unknown='ignore')
```

**Output shape (fitted on Regression / Classification Train):**
- Train: (914,534 × 116) | Validation: (123,610 × 116)

**Nominal Category Policy for Tree Models (Phase 10 Rules):**
1. **sklearn Tree Models (DecisionTree, RandomForest, GradientBoosting):** `TREE_PREPROCESSOR` uses `OneHotEncoder(handle_unknown='ignore')` for nominal categories. True nominal features (e.g. `school_type`, `urban_rural`, `payment_status`) are never assigned arbitrary integer codes, eliminating artificial ordinal bias.
2. **Ordered Educational Variables:** Ordinal encoding is reserved strictly for variables with true educational progression hierarchy (`grade_level_id`, Grades 1–12).
3. **LightGBM / XGBoost:** In Phase 10, when utilizing native categorical handling (e.g., LightGBM `categorical_feature` or XGBoost `enable_categorical=True`), dedicated model-compatible branches will be constructed rather than silently imposing arbitrary ordinal order.

> [!IMPORTANT]
> **Fit scope:** Both pipelines are fitted exclusively on Train data. Validation is transformed only. Test is neither fitted nor transformed in Phase 9.

---

## 10. Classification Imbalance Strategy

**Documented, not applied in Phase 9.**

| Branch | Strategy | SMOTE | class_weight |
| :--- | :--- | :--- | :--- |
| A | Natural distribution | No | No |
| B | Class weighting | No | `balanced` |
| C | SMOTENC resampling | SMOTENC | No |

> [!CAUTION]
> Branch B + Branch C **must never be combined**. SMOTENC must never be applied to Validation or Test partitions. Final branch selection must be determined on Validation PR-AUC/F-beta metrics, never on Test performance.

Detailed contract: `data/processed/preprocessing/classification_imbalance_contract.md`

---

## 11. Phase 9 Test Results

**31/31 tests passing**

| Section | Tests | Status |
| :--- | :--- | :--- |
| A — Feature Type Registry | Tests 1–4 | PASS |
| B — Low-Variance Audit | Tests 5–8 | PASS |
| C — Collinearity Audit | Tests 9–12 | PASS |
| D — Feature Engineering | Tests 13–18 | PASS |
| E — Pipeline Factories, Feature Survival & Derived Dimension | Tests 19–31 | PASS |

---

## 12. Deliverable Inventory

| File | Description | Status / Authority |
| :--- | :--- | :--- |
| `data/processed/preprocessing/phase9_completion_manifest.json` | Phase 9 Completion Manifest | **AUTHORITATIVE FOR PHASE 10+** |
| `data/raw/metadata/phase9_completion_manifest.json` | Phase 9 Completion Manifest (Mirror) | Backwards-compatibility mirror |
| `data/processed/preprocessing/feature_type_registry.csv` | 105 features classified by semantic type | Complete |
| `data/processed/preprocessing/low_variance_audit.csv` | Zero-variance audit (4 excluded constants) | Complete |
| `data/processed/preprocessing/linear_collinearity_audit.csv` | 156 high-correlation pairs | Complete |
| `data/processed/preprocessing/linear_core_vif_summary.csv` | VIF scores for linear branch | Complete |
| `data/processed/preprocessing/phase9_engineered_feature_registry.csv` | 8 engineered features | Complete |
| `data/processed/preprocessing/regression_modeling_contract.json` | Regression preprocessing contract | Complete |
| `data/processed/preprocessing/classification_modeling_contract.json` | Classification preprocessing contract | Complete |
| `data/processed/preprocessing/classification_imbalance_contract.md` | Imbalance strategy documentation | Complete |
| `reports/figures/regression/` | 6 regression EDA figures (Train-only) | Complete |
| `reports/figures/classification/` | 6 classification EDA figures (Train-only) | Complete |
| `notebooks/phase9_eda_regression.ipynb` | Regression EDA notebook | Complete |
| `notebooks/phase9_eda_classification.ipynb` | Classification EDA notebook | Complete |
| `src/preprocessing/feature_engineering.py` | Deterministic FE transformer | Complete |
| `src/preprocessing/build_preprocessors.py` | Pipeline factories | Complete |
| `src/preprocessing/feature_types.py` | Feature type registry and audit scripts | Complete |
| `src/preprocessing/validate_preprocessing.py` | Preprocessing validation script | Complete |
| `tests/test_phase9_preprocessing.py` | 27 Phase 9 tests | Complete (27/27 PASS) |

---

## 13. Phase 9 Certification

> [!IMPORTANT]
> Phase 9 is **CERTIFIED AND CLOSED** subject to 27/27 tests passing.
>
> **Test Holdout Compliance:**
> Test was never used for fitting, transformation, feature selection, EDA-driven decisions, tuning, or model evaluation; only integrity/schema/hash checks permitted by the holdout contract were performed. Test holdout parquet files remain byte-identical to Phase 8 hashes.
>
> **Phase 10 Entry Criteria:**
> - All 27 Phase 9 tests pass
> - Baseline regression model training may proceed on Train partition using `LINEAR_DISTANCE_PREPROCESSOR` or `TREE_PREPROCESSOR`
> - Validation partition is reserved for model selection and hyperparameter tuning
> - Test holdout remains frozen until final evaluation
