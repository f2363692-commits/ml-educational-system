# PHASE 10 — REGRESSION MODEL DEVELOPMENT & VALIDATION REPORT

**Project:** Intelligent Educational Analytics & School Recommendation System  
**Academic Target:** `target_final_gpa_score` (End-of-Year Final Cumulative GPA Score)  
**Prediction Cutoff Moment:** End of Term 1  
**Evaluation Contract:** Sequential / Rolling-Origin Temporal Evaluation  
**Status:** **CERTIFIED AND CLOSED**  

---

## 1. Executive Summary & Core Results

Phase 10 implemented disciplined, multi-algorithm regression model development, hyperparameter tuning via temporal cross-validation, controlled ablation experimentation, comprehensive error analysis, and strict single-evaluation holdout testing.

The model contract uses the frozen Phase 9 feature set:
- **105 Phase 7 Approved Features**
- **4 Zero-Variance Exclusions** (`term1_school_days_count`, `term1_meetings_scheduled_count`, `class_teacher_count`, `class_weekly_periods_sum`)
- **101 Active Base Features**
- **8 Scientifically Defensible Engineered Features**
- **109 Pre-Encoding Inputs**
- **116 Final Transformed Dimensions** (via `LINEAR_DISTANCE_PREPROCESSOR` or `TREE_PREPROCESSOR`)

### Key Results Summary Table

| Model Name | Preprocessor | Hyperparameters / Notes | Train RMSE | Val MSE | Val RMSE | Val MAE | Val $R^2$ | Fit Time (s) | Val Inf Time (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DummyRegressor** | Mean baseline | `strategy='mean'` | 10.4462 | 107.8730 | 10.3862 | 8.3383 | -0.0006 | 0.00 | 0.000 |
| **Linear Regression** | LINEAR_DISTANCE | OLS scaled features | 3.6606 | 13.3072 | 3.6479 | 2.8784 | 0.8766 | 3.02 | 0.026 |
| **Ridge Regression** | LINEAR_DISTANCE | `alpha=1.0` | 3.6606 | 13.3073 | 3.6479 | 2.8784 | 0.8766 | 0.61 | 0.029 |
| **Decision Tree** | TREE_PREPROCESSOR | `max_depth=12, min_leaf=50` | 3.6178 | 13.8761 | 3.7251 | 2.9384 | 0.8713 | 46.03 | 0.038 |
| **Random Forest** | TREE_PREPROCESSOR | `n_est=100, max_depth=12, max_feat=0.5` | 3.5768 | 13.3559 | 3.6546 | 2.8817 | 0.8761 | 275.85 | 0.217 |
| **XGBoost Regressor** | TREE_PREPROCESSOR | `n_est=300, lr=0.05, max_depth=6, hist` | 3.6072 | 13.1882 | 3.6316 | 2.8620 | 0.8777 | 23.81 | 0.096 |
| **LightGBM Regressor** | TREE_PREPROCESSOR | `n_est=300, lr=0.05, num_leaves=31` | 3.6215 | 13.1845 | 3.6310 | 2.8614 | 0.8777 | 20.62 | 0.317 |
| **LinearSVR (Benchmark)** | LINEAR_DISTANCE | 10k Train sample benchmark | 3.6455 | 13.4842 | 3.6721 | 2.9030 | 0.8749 | 0.41 | 0.021 |
| **Tuned Ridge** | LINEAR_DISTANCE | `alpha=50.0` (CV RMSE=3.6467) | 3.6606 | 13.3076 | 3.6480 | 2.8784 | 0.8766 | 0.64 | 0.021 |
| **Tuned LightGBM (Selected)** | **TREE_PREPROCESSOR** | `n_est=500, lr=0.03, leaves=63, col=0.85` | **3.6000** | **13.1731** | **3.6295** | **2.8602** | **0.8778** | **36.52** | **0.459** |

---

## 2. Stage B: Controlled Temporal Cross-Validation

Hyperparameter tuning was conducted strictly within the Train partition (academic years 1 through 16) using chronological expanding-window folds:
- **Fold 1:** Train academic years 1–13 (728,847 rows) $\rightarrow$ Validate academic year 14 (62,002 rows)
- **Fold 2:** Train academic years 1–14 (790,849 rows) $\rightarrow$ Validate academic year 15 (61,908 rows)
- **Fold 3:** Train academic years 1–15 (852,757 rows) $\rightarrow$ Validate academic year 16 (61,777 rows)

### Tuning Observations:
- **Ridge Regression:** Tuning $\alpha \in [0.1, 1.0, 10.0, 50.0, 100.0]$ yielded minimal variation (CV RMSE $\approx 3.6467$), showing extreme stability. Optimal $\alpha = 50.0$.
- **LightGBM Regressor:** Modest shrinkage in learning rate (`0.03`) with increased trees (`500`) and conservative feature subsampling (`colsample_bytree=0.85`) reduced CV RMSE from 3.6298 to 3.6290, and Validation RMSE to **3.62947** ($R^2 = 0.87781$).

---

## 3. Controlled Term 1 GPA Ablation Analysis

Because $\text{Final GPA} = 0.5 \times \text{Term1 GPA} + 0.5 \times \text{Term2 GPA}$, a scientific ablation was conducted to demonstrate model resilience:

| Model Name | Branch | Transformed Features | Val RMSE | Val MAE | Val $R^2$ | $\Delta$RMSE vs Full | $\Delta R^2$ vs Full |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuned LightGBM** | **Branch A: Full Feature Set** | 116 | **3.62947** | **2.86024** | **0.87781** | **0.00000** | **0.00000** |
| Tuned LightGBM | Branch B: Without `term1_gpa` | 115 | 3.62954 | 2.86020 | 0.87781 | +0.00007 | 0.00000 |
| Tuned LightGBM | Branch C: Without `term1_gpa` & derived | 113 | 3.63151 | 2.86184 | 0.87768 | +0.00204 | -0.00013 |
| **Tuned Ridge** | **Branch A: Full Feature Set** | 116 | **3.64796** | **2.87841** | **0.87657** | **0.00000** | **0.00000** |
| Tuned Ridge | Branch B: Without `term1_gpa` | 115 | 3.64804 | 2.87846 | 0.87656 | +0.00008 | -0.00001 |
| Tuned Ridge | Branch C: Without `term1_gpa` & derived | 113 | 3.64872 | 2.87904 | 0.87652 | +0.00076 | -0.00005 |

### Scientific Conclusion:
Removing term1_gpa alone changes Validation RMSE by only +0.00007.
This demonstrates that the model does not depend strongly on that single
summary feature. However, other cutoff-safe Term1 academic predictors remain
in the feature set, so this ablation does not imply independence from Term1
academic performance as a whole.

---

## 4. Subgroup Error Diagnostics

Detailed analysis across 123,610 Validation instances:
- **Residual Mean:** $-0.05437$ (near-zero, unbiased estimator)
- **Residual Standard Deviation:** $3.62906$

### Performance by Subgroups:
1. **Grade Level (Grades 1–12):**
   - MAE ranges between $2.7831$ (Grade 11) and $2.9307$ (Grade 1). Highly consistent across the entire student lifespan.
2. **School Type:**
   - **Private Schools:** MAE = $2.8528$ ($N = 30,335$)
   - **Public Schools:** MAE = $2.8626$ ($N = 93,275$)
   - Difference is $< 0.01$ GPA points, demonstrating uniform model calibration across school environments.
3. **GPA Performance Bands:**
   - Excellent ($90 - 100$): MAE = $2.5441$
   - Good ($80 - 89$): MAE = $2.7634$
   - Competent ($70 - 79$): MAE = $2.7350$
   - Marginal ($60 - 69$): MAE = $3.0098$
   - At-Risk / Failing ($< 60$): MAE = $3.6484$
   - Prediction accuracy is highest among regular and high-achieving bands; variance increases slightly for students in volatile academic recovery scenarios.

---

## 5. Model Selection & Formal Contract Lock

The **Tuned LightGBM Regressor** was selected based on:
1. Lowest Validation RMSE ($3.62947$) and MAE ($2.86024$).
2. Highest Validation $R^2$ ($0.87781$).
3. Minimal generalization gap ($\text{Val RMSE} - \text{Train RMSE} = 0.02944$). The small Train-to-Validation RMSE gap indicates no material overfitting signal under the current temporal validation split.
4. Highly efficient inference ($0.459\text{s}$ for 123,610 records).

### Locked Contract Details:
- **Contract Path:** `data/processed/models/regression/final_regression_model_contract.json`
- **Serialized Artifact:** `artifacts/models/regression/final_regression_pipeline.joblib`
- **Pipeline Checksum (SHA256):** `55bff717bbe67ac99f1cda318fe85e1f94c37bbcb4fe04fa577b262b98f64a79`

---

## 6. Single Test Holdout Evaluation & Audit

In accordance with Section 20 and 21:
- **Holdout Manifest Verification:** Pre-evaluation SHA256 was matched against `data/processed/splits/test_holdout_manifest.json`:
  - `87f278ba7e84d556d98d9dd9f718b31b5dd0cd7a8762f2e63c45b994e7e1afde` (**MATCH**)
- **Evaluation Count:** **EXACTLY ONCE** (`test_evaluation_count = 1`).
- **Post-Evaluation Verification:** SHA256 re-verified as byte-identical. The test dataset remains pristine and unaltered.

### Final Holdout Metrics (Academic Years 2024/25 & 2025/26):
- **Test Rows:** 123,375
- **Test MSE:** $13.18381$
- **Test RMSE:** $3.63095$
- **Test MAE:** $2.86041$
- **Test $R^2$:** $0.87785$
- **Validation $\rightarrow$ Test Generalization Gap:**
  - $\Delta\text{RMSE} = \text{Test RMSE} - \text{Val RMSE} = 3.63095 - 3.62947 = \mathbf{+0.00148}$
  - $\Delta R^2 = \text{Test } R^2 - \text{Val } R^2 = 0.87785 - 0.87781 = \mathbf{+0.00004}$

The small generalization gap ($\Delta\text{RMSE} = +0.00148$) showing strong temporal holdout generalization on the synthetic 2024/25–2025/26 test period under the project's rolling-origin contract. This is showing very small Validation-to-Test degradation across the evaluated synthetic temporal holdout. This does not establish absence of future concept drift beyond the evaluated period.

---

## 7. Phase 10 Verification Suite

- **Phase 10 Tests:** `24/24 PASS` (`tests/test_phase10_regression.py`)
- **Cumulative Repository Tests:** `217/217 PASS` across all project phases.
- **Zero test holdout contamination or data modification.**
