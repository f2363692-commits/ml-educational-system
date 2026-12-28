# Comprehensive Production Model Cards

## 1. Final Regression Pipeline
- **Model Identifier:** `REG_LGBM_TERM1_V1`
- **Algorithm:** LightGBM Regressor (500 estimators, lr=0.03, num_leaves=63)
- **Primary Metrics (Holdout Test):** RMSE = 3.6321, MAE = 2.8643, R² = 0.8769
- **Artifact:** `artifacts/models/regression/final_regression_pipeline.joblib`
- **Intended Use:** Term 1 predictive benchmark for expected academic trajectory.

## 2. Calibrated Early Warning Classifier
- **Model Identifier:** `CLF_LGBM_AT_RISK_CALIBRATED_V1`
- **Algorithm:** LightGBM Classifier + Platt Sigmoid Scaling
- **Decision Threshold:** 0.1150 (Optimizing F2-Measure)
- **Primary Metrics (Holdout Test):** F2 = 0.5802, Recall = 78.33%, Precision = 28.47%, ROC-AUC = 0.8470
- **Artifacts:** `final_classification_pipeline.joblib`, `fitted_platt_calibrator.joblib`
- **Intended Use:** Screening students requiring academic support.
