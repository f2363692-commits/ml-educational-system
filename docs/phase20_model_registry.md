# Phase 20: Machine-Readable Model Registry & Governance Contract

## 1. Registry Architecture
The Model Registry establishes cryptographic tracking, feature lineage, and operational specifications for all locked production pipelines.

### Registered Models:
1. **LGBM Regression Pipeline** (Phase 10): Predicts Term 2 Final GPA using 109 pre-encoding input features (116 transformed).
2. **Calibrated LGBM Classifier** (Phase 12): Predicts Student At-Risk status with Platt Sigmoid Calibration and Decision Threshold 0.1150 (optimizing F2-Score).

## 2. Integrity Verification
All joblib artifacts are hashed via SHA256 and verified during deployment startup.
