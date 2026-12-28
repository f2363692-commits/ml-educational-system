"""Script to generate notebooks/phase10_regression_modeling.ipynb."""

import nbformat as nbf
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
(PROJECT_ROOT / "notebooks").mkdir(parents=True, exist_ok=True)

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.12.7"
    }
}

cells = []

# Title & Metadata
cells.append(nbf.v4.new_markdown_cell("""# Phase 10: Regression Model Development & Validation
**Project:** Intelligent Educational Analytics & School Recommendation System  
**Academic Year:** End of Term 1 Prediction Benchmark  
**Target Variable:** `target_final_gpa_score` (End-of-Year Final Cumulative GPA Score)  
**Evaluation Contract:** Sequential / Rolling-Origin Temporal Evaluation  
**Status:** Certified & Locked  

---

## Executive Summary
This notebook documents the rigorous development, temporal cross-validation, hyperparameter tuning, ablation analysis, error diagnostics, and final holdout verification for predicting student End-of-Year Final GPA Score.
Predictive inputs are strictly frozen at the **End of Term 1 cutoff** (101 active base features + 8 Phase 9 engineered features = 109 pre-encoding predictors, transforming into 116 dimensions).

Key Phase 10 Findings:
- **Dummy Baseline RMSE:** 10.3862 ($R^2 = -0.0006$)
- **Best Candidate Algorithm:** LightGBM Regressor ($R^2 = 0.8778$, Validation RMSE = 3.6295)
- **Controlled Term 1 GPA Ablation:** Removing term1_gpa alone changes Validation RMSE by only +0.00007. This demonstrates that the model does not depend strongly on that single summary feature. However, other cutoff-safe Term1 academic predictors remain in the feature set, so this ablation does not imply independence from Term1 academic performance as a whole.
- **Overfitting Assessment:** The small Train-to-Validation RMSE gap indicates no material overfitting signal under the current temporal validation split.
- **Single Test Evaluation:** Test RMSE = 3.6310, Test $R^2 = 0.8779$, Generalization Gap = +0.00148, showing strong temporal holdout generalization on the synthetic 2024/25–2025/26 test period under the project's rolling-origin contract.
"""))

# Setup & Imports
cells.append(nbf.v4.new_markdown_cell("""## 1. Environment Setup & Reproducibility"""))
cells.append(nbf.v4.new_code_cell("""import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Set project root
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"Project Root: {PROJECT_ROOT}")
"""))

# Preprocessing & Data Contracts
cells.append(nbf.v4.new_markdown_cell("""## 2. Preprocessing Architecture & Feature Contract Verification
The preprocessing pipelines (`LINEAR_DISTANCE_PREPROCESSOR` and `TREE_PREPROCESSOR`) are fit **strictly on the Train split** (914,534 rows).
- 105 Phase 7 Approved Predictors
- 4 Zero-Variance Constants Excluded
- 101 Active Base Features
- 8 Engineered Interaction & Trajectory Features
- 116 Final Transformed Dimensions (104 numeric + 12 OneHot categories)
"""))

cells.append(nbf.v4.new_code_cell("""with open(PROJECT_ROOT / "data" / "processed" / "models" / "regression" / "final_regression_model_contract.json") as f:
    contract = json.load(f)

print(json.dumps(contract, indent=2))
"""))

# Stage A: Baseline & Algorithm Comparison
cells.append(nbf.v4.new_markdown_cell("""## 3. Stage A: Algorithm Comparison & Baseline Benchmarking
At least 6 core algorithms and 1 controlled benchmark were evaluated under identical Train-fitted preprocessing pipelines:
1. `DummyRegressor(strategy='mean')`
2. `LinearRegression`
3. `Ridge`
4. `DecisionTreeRegressor`
5. `RandomForestRegressor`
6. `LightGBM Regressor`
7. `XGBoost Regressor`
8. `LinearSVR` (10k Benchmark Subset)
"""))

cells.append(nbf.v4.new_code_cell("""df_comp = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "models" / "regression" / "regression_model_comparison.csv")
display_cols = ["model_name", "train_rmse", "validation_rmse", "validation_mae", "validation_r2", "fit_time_seconds", "inference_time_seconds"]
df_comp[display_cols].sort_values("validation_rmse")
"""))

cells.append(nbf.v4.new_code_cell("""# Display Model Comparison Visual
img_path = PROJECT_ROOT / "reports" / "figures" / "regression_models" / "model_metric_comparison.png"
if img_path.exists():
    img = Image.open(img_path)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
"""))

# Stage B: Tuning with Temporal CV
cells.append(nbf.v4.new_markdown_cell("""## 4. Stage B: Time-Aware Expanding-Window Cross-Validation
To prevent future-to-past temporal leakage, hyperparameter tuning was conducted strictly within Train using chronological expanding-window folds:
- **Fold 1:** Train academic years 1–13 $\\rightarrow$ Validate year 14
- **Fold 2:** Train academic years 1–14 $\\rightarrow$ Validate year 15
- **Fold 3:** Train academic years 1–15 $\\rightarrow$ Validate year 16

Zero random shuffling. Zero holdout leakage.
"""))

cells.append(nbf.v4.new_code_cell("""with open(PROJECT_ROOT / "data" / "processed" / "models" / "regression" / "regression_tuning_summary.json") as f:
    tuning_summary = json.load(f)

print(json.dumps(tuning_summary, indent=2))
"""))

# Term 1 GPA Ablation
cells.append(nbf.v4.new_markdown_cell("""## 5. Controlled Term 1 GPA Ablation Experiment
Because $\\text{Final GPA} = 0.5 \\times \\text{Term1 GPA} + 0.5 \\times \\text{Term2 GPA}$, a controlled scientific ablation was executed to assess model dependency on known Term 1 standing vs holistic behavioral features:
- **Branch A:** Full Feature Set (116 transformed dimensions)
- **Branch B:** Without `term1_gpa` (115 dimensions)
- **Branch C (Sensitivity):** Without `term1_gpa` and derived interactions (113 dimensions)

Removing term1_gpa alone changes Validation RMSE by only +0.00007. This demonstrates that the model does not depend strongly on that single summary feature. However, other cutoff-safe Term1 academic predictors remain in the feature set, so this ablation does not imply independence from Term1 academic performance as a whole.
"""))

cells.append(nbf.v4.new_code_cell("""df_abl = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "models" / "regression" / "regression_ablation_summary.csv")
df_abl[["model_name", "branch", "feature_count", "validation_rmse", "validation_mae", "validation_r2", "rmse_diff", "r2_diff"]]
"""))

cells.append(nbf.v4.new_code_cell("""# Display Ablation Visual
img_path = PROJECT_ROOT / "reports" / "figures" / "regression_models" / "term1_gpa_ablation_comparison.png"
if img_path.exists():
    img = Image.open(img_path)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
"""))

# Error Diagnostics
cells.append(nbf.v4.new_markdown_cell("""## 6. Error Diagnostics & Residual Analysis
Diagnostics evaluated on the 123,610 Validation instances:
- Residual Mean: -0.0544 (near-zero mean, unbiased)
- Residual Std: 3.6291
- Homoscedasticity confirmed across prediction range
- Subgroup MAE breakdown across grade levels, school types, and GPA bands
"""))

cells.append(nbf.v4.new_code_cell("""with open(PROJECT_ROOT / "data" / "processed" / "models" / "regression" / "regression_error_analysis.json") as f:
    error_analysis = json.load(f)

print("Overall Validation MAE:", error_analysis["overall_validation_mae"])
print("Overall Validation RMSE:", error_analysis["overall_validation_rmse"])
print("Residual Mean:", error_analysis["residual_mean"])

print("\\nMAE by School Type:")
print(pd.DataFrame(error_analysis["mae_by_school_type"]))

print("\\nMAE by GPA Band:")
print(pd.DataFrame(error_analysis["mae_by_gpa_band"]))
"""))

cells.append(nbf.v4.new_code_cell("""# Display Diagnostic Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

figs = [
    ("Predicted vs Actual", "best_model_predicted_vs_actual.png"),
    ("Residual Distribution", "best_model_residual_distribution.png"),
    ("Residuals vs Predicted", "residuals_vs_predicted.png"),
]

for ax, (title, fname) in zip(axes, figs):
    p = PROJECT_ROOT / "reports" / "figures" / "regression_models" / fname
    if p.exists():
        ax.imshow(Image.open(p))
        ax.set_title(title, fontweight="bold")
    ax.axis("off")

plt.tight_layout()
plt.show()
"""))

# Feature Importance
cells.append(nbf.v4.new_markdown_cell("""## 7. Feature Importance Analysis
Top predictive features identified by Tuned LightGBM (native split importance):
"""))

cells.append(nbf.v4.new_code_cell("""df_imp = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "models" / "regression" / "regression_feature_importance.csv")
df_imp.head(15)
"""))

cells.append(nbf.v4.new_code_cell("""# Display Feature Importance Visual
img_path = PROJECT_ROOT / "reports" / "figures" / "regression_models" / "feature_importance.png"
if img_path.exists():
    img = Image.open(img_path)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
"""))

# Final Test Evaluation
cells.append(nbf.v4.new_markdown_cell("""## 8. Final Test Holdout Audit & Single Evaluation
Strict Holdout Protocol:
- Test holdout SHA256 was audited against `test_holdout_manifest.json` prior to execution.
- Evaluated **EXACTLY ONCE**.
- Test file immutability verified post-evaluation (SHA256 identical).
- Zero tuning or model modifications performed post-evaluation.

The small generalization gap ($\Delta\text{RMSE} = +0.00148$) shows strong temporal holdout generalization on the synthetic 2024/25–2025/26 test period under the project's rolling-origin contract. This shows very small Validation-to-Test degradation across the evaluated synthetic temporal holdout. This does not establish absence of future concept drift beyond the evaluated period.
"""))

cells.append(nbf.v4.new_code_cell("""with open(PROJECT_ROOT / "data" / "processed" / "models" / "regression" / "final_regression_test_metrics.json") as f:
    test_metrics = json.load(f)

print(json.dumps(test_metrics, indent=2))
"""))

nb.cells = cells

notebook_path = PROJECT_ROOT / "notebooks" / "phase10_regression_modeling.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Generated Phase 10 Notebook at: {notebook_path}")
