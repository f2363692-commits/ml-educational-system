"""Script to generate notebooks/phase11_classification_modeling.ipynb."""

import json
from pathlib import Path
import nbformat as nbf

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
cells.append(nbf.v4.new_markdown_cell("""# Phase 11: Classification Model Development & Validation
**Project:** Intelligent Educational Analytics & School Recommendation System  
**Academic Target:** `target_at_risk` (Binary Classification: 0 = Not At Risk, 1 = At Risk)  
**Prediction Cutoff Moment:** End of Term 1  
**Evaluation Contract:** Sequential / Rolling-Origin Temporal Evaluation  
**Status:** Certified & Locked as `CANDIDATE_FOR_PHASE12_CALIBRATION_AND_THRESHOLDING`  

---

## Executive Summary
This notebook documents the disciplined development, temporal cross-validation, class imbalance strategy comparison, subgroup error diagnostics, and candidate model selection for student risk status classification at the End of Term 1.

Predictive inputs are strictly frozen using the Phase 9 feature contract:
- 101 active base features + 8 Phase 9 engineered features = 109 pre-encoding model inputs
- 116 final transformed dimensions via `LINEAR_DISTANCE_PREPROCESSOR` or `TREE_PREPROCESSOR`

Key Phase 11 Findings:
- **Baseline Prevalence:** ~11.68% positive risk prevalence on Validation.
- **Top Ranking Model:** Tuned LightGBM Classifier (PR-AUC = 0.5251, ROC-AUC = 0.8506).
- **Imbalance Strategies:** Comparing Original Distribution, Class Weighting, and Resampling demonstrates that ROC-AUC and PR-AUC remain stable across strategies (~0.8504 and ~0.5245), proving that probability ranking is robust.
- **Strict Holdout Firewall:** The classification Test holdout was evaluated **0 times** (`test_prediction_count = 0`). Final probability calibration and cost-sensitive threshold optimization are deferred to Phase 12.
"""))

# Setup
cells.append(nbf.v4.new_markdown_cell("""## 1. Environment Setup & Governance Verification"""))
cells.append(nbf.v4.new_code_cell("""import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print(f"Project Root: {PROJECT_ROOT}")
"""))

# Feature Contract
cells.append(nbf.v4.new_markdown_cell("""## 2. Frozen Feature Contract & Candidate Contract
The feature contract preserves the 109 pre-encoding predictors and 116 transformed dimensions.
"""))
cells.append(nbf.v4.new_code_cell("""with open(PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "phase11_candidate_model_contract.json") as f:
    contract = json.load(f)

print(json.dumps(contract, indent=2))
"""))

# Class Imbalance
cells.append(nbf.v4.new_markdown_cell("""## 3. Class Imbalance Distribution
Student risk status exhibits natural negative skew (11.68% minority prevalence on Validation).
"""))
cells.append(nbf.v4.new_code_cell("""img_path = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "01_class_distribution_imbalance.png"
if img_path.exists():
    img = Image.open(img_path)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
"""))

# Model Comparison
cells.append(nbf.v4.new_markdown_cell("""## 4. Stage A: Multi-Algorithm Model Comparison (Default Threshold = 0.50)
At least 7 algorithms plus baselines and benchmark evaluated on Validation at default 0.50 threshold:
"""))
cells.append(nbf.v4.new_code_cell("""df_comp = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "classification_model_comparison.csv")
cols_to_show = ["model_name", "imbalance_strategy", "validation_accuracy", "validation_precision", "validation_recall", "validation_f1", "validation_roc_auc", "validation_pr_auc", "fit_time_seconds"]
df_comp[cols_to_show].sort_values("validation_pr_auc", ascending=False)
"""))

cells.append(nbf.v4.new_code_cell("""# Display Grouped Metrics Comparison
img_path = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "02_all_models_metrics_grouped.png"
if img_path.exists():
    img = Image.open(img_path)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
"""))

# ROC-AUC & PR-AUC
cells.append(nbf.v4.new_markdown_cell("""## 5. ROC-AUC and PR-AUC Comparison
PR-AUC (Precision-Recall Area) serves as the primary metric for minority risk detection (~11.7% prevalence).
"""))
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(18, 7))
p1 = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "03_all_models_roc_auc_comparison.png"
p2 = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "04_all_models_pr_auc_comparison.png"
if p1.exists() and p2.exists():
    axes[0].imshow(Image.open(p1))
    axes[0].axis("off")
    axes[1].imshow(Image.open(p2))
    axes[1].axis("off")
plt.tight_layout()
plt.show()
"""))

# Controlled Imbalance Experiments
cells.append(nbf.v4.new_markdown_cell("""## 6. Controlled Class Imbalance Strategy Comparison
Comparison of Original Distribution vs Class Weighting vs Resampling (RandomUnderSampler on Train only).
"""))
cells.append(nbf.v4.new_code_cell("""df_imb = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "presentation" / "imbalance_strategy_presentation.csv")
df_imb
"""))

cells.append(nbf.v4.new_code_cell("""# Display Imbalance Strategy Trade-off Plot
img_path = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "10_imbalance_strategy_tradeoff.png"
if img_path.exists():
    img = Image.open(img_path)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
"""))

# Confusion Matrix & Error Analysis
cells.append(nbf.v4.new_markdown_cell("""## 7. Confusion Matrix & False Negative Diagnostics at Default Threshold
Evaluation of False Negatives (uncaught risk) vs False Positives (false alarms) at threshold 0.50.
"""))
cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(16, 7))
p1 = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "07_confusion_matrix_candidate_default.png"
p2 = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "08_false_negative_comparison.png"
if p1.exists() and p2.exists():
    axes[0].imshow(Image.open(p1))
    axes[0].axis("off")
    axes[1].imshow(Image.open(p2))
    axes[1].axis("off")
plt.tight_layout()
plt.show()
"""))

# Feature Importance
cells.append(nbf.v4.new_markdown_cell("""## 8. Feature Importance Analysis
Top predictive factors identifying student risk status from Tuned LightGBM:
"""))
cells.append(nbf.v4.new_code_cell("""df_feat = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "classification_feature_importance.csv")
df_feat.head(15)
"""))

cells.append(nbf.v4.new_code_cell("""img_path = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "12_feature_importance_top20.png"
if img_path.exists():
    img = Image.open(img_path)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
"""))

# Subgroup Error Analysis
cells.append(nbf.v4.new_markdown_cell("""## 9. Subgroup Error Diagnostics
False Negative and False Positive rates analyzed across grade levels, school types, and GPA bands.
"""))
cells.append(nbf.v4.new_code_cell("""df_seg = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "presentation" / "segment_error_presentation.csv")
df_seg[df_seg["segment_variable"].isin(["gpa_band", "school_type", "attendance_band"])]
"""))

# Candidate Selection for Phase 12
cells.append(nbf.v4.new_markdown_cell("""## 10. Candidate Model Selection for Phase 12
Tuned LightGBM is locked as the authoritative candidate for Phase 12 probability calibration and cost-sensitive thresholding.
"""))
cells.append(nbf.v4.new_code_cell("""img_path = PROJECT_ROOT / "reports" / "figures" / "classification_models" / "presentation" / "14_candidate_model_summary_visual.png"
if img_path.exists():
    img = Image.open(img_path)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
"""))

# Test Holdout Firewall
cells.append(nbf.v4.new_markdown_cell("""## 11. Test Holdout Firewall Audit (0 Evaluations)
In accordance with governance rules, classification Test holdout was evaluated **EXACTLY 0 TIMES** in Phase 11.
"""))
cells.append(nbf.v4.new_code_cell("""with open(PROJECT_ROOT / "data" / "processed" / "models" / "classification" / "phase11_validation_metrics.json") as f:
    val_metrics = json.load(f)

print(f"Test Prediction Count: {val_metrics['test_prediction_count']}")
print(f"Test Metric Count:     {val_metrics['test_metric_count']}")
print(f"Phase 12 Readiness:    {val_metrics['phase12_readiness']}")
"""))

nb.cells = cells

notebook_path = PROJECT_ROOT / "notebooks" / "phase11_classification_modeling.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Generated Phase 11 Notebook at: {notebook_path}")
