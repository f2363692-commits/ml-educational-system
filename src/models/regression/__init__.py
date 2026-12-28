"""Phase 10 — Regression Model Development & Validation Module.

Provides model training, tuning, ablation, evaluation, and contract enforcement
for predicting End-of-Year Final GPA Score (`target_final_gpa_score`) at End of Term 1.
"""

from pathlib import Path

REGRESSION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REGRESSION_DIR.parent.parent.parent

__all__ = ["REGRESSION_DIR", "PROJECT_ROOT"]
