"""Phase 11 — Classification Model Development & Validation Module.

Provides model training, tuning, imbalance experimentation, evaluation,
and candidate model selection for predicting student risk status (`target_at_risk`)
at End of Term 1.
"""

from pathlib import Path

CLASSIFICATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CLASSIFICATION_DIR.parent.parent.parent

__all__ = ["CLASSIFICATION_DIR", "PROJECT_ROOT"]
