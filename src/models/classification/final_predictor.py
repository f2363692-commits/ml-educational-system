"""Phase 12: Final Calibrated Classification Predictor & Deployment Wrapper.

Bundles the frozen Phase 11 LightGBM base pipeline with the fitted Platt
calibrator and the locked Phase 12 decision threshold.
Provides unified `predict_proba(X)` and `predict(X)` interfaces.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models" / "classification"


class CalibratedAtRiskPredictor(BaseEstimator, ClassifierMixin):
    """Production wrapper bundling trained base pipeline, probability calibrator, and decision threshold."""

    __module__ = "src.models.classification.final_predictor"

    def __init__(
        self,
        base_pipeline: Any,
        calibrator: Any,
        threshold: float = 0.1150,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.base_pipeline = base_pipeline
        self.calibrator = calibrator
        self.threshold = float(threshold)
        self.metadata = metadata or {}
        self.classes_ = np.array([0, 1])

    def predict_raw_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Compute uncalibrated probabilities from base pipeline."""
        return self.base_pipeline.predict_proba(X)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Compute calibrated probabilities using fitted Platt scaling.

        Returns array of shape (N, 2) with columns [P(y=0), P(y=1)].
        """
        raw_proba = self.predict_raw_proba(X)
        p1_raw = raw_proba[:, 1]

        eps = 1e-12
        p1_clipped = np.clip(p1_raw, eps, 1.0 - eps)
        logit = np.log(p1_clipped / (1.0 - p1_clipped)).reshape(-1, 1)

        p1_cal = self.calibrator.predict_proba(logit)[:, 1]
        p0_cal = 1.0 - p1_cal
        return np.column_stack([p0_cal, p1_cal])

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict binary class labels using the LOCKED Phase 12 decision threshold."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)

    def save(self, filepath: Union[str, Path]):
        """Serialize the calibrated predictor wrapper."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)
        print(f"CalibratedAtRiskPredictor serialized to: {filepath}")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "CalibratedAtRiskPredictor":
        """Load a serialized predictor wrapper."""
        return joblib.load(filepath)


def build_and_save_final_pipeline() -> CalibratedAtRiskPredictor:
    """Load components, construct predictor wrapper, and serialize artifact."""
    base_pipeline_path = ARTIFACTS_DIR / "phase11_candidate_pipeline.joblib"
    calibrator_path = ARTIFACTS_DIR / "fitted_platt_calibrator.joblib"

    print(f"Loading base pipeline from: {base_pipeline_path}")
    base_pipeline = joblib.load(base_pipeline_path)

    print(f"Loading fitted calibrator from: {calibrator_path}")
    calib_data = joblib.load(calibrator_path)
    platt_model = calib_data["platt_model"]

    metadata = {
        "phase": "Phase 12 Calibration and Threshold Selection",
        "algorithm": "LGBMClassifier",
        "calibration_method": "sigmoid_platt_scaling",
        "calibration_cohort": "2022/2023",
        "threshold_selection_cohort": "2023/2024",
        "threshold_criterion": "MAX_F2",
        "threshold": 0.1150,
    }

    predictor = CalibratedAtRiskPredictor(
        base_pipeline=base_pipeline,
        calibrator=platt_model,
        threshold=0.1150,
        metadata=metadata,
    )

    final_pipeline_path = ARTIFACTS_DIR / "final_classification_pipeline.joblib"
    predictor.save(final_pipeline_path)
    return predictor


if __name__ == "__main__":
    from src.models.classification.final_predictor import build_and_save_final_pipeline as _build_save
    _build_save()
