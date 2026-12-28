
import json
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def test_phase21_artifacts_exist():
    drift_dir = PROJECT_ROOT / "data" / "processed" / "drift"
    assert (drift_dir / "feature_drift_summary.csv").exists()
    assert (drift_dir / "classification_drift_summary.csv").exists()
    assert (drift_dir / "regression_drift_summary.csv").exists()
    assert (drift_dir / "drift_alerts.csv").exists()
    assert (drift_dir / "drift_monitoring_contract.json").exists()

def test_phase21_figures_count():
    figs_dir = PROJECT_ROOT / "reports" / "figures" / "phase21"
    figs = list(figs_dir.glob("*.png"))
    assert len(figs) >= 10, f"Expected at least 10 figures, found {len(figs)}"

def test_phase21_no_extreme_drift():
    feat_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "drift" / "feature_drift_summary.csv")
    assert "psi_val_vs_test" in feat_df.columns
    assert (feat_df["psi_val_vs_test"] < 0.25).all(), "No feature should exhibit severe drift (PSI > 0.25)"
