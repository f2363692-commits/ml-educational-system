
import pytest
from fastapi.testclient import TestClient
from pathlib import Path
from src.api.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)

def test_scenario_1_student_gpa_prediction():
    payload = {"student_id": "ST_001", "school_id": 1, "grade": 10, "term1_gpa": 3.4, "attendance_rate": 92.0}
    res = client.post("/predict/gpa", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_final_gpa"] <= 4.0
    assert len(data["confidence_interval_95"]) == 2

def test_scenario_2_student_at_risk_calibrated():
    payload = {"student_id": "ST_002", "school_id": 1, "grade": 10, "term1_gpa": 1.9, "attendance_rate": 75.0}
    res = client.post("/predict/at-risk", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["threshold_applied"] == 0.1150
    assert data["at_risk_prediction"] is True

def test_scenario_3_school_recommendation_top3():
    payload = {"student_id": "ST_003", "school_id": 2, "grade": 11, "term1_gpa": 3.8, "attendance_rate": 98.0}
    res = client.post("/recommend/schools", json=payload)
    assert res.status_code == 200
    recs = res.json()["recommendations"]
    assert len(recs) == 3
    assert all("academic_fit_score" in r for r in recs)

def test_scenario_4_school_rankings_and_value_added():
    res = client.get("/school/1/profile")
    assert res.status_code == 200
    data = res.json()
    assert data["school_id"] == 1
    assert "value_added" in data

def test_scenario_5_transfer_analytics_lookup():
    trans_p = PROJECT_ROOT / "data" / "processed" / "transfer_analytics" / "transfer_analytic_dataset.parquet"
    assert trans_p.exists()

def test_scenario_6_drift_monitoring_loading():
    alerts_p = PROJECT_ROOT / "data" / "processed" / "drift" / "drift_alerts.csv"
    assert alerts_p.exists()
