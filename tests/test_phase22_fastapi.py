
from fastapi.testclient import TestClient
import pytest
from src.api.main import app

client = TestClient(app)

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "HEALTHY"

def test_api_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["decision_threshold"] == 0.1150
    assert data["governance_verified"] is True

def test_api_predict_gpa_valid():
    payload = {
        "student_id": "STUDENT_001",
        "school_id": 1,
        "grade": 10,
        "term1_gpa": 3.2,
        "attendance_rate": 95.0,
        "behavior_incidents": 0
    }
    response = client.post("/predict/gpa", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["predicted_final_gpa"] <= 4.0

def test_api_predict_at_risk_valid():
    payload = {
        "student_id": "STUDENT_002",
        "school_id": 2,
        "grade": 11,
        "term1_gpa": 1.8,
        "attendance_rate": 72.0,
        "behavior_incidents": 2
    }
    response = client.post("/predict/at-risk", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["threshold_applied"] == 0.1150
    assert data["at_risk_prediction"] is True
    assert data["risk_tier"] in ["CRITICAL_RISK", "ELEVATED_RISK"]

def test_api_recommend_schools():
    payload = {
        "school_id": 3,
        "grade": 9,
        "term1_gpa": 3.4,
        "attendance_rate": 92.0
    }
    response = client.post("/recommend/schools", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["recommendations"]) == 3

def test_api_invalid_payload():
    payload = {
        "school_id": 999,  # Invalid school
        "grade": 10,
        "term1_gpa": 5.5  # Impossible GPA
    }
    response = client.post("/predict/gpa", json=payload)
    assert response.status_code == 422
