
import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from src.api.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)

def test_phase24_api_model_integration():
    # Verify API queries locked model cards and returns consistent metadata
    reg_card_p = PROJECT_ROOT / "data" / "processed" / "model_registry" / "regression_model_card.json"
    assert reg_card_p.exists()
    with open(reg_card_p, "r") as f:
        reg_card = json.load(f)
    
    resp = client.get("/model-info")
    assert resp.status_code == 200
    info = resp.json()
    assert info["decision_threshold"] == 0.1150
    assert info["regression_model"]["algorithm"] == "LGBMRegressor"

def test_phase24_recommendation_and_rankings_integration():
    resp_rank = client.get("/school-rankings")
    assert resp_rank.status_code == 200
    ranks = resp_rank.json()["top_ranked_schools"]
    assert len(ranks) >= 3

    payload = {"school_id": 1, "grade": 10, "term1_gpa": 3.5, "attendance_rate": 95.0}
    resp_rec = client.post("/recommend/schools", json=payload)
    assert resp_rec.status_code == 200
    recs = resp_rec.json()["recommendations"]
    assert len(recs) == 3

def test_phase24_drift_monitoring_integration():
    drift_p = PROJECT_ROOT / "data" / "processed" / "drift" / "drift_monitoring_contract.json"
    assert drift_p.exists()
    with open(drift_p, "r") as f:
        contract = json.load(f)
    assert contract["thresholds"]["psi_warning"] == 0.10

def test_phase24_school_and_teacher_analytics_integration():
    p15_p = PROJECT_ROOT / "data" / "processed" / "school_analytics" / "school_value_added_summary.parquet"
    assert p15_p.exists()
    p16_p = PROJECT_ROOT / "data" / "processed" / "school_rankings" / "school_current_rankings.parquet"
    assert p16_p.exists()
