
import json
import hashlib
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def test_phase20_registry_existence():
    reg_path = PROJECT_ROOT / "data" / "processed" / "model_registry" / "model_registry.json"
    assert reg_path.exists(), "model_registry.json must exist"
    with open(reg_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert "models" in data
    assert "regression" in data["models"]
    assert "classification" in data["models"]

def test_phase20_artifact_hashes():
    manifest_path = PROJECT_ROOT / "data" / "processed" / "model_registry" / "artifact_hash_manifest.json"
    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as f:
        hashes = json.load(f)
    for rel_path, expected_hash in hashes.items():
        full_path = PROJECT_ROOT / rel_path
        assert full_path.exists(), f"Artifact {rel_path} must exist"
        actual_hash = hashlib.sha256(full_path.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Hash mismatch for {rel_path}"

def test_phase20_classification_contract():
    card_path = PROJECT_ROOT / "data" / "processed" / "model_registry" / "classification_model_card.json"
    with open(card_path, "r", encoding="utf-8") as f:
        card = json.load(f)
    assert card["threshold"] == 0.1150
    assert "Sigmoid" in card["calibration_method"] or "Platt" in card["calibration_method"]
    assert card["feature_contract"]["input_features_count"] == 101
    assert card["feature_contract"]["transformed_feature_dimension"] == 116
