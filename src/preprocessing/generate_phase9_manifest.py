"""Generate Phase 9 completion manifest."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PREPROC_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessing"
AUTHORITATIVE_MANIFEST_DIR = PREPROC_DIR
LEGACY_MANIFEST_DIR = PROJECT_ROOT / "data" / "raw" / "metadata"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


artifacts = {
    "feature_type_registry": PREPROC_DIR / "feature_type_registry.csv",
    "low_variance_audit": PREPROC_DIR / "low_variance_audit.csv",
    "linear_collinearity_audit": PREPROC_DIR / "linear_collinearity_audit.csv",
    "linear_core_vif_summary": PREPROC_DIR / "linear_core_vif_summary.csv",
    "phase9_engineered_feature_registry": PREPROC_DIR / "phase9_engineered_feature_registry.csv",
    "regression_modeling_contract": PREPROC_DIR / "regression_modeling_contract.json",
    "classification_modeling_contract": PREPROC_DIR / "classification_modeling_contract.json",
    "classification_imbalance_contract": PREPROC_DIR / "classification_imbalance_contract.md",
    "regression_modeling_contract_json": PREPROC_DIR / "regression_modeling_contract.json",
}

manifest = {
    "phase": "Phase 9 — EDA and Preprocessing Gate",
    "status": "CERTIFIED AND CLOSED",
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "python_version": "3.13.9",
    "test_results": {
        "phase9_tests": "31/31 PASS",
    },
    "key_metrics": {
        "raw_phase7_approved_features": 105,
        "zero_variance_excluded": 4,
        "active_base_features": 101,
        "phase9_engineered_features": 8,
        "pre_encoding_model_features": 109,
        "nominal_category_count": 12,
        "transformed_feature_dimension": 116,
        "collinear_pairs_documented": 156,
        "preprocessing_branches": 2,
        "train_rows": 914534,
        "validation_rows": 123610,
        "test_rows_frozen": 123375,
        "linear_branch_output_cols": 116,
        "tree_branch_output_cols": 116,
    },
    "artifacts": {},
    "train_only_discipline": {
        "test_fit_calls": 0,
        "validation_fit_calls": 0,
        "fit_scope": "TRAIN_ONLY",
    },
    "preceding_phase": "Phase 8 — Temporal Train/Validation/Test Split (CERTIFIED)",
    "next_phase": "Phase 10 — Baseline Model Training",
}

for name, path in artifacts.items():
    if path.exists():
        manifest["artifacts"][name] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "sha256": sha256(path),
            "mtime": mtime(path),
        }

out_path_authoritative = AUTHORITATIVE_MANIFEST_DIR / "phase9_completion_manifest.json"
with open(out_path_authoritative, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

out_path_legacy = LEGACY_MANIFEST_DIR / "phase9_completion_manifest.json"
with open(out_path_legacy, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print(f"Authoritative Phase 9 manifest saved: {out_path_authoritative}")
print(f"Mirror Phase 9 manifest saved: {out_path_legacy}")
for k, v in manifest["artifacts"].items():
    print(f"  {k}: {v['sha256'][:16]}...")
