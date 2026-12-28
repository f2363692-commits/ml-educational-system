"""Phase 9 Preprocessing Test Suite — 27 Tests.

Tests structured in 5 sections matching Phase 9 requirements:
  A.  Feature type registry (Tests 1–4)
  B.  Low-variance audit (Tests 5–8)
  C.  Collinearity audit (Tests 9–12)
  D.  Feature engineering transformer (Tests 13–18)
  E.  Pipeline factories and Train-only discipline (Tests 19–27)

All tests enforce:
  - Train-only fitting discipline
  - Test holdout firewall
  - Phase 8 artifact immutability
  - No target leakage in engineered features
  - Correct preprocessing contracts
"""
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse

logging.basicConfig(level=logging.WARNING)

# ============================================================
# Paths and fixtures
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
PREPROC_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessing"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="session")
def reg_approved():
    with open(AUDIT_DIR / "regression_approved_features.txt") as f:
        return [l.strip() for l in f if l.strip()]


@pytest.fixture(scope="session")
def clf_approved():
    with open(AUDIT_DIR / "classification_approved_features.txt") as f:
        return [l.strip() for l in f if l.strip()]


@pytest.fixture(scope="session")
def reg_train():
    return pd.read_parquet(SPLITS_DIR / "regression" / "train.parquet")


@pytest.fixture(scope="session")
def reg_val():
    return pd.read_parquet(SPLITS_DIR / "regression" / "validation.parquet")


@pytest.fixture(scope="session")
def feature_type_registry():
    return pd.read_csv(PREPROC_DIR / "feature_type_registry.csv")


@pytest.fixture(scope="session")
def low_variance_audit():
    return pd.read_csv(PREPROC_DIR / "low_variance_audit.csv")


@pytest.fixture(scope="session")
def collinearity_audit():
    return pd.read_csv(PREPROC_DIR / "linear_collinearity_audit.csv")


@pytest.fixture(scope="session")
def fe_registry():
    return pd.read_csv(PREPROC_DIR / "phase9_engineered_feature_registry.csv")


@pytest.fixture(scope="session")
def reg_contract():
    with open(PREPROC_DIR / "regression_modeling_contract.json") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def clf_contract():
    with open(PREPROC_DIR / "classification_modeling_contract.json") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def temporal_manifest():
    with open(SPLITS_DIR / "temporal_split_manifest.json") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def test_holdout_manifest():
    with open(SPLITS_DIR / "test_holdout_manifest.json") as f:
        return json.load(f)


# ============================================================
# SECTION A — Feature Type Registry (Tests 1–4)
# ============================================================

class TestFeatureTypeRegistry:

    def test_registry_covers_base_and_engineered_features(self, feature_type_registry):
        """[Test 1] Feature type registry covers 105 base + 8 engineered features (113 total)."""
        base_feats = feature_type_registry[feature_type_registry["feature_origin"] == "PHASE7_APPROVED_BASE"]
        eng_feats = feature_type_registry[feature_type_registry["feature_origin"] == "PHASE9_ENGINEERED"]
        assert len(base_feats) == 105, f"Expected 105 base features, got {len(base_feats)}"
        assert len(eng_feats) == 8, f"Expected 8 engineered features, got {len(eng_feats)}"
        assert len(feature_type_registry) == 113, f"Expected 113 total registry entries, got {len(feature_type_registry)}"

    def test_registry_has_required_columns(self, feature_type_registry):
        """[Test 2] Feature type registry has all required schema columns."""
        required_cols = ["feature_name", "feature_origin", "semantic_type", "preprocessing_branch"]
        for col in required_cols:
            assert col in feature_type_registry.columns, f"Missing column: {col}"

    def test_registry_feature_names_match_approved_list(self, feature_type_registry, reg_approved):
        """[Test 3] Registry base feature names match Phase 7 approved feature list."""
        base_features = set(feature_type_registry[feature_type_registry["feature_origin"] == "PHASE7_APPROVED_BASE"]["feature_name"])
        approved_set = set(reg_approved)
        diff = approved_set - base_features
        assert len(diff) == 0, f"Approved features missing from registry: {diff}"

    def test_registry_no_target_columns(self, feature_type_registry):
        """[Test 4] Feature type registry contains no target or metadata columns."""
        forbidden = ["target_final_gpa_score", "target_at_risk", "enrollment_id"]
        registry_features = set(feature_type_registry["feature_name"])
        for col in forbidden:
            assert col not in registry_features, f"Forbidden column in registry: {col}"


# ============================================================
# SECTION B — Low-Variance Audit (Tests 5–8)
# ============================================================

class TestLowVarianceAudit:

    ZERO_VARIANCE_FEATURES = [
        "term1_school_days_count",
        "term1_meetings_scheduled_count",
        "class_teacher_count",
        "class_weekly_periods_sum",
    ]

    def test_low_variance_audit_exists(self):
        """[Test 5] Low-variance audit file exists."""
        assert (PREPROC_DIR / "low_variance_audit.csv").exists()

    def test_exactly_four_zero_variance_features_excluded(self, low_variance_audit):
        """[Test 6] Exactly 4 zero-variance features are marked EXCLUDE."""
        excluded = low_variance_audit[low_variance_audit["decision"] == "EXCLUDE"]
        assert len(excluded) == 4, (
            f"Expected 4 zero-variance excluded, got {len(excluded)}: {excluded['feature_name'].tolist()}"
        )

    def test_correct_zero_variance_features_excluded(self, low_variance_audit):
        """[Test 7] The correct 4 zero-variance features are identified."""
        excluded_names = set(
            low_variance_audit[low_variance_audit["decision"] == "EXCLUDE"]["feature_name"]
        )
        for feat in self.ZERO_VARIANCE_FEATURES:
            assert feat in excluded_names, f"Expected zero-variance feature missing: {feat}"

    def test_zero_variance_features_are_constants_in_train(self, reg_train, reg_approved):
        """[Test 8] Zero-variance features have exactly 1 unique value in Train."""
        for feat in self.ZERO_VARIANCE_FEATURES:
            if feat in reg_train.columns:
                unique_vals = reg_train[feat].nunique(dropna=True)
                assert unique_vals == 1, (
                    f"{feat} has {unique_vals} unique values, expected 1"
                )


# ============================================================
# SECTION C — Collinearity Audit (Tests 9–12)
# ============================================================

class TestCollinearityAudit:

    def test_collinearity_audit_exists(self):
        """[Test 9] Linear collinearity audit file exists."""
        assert (PREPROC_DIR / "linear_collinearity_audit.csv").exists()

    def test_collinearity_audit_has_required_columns(self, collinearity_audit):
        """[Test 10] Collinearity audit has expected schema."""
        required_cols = ["feature_1", "feature_2", "pearson_r"]
        for col in required_cols:
            assert col in collinearity_audit.columns, f"Missing column: {col}"

    def test_collinearity_audit_contains_high_r_pairs(self, collinearity_audit):
        """[Test 11] All documented pairs have |r| >= 0.85."""
        assert (collinearity_audit["pearson_r"].abs() >= 0.85).all(), (
            "Collinearity audit contains pairs below |r| >= 0.85 threshold"
        )

    def test_vif_summary_exists(self):
        """[Test 12] Core VIF summary file exists."""
        assert (PREPROC_DIR / "linear_core_vif_summary.csv").exists()


# ============================================================
# SECTION D — Feature Engineering Transformer (Tests 13–18)
# ============================================================

class TestFeatureEngineering:

    @pytest.fixture(scope="class")
    def sample(self, reg_train, reg_approved):
        active = [f for f in reg_approved if f in reg_train.columns]
        return reg_train[active].head(500).copy()

    def test_transformer_is_stateless_fit(self, sample):
        """[Test 13] PhaseNineFeatEng.fit() returns self without storing train statistics."""
        from src.preprocessing.feature_engineering import PhaseNineFeatEng
        t = PhaseNineFeatEng()
        result = t.fit(sample)
        assert result is t
        assert not hasattr(t, "mean_") and not hasattr(t, "std_")

    def test_transformer_creates_interaction_features(self, sample):
        """[Test 14] Engagement index and interaction features are created."""
        from src.preprocessing.feature_engineering import PhaseNineFeatEng
        df = PhaseNineFeatEng().fit_transform(sample)
        assert "academic_engagement_index" in df.columns
        assert "attendance_homework_interaction" in df.columns

    def test_engagement_index_bounded(self, sample):
        """[Test 15] Academic engagement index is in [0, 1] (within rounding)."""
        from src.preprocessing.feature_engineering import PhaseNineFeatEng
        df = PhaseNineFeatEng().fit_transform(sample)
        eng = df["academic_engagement_index"].dropna()
        assert eng.min() >= -0.01
        assert eng.max() <= 1.01

    def test_delta_features_nans_for_first_year(self, reg_train, reg_approved):
        """[Test 16] Delta features are NaN for students without prior-year history."""
        from src.preprocessing.feature_engineering import PhaseNineFeatEng
        active = [f for f in reg_approved if f in reg_train.columns]
        sample = reg_train[active].head(2000).copy()
        df = PhaseNineFeatEng().fit_transform(sample)
        if "term1_vs_prior_gpa_delta" in df.columns and "prior_year_final_gpa" in df.columns:
            mask_no_prior = df["prior_year_final_gpa"].isna()
            if mask_no_prior.any():
                assert df.loc[mask_no_prior, "term1_vs_prior_gpa_delta"].isna().all(), (
                    "Delta feature non-null for students without prior year GPA"
                )

    def test_no_target_in_engineered_features(self, fe_registry):
        """[Test 17] No engineered feature uses target as an input."""
        for _, row in fe_registry.iterrows():
            inputs = str(row.get("input_features", "")).lower()
            assert "target_at_risk" not in inputs
            assert "target_final_gpa_score" not in inputs

    def test_all_engineered_features_cutoff_safe(self, fe_registry):
        """[Test 18] All engineered features are marked cutoff_safe=True."""
        assert fe_registry["cutoff_safe"].all(), (
            "Non-cutoff-safe engineered feature found"
        )


# ============================================================
# SECTION E — Pipeline Factories & Train-Only Discipline (Tests 19–27)
# ============================================================

class TestPipelineFactories:

    @pytest.fixture(scope="class")
    @classmethod
    def reg_pipelines(cls, reg_approved, reg_train, reg_val):
        import gc
        from src.preprocessing.build_preprocessors import (
            build_linear_distance_preprocessor,
            build_tree_preprocessor,
            ZERO_VARIANCE_FEATURES,
            METADATA_KEYS,
        )
        active = [f for f in reg_approved if f not in ZERO_VARIANCE_FEATURES and f not in METADATA_KEYS]
        X_train = reg_train[active]
        X_val = reg_val[active]

        lin_pipe = build_linear_distance_preprocessor(reg_approved)
        X_train_lin = lin_pipe.fit_transform(X_train)
        X_val_lin = lin_pipe.transform(X_val)
        gc.collect()

        tree_pipe = build_tree_preprocessor(reg_approved)
        X_train_tree = tree_pipe.fit_transform(X_train)
        X_val_tree = tree_pipe.transform(X_val)
        gc.collect()

        return {
            "lin_pipe": lin_pipe,
            "tree_pipe": tree_pipe,
            "X_train_lin": X_train_lin,
            "X_val_lin": X_val_lin,
            "X_train_tree": X_train_tree,
            "X_val_tree": X_val_tree,
            "X_train": X_train,
            "X_val": X_val,
        }

    def test_linear_pipeline_train_val_same_feature_count(self, reg_pipelines):
        """[Test 19] LINEAR branch produces same feature count for Train and Val."""
        assert reg_pipelines["X_train_lin"].shape[1] == reg_pipelines["X_val_lin"].shape[1]

    def test_tree_pipeline_train_val_same_feature_count(self, reg_pipelines):
        """[Test 20] TREE branch produces same feature count for Train and Val."""
        assert reg_pipelines["X_train_tree"].shape[1] == reg_pipelines["X_val_tree"].shape[1]

    def test_linear_pipeline_row_count_preserved(self, reg_pipelines, reg_train, reg_val):
        """[Test 21] LINEAR branch preserves exact row counts."""
        assert reg_pipelines["X_train_lin"].shape[0] == len(reg_train)
        assert reg_pipelines["X_val_lin"].shape[0] == len(reg_val)

    def test_tree_pipeline_row_count_preserved(self, reg_pipelines, reg_train, reg_val):
        """[Test 22] TREE branch preserves exact row counts."""
        assert reg_pipelines["X_train_tree"].shape[0] == len(reg_train)
        assert reg_pipelines["X_val_tree"].shape[0] == len(reg_val)

    def test_linear_pipeline_output_finite(self, reg_pipelines):
        """[Test 23] LINEAR branch Train output contains no NaN or Inf values."""
        X = reg_pipelines["X_train_lin"]
        if scipy.sparse.issparse(X):
            sample = X[:500].toarray()
        else:
            sample = X[:500]
        assert np.isfinite(sample).all(), "Non-finite values in LINEAR Train output"

    def test_tree_pipeline_output_finite(self, reg_pipelines):
        """[Test 24] TREE branch Train output contains no NaN or Inf values."""
        X = reg_pipelines["X_train_tree"]
        if scipy.sparse.issparse(X):
            sample = X[:500].toarray()
        else:
            sample = X[:500]
        assert np.isfinite(sample).all(), "Non-finite values in TREE Train output"

    def test_feature_count_arithmetic(self, reg_contract):
        """[Test 25] Reconcile 101 active base + 8 engineered = 109 pre-encoding model features."""
        assert reg_contract["raw_phase7_approved_features"] == 105
        assert reg_contract["zero_variance_excluded_count"] == 4
        assert reg_contract["active_base_features"] == 101
        assert reg_contract["phase9_engineered_features"] == 8
        assert reg_contract["pre_encoding_model_features"] == 109

    def test_all_8_engineered_features_survive_into_model_matrix(self, reg_pipelines):
        """[Test 26] All 8 engineered features survive into transformed model matrix (not dropped)."""
        from src.preprocessing.feature_engineering import get_engineered_feature_names
        eng_names = get_engineered_feature_names()

        lin_out = reg_pipelines["lin_pipe"].named_steps["preprocessor"].get_feature_names_out().tolist()
        tree_out = reg_pipelines["tree_pipe"].named_steps["preprocessor"].get_feature_names_out().tolist()

        for feat in eng_names:
            expected_name = f"numeric__{feat}"
            assert expected_name in lin_out, f"Engineered feature {feat} dropped from LINEAR pipeline"
            assert expected_name in tree_out, f"Engineered feature {feat} dropped from TREE pipeline"

    def test_transformed_dimension_derived_from_categories(self, reg_pipelines, reg_train):
        """[Test 27] Transformed dimension (116) derived from 104 numeric + 12 one-hot categories."""
        nominal_cols = ["gender", "school_type", "gender_category", "urban_rural", "term1_payment_status"]
        sum_categories = sum(reg_train[c].nunique(dropna=True) for c in nominal_cols)
        assert sum_categories == 12, f"Expected 12 nominal categories, got {sum_categories}"

        non_nominal_count = 109 - len(nominal_cols)  # 104 numeric (96 base + 8 engineered)
        expected_dim = non_nominal_count + sum_categories
        assert expected_dim == 116

        assert reg_pipelines["X_train_lin"].shape[1] == expected_dim
        assert reg_pipelines["X_val_lin"].shape[1] == expected_dim
        assert reg_pipelines["X_train_tree"].shape[1] == expected_dim
        assert reg_pipelines["X_val_tree"].shape[1] == expected_dim

    def test_no_identifiers_or_target_in_transformed_matrix(self, reg_pipelines):
        """[Test 28] No metadata identifiers or target variables reach the model matrix."""
        forbidden = ["student_id", "enrollment_id", "academic_year_id", "school_id", "target_final_gpa_score", "target_at_risk"]
        for pipe_key in ["lin_pipe", "tree_pipe"]:
            out_names = reg_pipelines[pipe_key].named_steps["preprocessor"].get_feature_names_out().tolist()
            for col in out_names:
                for f in forbidden:
                    assert f not in col, f"Forbidden column {f} found in transformed feature: {col}"

    def test_modeling_contracts_declare_train_only_fitting(self, reg_contract, clf_contract):
        """[Test 29] Modeling contracts declare fit_scope=TRAIN_ONLY."""
        assert reg_contract["fit_scope"] == "TRAIN_ONLY"
        assert clf_contract["fit_scope"] == "TRAIN_ONLY"
        assert reg_contract["transformed_feature_dimension"] == 116
        assert clf_contract["transformed_feature_dimension"] == 116

    def test_test_holdout_files_unchanged(self, test_holdout_manifest):
        """[Test 30] Test holdout parquet files are byte-identical to Phase 8 hashes."""
        reg_sha = test_holdout_manifest["test_artifacts"]["regression_test_parquet"]["sha256"]
        clf_sha = test_holdout_manifest["test_artifacts"]["classification_test_parquet"]["sha256"]
        assert compute_sha256(SPLITS_DIR / "regression" / "test.parquet") == reg_sha
        assert compute_sha256(SPLITS_DIR / "classification" / "test.parquet") == clf_sha

    def test_no_test_preprocessing_artifacts_created(self):
        """[Test 31] No Test preprocessing artifacts exist — Test holdout is frozen."""
        test_files = list(PREPROC_DIR.glob("*test*"))
        assert len(test_files) == 0, (
            f"Test preprocessing artifacts found: {[f.name for f in test_files]}"
        )
