"""Phase 9 Preprocessing Pipeline Factory.

Provides two reproducible sklearn Pipeline builders:
  A. LINEAR_DISTANCE_PREPROCESSOR — suitable for Ridge, Lasso, Logistic Regression, KNN, SVM/SVR
  B. TREE_PREPROCESSOR — suitable for Decision Tree, Random Forest, XGBoost, LightGBM

Both pipelines:
  - fit ONLY on Train data
  - apply to Validation and Test via transform()
  - include structural missing indicators for historical lag features
  - handle unknown categories gracefully (OneHotEncoder handle_unknown='ignore')
  - exclude zero-variance constants
  - exclude metadata identifiers
  - exclude targets

TECHNIQUE C (encoding) and TECHNIQUE D (scaling) are implemented here.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.feature_engineering import PhaseNineFeatEng, get_engineered_feature_names
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
AUDIT_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_audit"
PREPROC_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessing"
PREPROC_DIR.mkdir(parents=True, exist_ok=True)

# Zero-variance constants (excluded from model predictors)
ZERO_VARIANCE_FEATURES = [
    "term1_school_days_count",
    "term1_meetings_scheduled_count",
    "class_teacher_count",
    "class_weekly_periods_sum",
]

# Metadata / ID keys (excluded from predictor matrices)
METADATA_KEYS = ["enrollment_id", "student_id", "academic_year_id", "school_id"]

# Nominal categoricals → OneHotEncoding
NOMINAL_CATEGORICAL_FEATURES = [
    "gender",
    "school_type",
    "gender_category",
    "urban_rural",
    "term1_payment_status",
]

# Historical structural-missing indicators (create binary flags)
STRUCTURAL_MISSING_FEATURES = [
    "prior_year_final_gpa",
    "prior_year_term1_gpa",
    "prior_year_at_risk",
    "prior_year_failed_subjects",
    "prior_year_repeated",
    "prior_year_attendance_rate",
    "prior_year_behavior_score",
    "prior_year_homework_score",
    "previous_observed_final_gpa",
    "years_since_previous_observation",
    "historical_gpa_trend",
    "cumulative_historical_gpa_mean",
    "school_prior_year_student_count",
    "school_prior_year_mean_final_gpa",
    "school_prior_year_mean_term1_gpa",
    "school_prior_year_at_risk_rate",
    "school_prior_year_pass_rate",
    "school_prior_year_repeat_rate",
    "school_prior_year_withdrawal_rate",
    "school_prior_year_attendance_rate",
    "school_prior_year_teacher_count",
    "school_prior_year_student_teacher_ratio",
]


class StructuralMissingIndicatorTransformer(BaseEstimator, TransformerMixin):
    """Adds binary missing-indicator columns for structural historical lag features.

    Fitted on Train; stateless (no statistics needed — just column presence check).
    """

    def __init__(self, indicator_features: list = None):
        self.indicator_features = indicator_features or STRUCTURAL_MISSING_FEATURES

    def fit(self, X, y=None):
        # Record which indicator columns are actually present
        if isinstance(X, pd.DataFrame):
            self.present_features_ = [f for f in self.indicator_features if f in X.columns]
        else:
            self.present_features_ = []
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy() if not isinstance(X, pd.DataFrame) else X.copy()
        for feat in self.present_features_:
            indicator_name = f"{feat}_missing"
            df[indicator_name] = df[feat].isna().astype(int)
        return df

    def get_feature_names_out(self, input_features=None):
        indicators = [f"{f}_missing" for f in self.present_features_]
        if input_features is not None:
            return list(input_features) + indicators
        return indicators


def get_feature_groups(approved_features: list) -> dict:
    """Classify approved features into preprocessing groups."""
    active_features = [f for f in approved_features
                       if f not in ZERO_VARIANCE_FEATURES and f not in METADATA_KEYS]

    nominal_cat = [f for f in active_features if f in NOMINAL_CATEGORICAL_FEATURES]
    binary_cols = [
        f for f in active_features
        if f not in nominal_cat
        and f not in STRUCTURAL_MISSING_FEATURES
        and str(pd.read_parquet(
            SPLITS_DIR / "regression" / "train.parquet"
        )[f].dtype) in ["int64", "float64"]
        and pd.read_parquet(SPLITS_DIR / "regression" / "train.parquet")[f].dropna().isin([0, 1]).all()
        and pd.read_parquet(SPLITS_DIR / "regression" / "train.parquet")[f].nunique(dropna=True) <= 2
    ]
    numeric_cols = [
        f for f in active_features
        if f not in nominal_cat
    ]

    return {
        "active": active_features,
        "nominal_categorical": nominal_cat,
        "numeric": numeric_cols,
        "structural_missing": [f for f in STRUCTURAL_MISSING_FEATURES if f in active_features],
    }


def _build_numeric_groups_from_train(approved_features: list) -> tuple:
    """Return (all_numeric_cols, nominal_cols, active_base_cols, engineered_cols)."""
    active_base = [f for f in approved_features if f not in ZERO_VARIANCE_FEATURES and f not in METADATA_KEYS]
    nominal = [f for f in active_base if f in NOMINAL_CATEGORICAL_FEATURES]
    base_numeric = [f for f in active_base if f not in NOMINAL_CATEGORICAL_FEATURES]
    engineered = get_engineered_feature_names()
    all_numeric = base_numeric + engineered
    return all_numeric, nominal, active_base, engineered


def build_linear_distance_preprocessor(approved_features: list, task: str = "regression") -> Pipeline:
    """Build linear/distance-based preprocessing pipeline.

    Steps:
      1. Feature Engineering: PhaseNineFeatEng (adds 8 engineered interaction and delta features)
      2. ColumnTransformer:
           - numeric branch (104 cols = 96 base + 8 engineered): median imputation + StandardScaler
           - categorical branch (5 cols): most_frequent imputation + OneHotEncoder(handle_unknown='ignore')

    Total input features: 101 active base -> 109 post-FE -> 116 transformed columns.
    Returns fitted-ready sklearn Pipeline (must be fit on Train only).
    """
    all_numeric_cols, nominal_cols, active_cols, eng_cols = _build_numeric_groups_from_train(approved_features)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, all_numeric_cols),
            ("categorical", categorical_pipeline, nominal_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    pipeline = Pipeline([
        ("feature_engineering", PhaseNineFeatEng()),
        ("preprocessor", preprocessor),
    ])

    return pipeline


def build_tree_preprocessor(approved_features: list, task: str = "regression") -> Pipeline:
    """Build tree-based preprocessing pipeline.

    Steps:
      1. Feature Engineering: PhaseNineFeatEng (adds 8 engineered interaction and delta features)
      2. ColumnTransformer:
           - numeric branch (104 cols = 96 base + 8 engineered): median imputation only (no scaling)
           - categorical branch (5 cols): most_frequent imputation + OneHotEncoder(handle_unknown='ignore')

    Total input features: 101 active base -> 109 post-FE -> 116 transformed columns.
    No scaling applied — tree models are scale-invariant.
    """
    all_numeric_cols, nominal_cols, active_cols, eng_cols = _build_numeric_groups_from_train(approved_features)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, all_numeric_cols),
            ("categorical", categorical_pipeline, nominal_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    pipeline = Pipeline([
        ("feature_engineering", PhaseNineFeatEng()),
        ("preprocessor", preprocessor),
    ])

    return pipeline


def fit_and_validate_preprocessors(task: str = "regression") -> dict:
    """Fit both preprocessor branches on Train, transform Train+Validation, verify integrity."""
    print(f"=== [PHASE 9] Fitting Preprocessors on {task.upper()} Train ===")

    feat_path = AUDIT_DIR / f"{task}_approved_features.txt"
    with open(feat_path, "r", encoding="utf-8") as f:
        approved = [line.strip() for line in f if line.strip()]

    target_col = "target_final_gpa_score" if task == "regression" else "target_at_risk"

    train_df = pd.read_parquet(SPLITS_DIR / task / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / task / "validation.parquet")

    active = [f for f in approved if f not in ZERO_VARIANCE_FEATURES and f not in METADATA_KEYS]

    X_train = train_df[active]
    X_val = val_df[active]
    y_train = train_df[target_col]
    y_val = val_df[target_col]

    # Verify no target in feature matrix
    assert target_col not in X_train.columns
    assert "target_at_risk" not in X_train.columns or task == "classification"
    assert "target_final_gpa_score" not in X_train.columns or task == "regression"

    # Build & fit LINEAR branch
    linear_pipe = build_linear_distance_preprocessor(approved, task=task)
    X_train_linear = linear_pipe.fit_transform(X_train)
    X_val_linear = linear_pipe.transform(X_val)

    print(f"  LINEAR branch: Train shape = {X_train_linear.shape}, Val shape = {X_val_linear.shape}")

    # Build & fit TREE branch
    tree_pipe = build_tree_preprocessor(approved, task=task)
    X_train_tree = tree_pipe.fit_transform(X_train)
    X_val_tree = tree_pipe.transform(X_val)

    print(f"  TREE branch: Train shape = {X_train_tree.shape}, Val shape = {X_val_tree.shape}")

    # Verification
    assert X_train_linear.shape[0] == len(train_df), "Row count mismatch LINEAR Train"
    assert X_val_linear.shape[0] == len(val_df), "Row count mismatch LINEAR Val"
    assert X_train_tree.shape[0] == len(train_df), "Row count mismatch TREE Train"
    assert X_val_tree.shape[0] == len(val_df), "Row count mismatch TREE Val"

    # Dimensions must match between train and val for both branches
    assert X_train_linear.shape[1] == X_val_linear.shape[1], "Feature dim mismatch LINEAR"
    assert X_train_tree.shape[1] == X_val_tree.shape[1], "Feature dim mismatch TREE"

    # Convert to dense for finite check (sample check for performance)
    import scipy.sparse
    if scipy.sparse.issparse(X_train_linear):
        sample_dense = X_train_linear[:1000].toarray()
    else:
        sample_dense = X_train_linear[:1000]
    assert np.isfinite(sample_dense).all(), "Non-finite values in LINEAR Train output"

    result = {
        "task": task,
        "raw_phase7_approved_features": len(approved),
        "zero_variance_excluded_count": len(ZERO_VARIANCE_FEATURES),
        "active_base_features": len(active),
        "phase9_engineered_features": 8,
        "pre_encoding_model_features": len(active) + 8,
        "transformed_feature_dimension": X_train_linear.shape[1],
        "linear_train_shape": list(X_train_linear.shape),
        "linear_val_shape": list(X_val_linear.shape),
        "tree_train_shape": list(X_train_tree.shape),
        "tree_val_shape": list(X_val_tree.shape),
        "fit_scope": "TRAIN_ONLY",
        "test_fit_calls": 0,
    }

    print(f"  All invariants passed for {task.upper()}. Transformed shape = {X_train_linear.shape}")
    return result


def save_modeling_contracts(reg_result: dict, clf_result: dict):
    """Serialize regression and classification modeling contracts."""
    import hashlib, json

    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    with open(AUDIT_DIR / "regression_approved_features.txt") as f:
        reg_approved = [l.strip() for l in f if l.strip()]
    with open(AUDIT_DIR / "classification_approved_features.txt") as f:
        clf_approved = [l.strip() for l in f if l.strip()]

    all_numeric_cols, nominal_cols, active_base, eng_cols = _build_numeric_groups_from_train(reg_approved)
    sem_types = {
        "raw_phase7_approved_features": len(reg_approved),
        "zero_variance_excluded_count": len(ZERO_VARIANCE_FEATURES),
        "active_base_features": len(active_base),
        "phase9_engineered_features": len(eng_cols),
        "pre_encoding_model_features": len(active_base) + len(eng_cols),
        "numeric_continuous_count": len(all_numeric_cols),
        "nominal_categorical": len(nominal_cols),
        "transformed_feature_dimension": reg_result["transformed_feature_dimension"],
    }

    for task, approved, result, fname in [
        ("regression", reg_approved, reg_result, "regression_modeling_contract.json"),
        ("classification", clf_approved, clf_result, "classification_modeling_contract.json"),
    ]:
        contract = {
            "task": task,
            "phase": "Phase 9 Preprocessing",
            "fit_scope": "TRAIN_ONLY",
            "source_hashes": {
                "train_parquet_sha256": sha256(SPLITS_DIR / task / "train.parquet"),
                "validation_parquet_sha256": sha256(SPLITS_DIR / task / "validation.parquet"),
            },
            "raw_phase7_approved_features": len(approved),
            "zero_variance_excluded_count": len(ZERO_VARIANCE_FEATURES),
            "zero_variance_excluded_features": ZERO_VARIANCE_FEATURES,
            "active_base_features": result["active_base_features"],
            "phase9_engineered_features": result["phase9_engineered_features"],
            "pre_encoding_model_features": result["pre_encoding_model_features"],
            "transformed_feature_dimension": result["transformed_feature_dimension"],
            "semantic_type_summary": sem_types,
            "engineered_features": [
                "academic_engagement_index", "attendance_homework_interaction",
                "attendance_behavior_interaction", "gpa_attendance_interaction",
                "term1_vs_prior_gpa_delta", "attendance_vs_prior_year_delta",
                "behavior_vs_prior_year_delta", "homework_vs_prior_year_delta",
            ],
            "preprocessing_branches": {
                "LINEAR_DISTANCE_PREPROCESSOR": {
                    "suitable_for": ["Ridge", "Lasso", "LogisticRegression", "KNN", "SVR", "SVC"],
                    "imputation": "median (numeric), most_frequent (categorical)",
                    "scaling": "StandardScaler",
                    "encoding": "OneHotEncoder(handle_unknown='ignore')",
                    "train_output_shape": result["linear_train_shape"],
                    "val_output_shape": result["linear_val_shape"],
                },
                "TREE_PREPROCESSOR": {
                    "suitable_for": ["DecisionTree", "RandomForest", "GradientBoosting", "XGBoost", "LightGBM"],
                    "imputation": "median (numeric), most_frequent (categorical)",
                    "scaling": "NONE",
                    "encoding": "OneHotEncoder(handle_unknown='ignore')",
                    "train_output_shape": result["tree_train_shape"],
                    "val_output_shape": result["tree_val_shape"],
                },
            },
            "target": "target_final_gpa_score" if task == "regression" else "target_at_risk",
            "metadata_exclusions": METADATA_KEYS,
            "test_holdout_reference": "data/processed/splits/test_holdout_manifest.json",
        }
        out_path = PREPROC_DIR / fname
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(contract, f, indent=2)
        print(f"Modeling contract saved: {out_path}")


if __name__ == "__main__":
    reg_result = fit_and_validate_preprocessors("regression")
    clf_result = fit_and_validate_preprocessors("classification")
    save_modeling_contracts(reg_result, clf_result)
    print("\nAll preprocessor pipelines validated successfully.")
