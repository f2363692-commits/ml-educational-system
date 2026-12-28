"""Automated Test Suite for Phase 0 (Contract & Architecture) and Phase 1 (Environment & Skeleton).
"""
import pytest
from pathlib import Path

def test_project_root_and_directories():
    """Verify that all project directories exist."""
    from config.project_config import config

    assert config.paths.root.exists() and config.paths.root.is_dir(), "Project root does not exist"
    assert config.paths.config.exists(), "config directory missing"
    assert config.paths.database.exists(), "database directory missing"
    assert config.paths.data_raw.exists(), "data/raw directory missing"
    assert config.paths.data_interim.exists(), "data/interim directory missing"
    assert config.paths.data_processed.exists(), "data/processed directory missing"
    assert config.paths.data_modeling.exists(), "data/modeling directory missing"
    assert config.paths.docs.exists(), "docs directory missing"
    assert config.paths.src.exists(), "src directory missing"
    assert config.paths.notebooks.exists(), "notebooks directory missing"
    assert config.paths.models.exists(), "models directory missing"
    assert config.paths.deployment_api.exists(), "deployment/api directory missing"
    assert config.paths.deployment_web_app.exists(), "deployment/web_app directory missing"
    assert config.paths.tests.exists(), "tests directory missing"
    assert config.paths.reports_figures.exists(), "reports/figures directory missing"
    assert config.paths.reports_tables.exists(), "reports/tables directory missing"
    assert config.paths.logs.exists(), "logs directory missing"

def test_academic_years_contract():
    """Verify exact 20-academic-year contract: 2006/2007 through 2025/2026."""
    from config.project_config import config, EXACT_20_ACADEMIC_YEARS

    assert len(EXACT_20_ACADEMIC_YEARS) == 20, f"Expected 20 academic years, got {len(EXACT_20_ACADEMIC_YEARS)}"
    assert EXACT_20_ACADEMIC_YEARS[0] == "2006/2007", f"First year must be 2006/2007, got {EXACT_20_ACADEMIC_YEARS[0]}"
    assert EXACT_20_ACADEMIC_YEARS[-1] == "2025/2026", f"Last year must be 2025/2026, got {EXACT_20_ACADEMIC_YEARS[-1]}"
    assert len(set(EXACT_20_ACADEMIC_YEARS)) == 20, "Academic years list contains duplicates"
    assert config.years.validate() is True

def test_temporal_split_contract():
    """Verify temporal train/val/test split boundaries."""
    from config.project_config import config, TRAIN_YEARS, VALIDATION_YEARS, TEST_YEARS

    assert len(TRAIN_YEARS) == 16, "Train set must have 16 years"
    assert TRAIN_YEARS[0] == "2006/2007" and TRAIN_YEARS[-1] == "2021/2022"

    assert len(VALIDATION_YEARS) == 2, "Validation set must have 2 years"
    assert VALIDATION_YEARS[0] == "2022/2023" and VALIDATION_YEARS[-1] == "2023/2024"

    assert len(TEST_YEARS) == 2, "Test set must have 2 years"
    assert TEST_YEARS[0] == "2024/2025" and TEST_YEARS[-1] == "2025/2026"

    # Verify no temporal overlap
    assert set(TRAIN_YEARS).isdisjoint(set(VALIDATION_YEARS))
    assert set(TRAIN_YEARS).isdisjoint(set(TEST_YEARS))
    assert set(VALIDATION_YEARS).isdisjoint(set(TEST_YEARS))
    assert config.split.validate() is True

def test_scale_and_target_contracts():
    """Verify scope constants and core ML targets."""
    from config.project_config import (
        config,
        NUM_UNIQUE_STUDENTS,
        NUM_INDEPENDENT_SCHOOLS,
        REGRESSION_MAIN_TARGET,
        CLASSIFICATION_MAIN_TARGET,
        PREDICTION_CUTOFF,
        RANDOM_STATE,
    )

    assert NUM_UNIQUE_STUDENTS == 200_000
    assert NUM_INDEPENDENT_SCHOOLS == 20
    assert REGRESSION_MAIN_TARGET == "Final_GPA_Score"
    assert CLASSIFICATION_MAIN_TARGET == "At_Risk"
    assert PREDICTION_CUTOFF == "END_OF_TERM_1"
    assert RANDOM_STATE == 42
    assert config.random_state == 42

def test_project_subpackages_importable():
    """Verify that all src and deployment subpackages are cleanly importable."""
    import config
    import src
    import src.data
    import src.features
    import src.models
    import src.evaluation
    import src.school_analytics
    import src.transfer
    import src.recommendation
    import database
    import deployment
    import deployment.api
    import deployment.web_app

    assert config is not None
    assert src is not None

def test_core_dependencies_importable():
    """Verify that all required machine learning and data packages import without error."""
    import numpy as np
    import pandas as pd
    import scipy
    import pyarrow
    import sklearn
    import xgboost
    import lightgbm
    import imblearn
    import optuna
    import statsmodels
    import shap
    import matplotlib
    import seaborn
    import plotly
    import streamlit
    import fastapi
    import uvicorn
    import pydantic

    assert np is not None
    assert pd is not None
    assert sklearn is not None
    assert xgboost is not None
    assert lightgbm is not None
    assert imblearn is not None
    assert optuna is not None
    assert shap is not None
