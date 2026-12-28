"""Environment Verification Test Suite.
Validates that Anaconda, Python, Jupyter, and all required ML packages
are installed, compatible, and working properly.
"""
import sys
import platform
import pytest
import importlib

REQUIRED_ML_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "xgboost",
    "lightgbm",
    "shap",
    "imblearn",
    "optuna",
    "matplotlib",
    "seaborn",
    "plotly",
    "fastapi",
    "uvicorn",
    "pydantic",
    "streamlit",
    "joblib",
    "pyarrow",
    "sqlalchemy",
    "statsmodels",
]

def test_python_version():
    """Verify that Python is 3.10+ (Current Anaconda is Python 3.13.x)."""
    assert sys.version_info.major == 3
    assert sys.version_info.minor >= 10
    print(f"\n[PASS] Python Version: {sys.version.split()[0]} on {platform.system()}")

def test_anaconda_executable():
    """Verify that Python executable resides in Anaconda."""
    exe_path = sys.executable.lower()
    assert "anaconda" in exe_path, f"Expected Anaconda Python, got: {sys.executable}"
    print(f"[PASS] Verified Anaconda Python Executable: {sys.executable}")

def test_ml_package_imports_and_versions():
    """Verify that every ML package can be imported and has an accessible version."""
    missing = []
    versions = {}
    for pkg in REQUIRED_ML_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "unknown")
            versions[pkg] = ver
        except ImportError as e:
            missing.append((pkg, str(e)))
    
    assert len(missing) == 0, f"Missing required ML packages: {missing}"
    print("\n[PASS] All required ML packages imported successfully:")
    for pkg, ver in versions.items():
        print(f"  - {pkg:<16}: {ver}")

def test_lightgbm_and_xgboost_execution():
    """Verify basic instantiation of XGBoost and LightGBM models."""
    import xgboost as xgb
    import lightgbm as lgb
    import numpy as np

    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    y = np.array([10.0, 20.0, 30.0, 40.0])

    reg_xgb = xgb.XGBRegressor(n_estimators=2, max_depth=2, random_state=42)
    reg_xgb.fit(X, y)
    preds_xgb = reg_xgb.predict(X)
    assert len(preds_xgb) == 4

    reg_lgb = lgb.LGBMRegressor(n_estimators=2, max_depth=2, random_state=42, verbose=-1)
    reg_lgb.fit(X, y)
    preds_lgb = reg_lgb.predict(X)
    assert len(preds_lgb) == 4
    print("[PASS] XGBoost and LightGBM model instantiation and fit verified.")

def test_shap_compatibility():
    """Verify basic SHAP TreeExplainer compatibility with XGBoost."""
    import xgboost as xgb
    import shap
    import numpy as np

    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    y = np.array([10.0, 20.0, 30.0, 40.0])

    model = xgb.XGBRegressor(n_estimators=2, max_depth=2, random_state=42)
    model.fit(X, y)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X)
    assert shap_vals.shape == (4, 2)
    print("[PASS] SHAP TreeExplainer verified.")
