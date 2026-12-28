
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def test_streamlit_files_exist():
    app_dir = PROJECT_ROOT / "app"
    assert (app_dir / "Home.py").exists()
    assert (app_dir / "utils" / "data_loader.py").exists()
    pages_dir = app_dir / "pages"
    pages = list(pages_dir.glob("*.py"))
    assert len(pages) == 12, f"Expected exactly 12 Streamlit pages, found {len(pages)}"

def test_streamlit_data_loader():
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "app"))
    from utils.data_loader import load_school_rankings, load_drift_summary
    df_rank = load_school_rankings()
    assert not df_rank.empty
    df_drift = load_drift_summary()
    assert not df_drift.empty
