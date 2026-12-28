import pandas as pd
from pathlib import Path
def test_p15():
    df = pd.read_parquet(Path(__file__).resolve().parents[1] / "data/processed/school_analytics/school_year_value_added.parquet")
    assert "School_Academic_Value_Added" in df.columns
    assert len(df["school_id"].unique()) > 0
