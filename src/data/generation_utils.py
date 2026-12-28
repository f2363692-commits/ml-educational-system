"""Generation Utilities and Data Persistence Helper Functions.
Handles Parquet serialization, SQLite batch streaming, memory profiling,
and generator-only variable leakage auditing.
"""
import os
import gc
import sqlite3
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from typing import Dict, List, Optional, Any

FORBIDDEN_LEAKAGE_SUBSTRINGS = [
    "latent_",
    "hidden_",
    "generator_",
    "true_ability",
    "true_school_effect",
    "true_teacher_effect",
    "risk_propensity",
    "student_ability",
    "effort_latent",
    "motivation_bias",
]

def save_dataframe_to_parquet(df: pd.DataFrame, output_path: Path) -> int:
    """Save a pandas DataFrame as a Snappy-compressed Apache Parquet file.
    Returns the file size in bytes.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, str(output_path), compression="snappy")
    return output_path.stat().st_size

def insert_dataframe_to_sqlite(
    df: pd.DataFrame, 
    table_name: str, 
    db_path: Path, 
    chunk_size: int = 25_000
) -> int:
    """Stream a DataFrame into SQLite table in chunked batches with foreign keys enabled.
    Returns the count of inserted rows.
    """
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA cache_size = -64000;")
    try:
        df.to_sql(table_name, conn, if_exists="append", index=False, chunksize=chunk_size)
        conn.commit()
    finally:
        conn.close()
    return len(df)

def audit_dataframe_leakage(df: pd.DataFrame, table_name: str) -> List[str]:
    """Audit column names against the strict generator-only deny-list.
    Returns any offending column names that violate leakage constraints.
    """
    leaks = []
    for col in df.columns:
        col_lower = str(col).lower()
        for forbidden in FORBIDDEN_LEAKAGE_SUBSTRINGS:
            if forbidden in col_lower:
                leaks.append(f"{table_name}.{col} contains forbidden token '{forbidden}'")
    return leaks

def get_peak_memory_mb() -> float:
    """Return process memory usage in Megabytes."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        return 0.0
