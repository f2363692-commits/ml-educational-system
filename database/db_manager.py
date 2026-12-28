"""Database Manager Utility Module.
Handles SQLite connection lifecycle, schema initialization, and transactional safety.
"""
import sqlite3
from pathlib import Path
from typing import Optional

DB_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = DB_DIR / "educational_system.db"
SCHEMA_SQL_PATH = DB_DIR / "schema.sql"

def get_connection(db_path: Optional[Path] = None, enforce_foreign_keys: bool = True) -> sqlite3.Connection:
    """Create and return a SQLite database connection with row factory and foreign key enforcement."""
    path = db_path or DEFAULT_DB_PATH
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    if enforce_foreign_keys:
        conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_database(db_path: Optional[Path] = None, schema_path: Optional[Path] = None) -> bool:
    """Initialize database tables and indexes from the schema DDL file."""
    target_db = db_path or DEFAULT_DB_PATH
    schema_file = schema_path or SCHEMA_SQL_PATH
    
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found at: {schema_file}")
        
    with open(schema_file, "r", encoding="utf-8") as f:
        ddl_script = f.read()
        
    with get_connection(target_db) as conn:
        conn.executescript(ddl_script)
        conn.commit()
        
    return True

if __name__ == "__main__":
    init_database()
    print(f"[SUCCESS] Database schema initialized at: {DEFAULT_DB_PATH}")
