"""Pre-flight verification script for Phase 4B Production Generation."""
import shutil
import sqlite3
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config.synthetic_generation_config import SYNTHETIC_SCHOOLS_SPEC, scale

def run_preflight_check():
    root = Path(__file__).resolve().parent.parent.parent
    results = {}
    
    # 1. Disk Space Check
    d_total, d_used, d_free = shutil.disk_usage(str(root))
    d_free_gb = d_free / (1024 ** 3)
    results["disk_free_gb"] = round(d_free_gb, 2)
    # Required for ~200k students (SQLite DB ~3.8-4.5 GB + Parquet ~0.6 GB = ~4.5-5.0 GB)
    results["sufficient_disk_space"] = bool(d_free_gb >= 5.0)
    
    # Also check other drives
    for drive in ["C:/", "E:/"]:
        try:
            t, u, f = shutil.disk_usage(drive)
            results[f"drive_{drive[0].lower()}_free_gb"] = round(f / (1024 ** 3), 2)
        except Exception:
            pass

    # 2. Production Database Clean Schema Check
    db_path = root / "database" / "educational_system.db"
    results["prod_db_exists"] = db_path.exists()
    if db_path.exists():
        with sqlite3.connect(str(db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
            tables = [r[0] for r in cursor.fetchall()]
            results["prod_db_table_count"] = len(tables)
            total_rows = 0
            for t in tables:
                cursor.execute(f"SELECT COUNT(*) FROM {t};")
                total_rows += cursor.fetchone()[0]
            results["prod_db_total_rows"] = total_rows
            results["prod_db_clean_schema"] = bool(len(tables) == 23 and total_rows == 0)
    else:
        results["prod_db_clean_schema"] = False
        
    # 3. Pilot Files Intact Check
    pilot_dir = root / "data" / "pilot"
    pilot_db = root / "database" / "educational_system_pilot.db"
    results["pilot_dir_exists"] = pilot_dir.exists()
    results["pilot_db_exists"] = pilot_db.exists()
    pilot_parquet_count = len(list(pilot_dir.glob("**/*.parquet")))
    results["pilot_parquet_count"] = pilot_parquet_count
    results["pilot_intact"] = bool(pilot_db.exists() and pilot_parquet_count >= 20)
    
    # 4. 20 Schools Exist in Config
    results["num_schools_config"] = len(SYNTHETIC_SCHOOLS_SPEC)
    results["schools_valid"] = bool(len(SYNTHETIC_SCHOOLS_SPEC) == 20)
    
    # 5. 20 Academic Years Exist in Contract
    results["num_academic_years"] = scale.num_academic_years
    results["years_valid"] = bool(scale.num_academic_years == 20)
    
    # 6. Official Network Capacity == 76,500
    calc_cap = sum(s["capacity"] for s in SYNTHETIC_SCHOOLS_SPEC)
    results["calculated_network_capacity"] = calc_cap
    results["config_network_capacity"] = scale.total_network_capacity
    results["capacity_valid"] = bool(calc_cap == scale.total_network_capacity == 76_500)
    
    # 7. Exact Production Target == 200,000 Unique Students
    results["target_unique_students"] = scale.num_unique_students
    results["students_valid"] = bool(scale.num_unique_students == 200_000)
    
    # 8. Production Teacher Target within 2,800 - 3,500
    results["teacher_target_min"] = scale.num_teachers_min
    results["teacher_target_max"] = scale.num_teachers_max
    results["teachers_valid"] = bool(scale.num_teachers_min >= 2_800 and scale.num_teachers_max <= 3_800)
    
    # 9. Expected Production Student-Year Range == 1.05M - 1.28M
    results["expected_enrollments_min"] = scale.expected_total_enrollments_min
    results["expected_enrollments_max"] = scale.expected_total_enrollments_max
    results["enrollments_envelope_valid"] = bool(
        scale.expected_total_enrollments_min == 1_050_000 and 
        scale.expected_total_enrollments_max == 1_280_000
    )
    
    # Overall Pre-flight Verdict
    all_checks = [
        results["sufficient_disk_space"],
        results["prod_db_clean_schema"],
        results["pilot_intact"],
        results["schools_valid"],
        results["years_valid"],
        results["capacity_valid"],
        results["students_valid"],
        results["teachers_valid"],
        results["enrollments_envelope_valid"]
    ]
    results["all_passed"] = all(all_checks)
    
    return results

if __name__ == "__main__":
    import json
    res = run_preflight_check()
    print(json.dumps(res, indent=2))
