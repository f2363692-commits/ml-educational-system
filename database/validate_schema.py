"""Schema Validation and Constraint Verification Module.
Validates the DDL schema, table structures, relationships, foreign keys,
and integrity constraints using SQLite in a clean, isolated environment.
"""
import sqlite3
import tempfile
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

EXPECTED_TABLES = [
    "Dim_Governorates",
    "Dim_Areas",
    "Dim_Schools",
    "Dim_Academic_Years",
    "Dim_Grade_Levels",
    "Dim_Subjects",
    "Bridge_Grade_Subjects",
    "Dim_Classes",
    "Dim_Students",
    "Dim_Teachers",
    "Fact_Student_Enrollment",
    "Fact_Academic_Records",
    "Fact_Subject_Assessments",
    "Fact_Attendance",
    "Fact_Homework",
    "Fact_Behavior",
    "Fact_Parent_Engagement",
    "Fact_Finance",
    "Fact_Teacher_Assignments",
    "Fact_Teacher_Performance",
    "Fact_Student_Transfers",
    "Fact_School_Year_Metrics",
    "Fact_School_Rankings",
]

def get_db_connection(memory: bool = True, db_path: str = None) -> sqlite3.Connection:
    """Create a database connection with foreign key enforcement enabled."""
    if memory:
        conn = sqlite3.connect(":memory:")
    else:
        conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def apply_schema(conn: sqlite3.Connection):
    """Execute schema.sql on the database connection."""
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        ddl_script = f.read()
    conn.executescript(ddl_script)

def validate_all_tables_exist(conn: sqlite3.Connection):
    """Verify that all 23 expected tables exist in the created database."""
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    existing_tables = set(row[0] for row in cursor.fetchall())
    
    missing = [t for t in EXPECTED_TABLES if t not in existing_tables]
    assert not missing, f"Missing tables in schema: {missing}"
    print(f"[PASS] All {len(EXPECTED_TABLES)} expected relational tables exist.")

def validate_foreign_key_enforcement(conn: sqlite3.Connection):
    """Test that foreign key constraint violations are rejected by SQLite."""
    cursor = conn.cursor()
    # Attempt to insert an Area with a non-existent governorate_id (e.g. 99999)
    try:
        cursor.execute("""
            INSERT INTO Dim_Areas (area_id, area_name_ar, area_name_en, governorate_id, area_type)
            VALUES (1, 'منطقة اختبارية', 'Test Area', 99999, 'Urban');
        """)
        raise AssertionError("Foreign key violation was NOT blocked for Dim_Areas!")
    except sqlite3.IntegrityError:
        print("[PASS] Foreign key constraint enforcement verified (blocked orphaned child insert).")

def validate_check_constraints(conn: sqlite3.Connection):
    """Test domain CHECK constraints (e.g., scores 0-100, attendance rate, capacities)."""
    cursor = conn.cursor()
    
    # 1. First insert valid parent governorate and area
    cursor.execute("INSERT INTO Dim_Governorates (governorate_id, governorate_name_ar, governorate_name_en) VALUES (1, 'صنعاء', 'Sanaa');")
    cursor.execute("INSERT INTO Dim_Areas (area_id, area_name_ar, area_name_en, governorate_id, area_type) VALUES (1, 'التحرير', 'Al-Tahrir', 1, 'Urban');")
    
    # 2. Test invalid school capacity (e.g., capacity = 10 < 200 min limit)
    try:
        cursor.execute("""
            INSERT INTO Dim_Schools (school_id, school_code, school_name_ar, school_name_en, governorate_id, area_id, city_name, school_type, gender_category, establishment_year, capacity, urban_rural)
            VALUES (1, 'SCH-01', 'مدرسة النور', 'Al-Noor School', 1, 1, 'Sanaa', 'Public', 'Co-Educational', 2000, 10, 'Urban');
        """)
        raise AssertionError("CHECK constraint failed to block invalid capacity (10 < 200)!")
    except sqlite3.IntegrityError:
        print("[PASS] CHECK constraint verified: School capacity boundaries enforced.")

    # 3. Insert valid school for subsequent tests
    cursor.execute("""
        INSERT INTO Dim_Schools (school_id, school_code, school_name_ar, school_name_en, governorate_id, area_id, city_name, school_type, gender_category, establishment_year, capacity, urban_rural)
        VALUES (1, 'SCH-01', 'مدرسة النور', 'Al-Noor School', 1, 1, 'Sanaa', 'Public', 'Co-Educational', 2000, 1200, 'Urban');
    """)

    # 4. Insert valid school 2 for transfer test
    cursor.execute("""
        INSERT INTO Dim_Schools (school_id, school_code, school_name_ar, school_name_en, governorate_id, area_id, city_name, school_type, gender_category, establishment_year, capacity, urban_rural)
        VALUES (2, 'SCH-02', 'مدرسة الأمل', 'Al-Amal School', 1, 1, 'Sanaa', 'Private', 'Co-Educational', 2005, 800, 'Urban');
    """)

def validate_transfer_constraint(conn: sqlite3.Connection):
    """Verify that student transfer rejects from_school_id == to_school_id."""
    cursor = conn.cursor()
    # Insert academic year and student
    cursor.execute("""
        INSERT INTO Dim_Academic_Years (year_id, academic_year_code, start_year, end_year, start_date, term1_end_date, end_date, is_current_year, education_era)
        VALUES (1, '2006/2007', 2006, 2007, '2006-09-01', '2007-01-15', '2007-06-30', 0, 'Baseline_Era');
    """)
    cursor.execute("INSERT INTO Dim_Grade_Levels (grade_level_id, grade_code, grade_name_ar, grade_name_en, educational_stage, grade_order) VALUES (1, 'G1', 'الصف الأول', 'Grade 1', 'Primary', 1);")
    cursor.execute("""
        INSERT INTO Dim_Students (student_id, student_code, gender, birth_date, home_governorate_id, home_area_id, initial_enrollment_year_id, initial_school_id)
        VALUES (1, 'STD-000001', 'M', '2000-05-15', 1, 1, 1, 1);
    """)

    # Attempt transfer from School 1 to School 1 (must fail)
    try:
        cursor.execute("""
            INSERT INTO Fact_Student_Transfers (transfer_id, student_id, from_school_id, to_school_id, academic_year_id, grade_level_id, transfer_date, transfer_timing, transfer_reason)
            VALUES (1, 1, 1, 1, 1, 1, '2006-10-01', 'Term1_Start', 'Relocation');
        """)
        raise AssertionError("Transfer with identical from_school and to_school was NOT blocked!")
    except sqlite3.IntegrityError:
        print("[PASS] Transfer constraint verified: from_school != to_school strictly enforced.")

    # Valid transfer from School 1 to School 2 (must succeed)
    cursor.execute("""
        INSERT INTO Fact_Student_Transfers (transfer_id, student_id, from_school_id, to_school_id, academic_year_id, grade_level_id, transfer_date, transfer_timing, transfer_reason)
        VALUES (1, 1, 1, 2, 1, 1, '2006-10-01', 'Term1_Start', 'Relocation');
    """)
    print("[PASS] Valid student transfer successfully accepted.")

def validate_academic_year_contract(conn: sqlite3.Connection):
    """Verify that Dim_Academic_Years can support the 20 consecutive academic years."""
    cursor = conn.cursor()
    # Insert remaining 19 years (years 2 to 20)
    for idx, start_y in enumerate(range(2007, 2026), start=2):
        end_y = start_y + 1
        code = f"{start_y}/{end_y}"
        s_date = f"{start_y}-09-01"
        t1_date = f"{end_y}-01-15"
        e_date = f"{end_y}-06-30"
        era = "Transition_Era" if start_y < 2020 else "Modern_Era"
        is_curr = 1 if code == "2025/2026" else 0
        cursor.execute("""
            INSERT INTO Dim_Academic_Years (year_id, academic_year_code, start_year, end_year, start_date, term1_end_date, end_date, is_current_year, education_era)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (idx, code, start_y, end_y, s_date, t1_date, e_date, is_curr, era))
    
    cursor.execute("SELECT COUNT(*) FROM Dim_Academic_Years;")
    count = cursor.fetchone()[0]
    assert count == 20, f"Expected 20 academic years, found {count}"
    print(f"[PASS] Academic years contract verified: Exactly {count} academic years validated (2006/2007 - 2025/2026).")

def run_all_validations():
    """Run end-to-end schema validation pipeline."""
    print("=" * 65)
    print("EXECUTING RELATIONAL DATABASE SCHEMA VALIDATION")
    print("=" * 65)
    conn = get_db_connection(memory=True)
    try:
        apply_schema(conn)
        validate_all_tables_exist(conn)
        validate_foreign_key_enforcement(conn)
        validate_check_constraints(conn)
        validate_transfer_constraint(conn)
        validate_academic_year_contract(conn)
        print("=" * 65)
        print("ALL SCHEMA VALIDATION CHECKS PASSED (100% SUCCESS)!")
        print("=" * 65)
        return True
    finally:
        conn.close()

if __name__ == "__main__":
    run_all_validations()
